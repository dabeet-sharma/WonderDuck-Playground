"""Test a running policy on random robots, one at a time.

    uv run python -m mjlab_microduck.wonderduck.running.evaluate --out result.json

This uses the repository's replay simulator, not the fast one it was trained in.
Each trial has its own battery voltage, motor delay, floor grip, weight and
starting tilt. A steering command holds the course, as an operator or the
robot's own software would. A trial counts as a fall if the trunk tips past 60
degrees or drops to the floor.

The "from standing" test is the whole skill as the robot would do it: Hiwonder's
standing policy holds the duck for 2 s, the running policy sprints for 4 s,
slows to a jog for 1 s and stands for 1 s, and the standing policy has it again
for 4 s. The "stop" test asks for a halt straight from the sprint instead.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import math
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np

from ..infer_velocity import CONTROL_DT, PHYSICS_DT, VelocitySimulation, load_session, parse_args
from .fastsim import WALKING, lighten

POLICY = Path(__file__).resolve().parents[4] / "policies/running/policy.onnx"
FIRST_SEED = 700000
SUBSTEPS = round(CONTROL_DT / PHYSICS_DT)
STANDING = WALKING.with_name("standing.onnx")
TESTS = ("straight", "shoved", "stop", "turn", "from standing")
STAND, HALT, REST = 2., 2., 4.  # "from standing": seconds standing first, stopping, and standing at the end.
JOG = .5, 1.  # The stop begins with this speed, m/s, for this long, s. A halt straight from a sprint can trip the duck.


@lru_cache(maxsize=4)
def load(policy):
    args = parse_args(["velocity", str(policy), "--velocity-limits", "3", "1", "2"], replay=True)
    args.customize_scene = lighten
    simulation = VelocitySimulation(args)
    simulation.clip_targets = True  # The robot's software holds targets inside the joints' travel.
    simulation.running, simulation.standing = simulation.session, load_session(STANDING)
    model = simulation.model
    simulation.nominal = model.body_mass.copy(), model.body_inertia.copy(), model.body_ipos.copy()
    simulation.feet = [model.geom(f"{side}_foot_collision").id for side in ("left", "right")]
    return simulation


class LimpFall:
    """The reflex that makes the robot go limp when it seems to be falling.

    Same rule and settings as Hiwonder's robotd and its robotd.toml. With ``arming``
    it also waits as robotd does (fall.rs and main.rs at commit ef02deb): the reflex
    only counts once the robot has stood upright and quiet for a second, it has to earn
    that again after every skill and every trip, and it never trips on a robot that
    already lies on the floor. Without it, the reflex is always ready, which is stricter.
    """

    def __init__(self, arming=False):
        self.ticks, self.arming = 0, arming
        self.upright, self.down, self.armed = 0, 0, False

    def reset(self):
        """A skill is running, or the reflex just tripped: start again."""
        self.ticks, self.upright, self.armed = 0, 0, False

    def trips(self, gravity, gyro):
        if self.arming:
            self.down = self.down + 1 if gravity[2] > -.5 else 0
            if self.down >= 10:  # Fallen for 0.2 s: nothing left to catch.
                self.reset()
                return False
            if not self.armed:
                quiet = gravity[2] < -.9397 and float(np.square(gyro).sum()) < .3 ** 2
                self.upright = self.upright + 1 if quiet else 0
                self.armed = self.upright >= 50
                return False
        rate = -(gyro[0] * gravity[1] - gyro[1] * gravity[0])
        falling = gravity[2] > -.9 and rate > 0 and gravity[2] + .3 * rate > -.5
        self.ticks = self.ticks + 1 if falling else 0
        if self.ticks < 3:
            return False
        if self.arming:
            self.reset()
        return True


def run(policy, test, seed, *, speed=1.6, seconds=None, steer=True, record=None):
    """Run one robot and return what happened."""
    rng = np.random.default_rng(seed)
    whole = test == "from standing"
    seconds = seconds or (STAND + 4. + HALT + REST if whole else 10.)
    # The policy runs from ``go``, is told to stop at ``halt`` and hands back at ``rest``.
    go, halt, rest = (STAND, seconds - HALT - REST, seconds - REST) if whole else (
        0., seconds - 3 if test == "stop" else seconds, seconds)
    simulation = load(policy)
    model, data, root = simulation.model, simulation.data, simulation.root_qpos
    trunk = simulation.trunk
    model.body_mass[:], model.body_inertia[:], model.body_ipos[:] = simulation.nominal
    volts, grip, weight = rng.uniform(7., 8.2), rng.uniform(.6, 1.3), rng.uniform(.95, 1.05)
    simulation.motor.model.actuator.vin = volts
    limit = volts * simulation.motor.model.kt.value / simulation.motor.model.R.value
    model.actuator_forcerange[:] = -limit, limit
    for foot in simulation.feet:
        model.geom_friction[foot, 0] = grip
    model.body_mass[trunk] *= weight
    model.body_inertia[trunk] *= weight
    model.body_ipos[trunk] += rng.uniform(-.005, .005, 3)
    joints = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    model.dof_frictionloss[joints] = 0.  # Left over from the previous robot; updated every step.
    mujoco.mj_setConst(model, data)
    simulation.adapter.lag = int(rng.integers(3, 7))
    simulation.reset()
    roll, pitch = np.radians(rng.uniform(-2, 2, 2))
    data.qpos[root + 3:root + 7] = [1, roll / 2, pitch / 2, 0]
    data.qpos[root + 3:root + 7] /= np.linalg.norm(data.qpos[root + 3:root + 7])
    turn = rng.choice([-1., 1.]) * .8
    shoves = {round(t / CONTROL_DT): rng.uniform(0, math.tau) for t in (3., 5., 7.)}
    path, flight, heading, before, power = [], 0, 0., 0., []
    fell, reflex, limp = False, LimpFall(), None
    for step in range(round(seconds / CONTROL_DT)):
        rotation = data.xmat[trunk].reshape(3, 3)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        heading += (yaw - before + math.pi) % math.tau - math.pi
        before = yaw
        position = data.qpos[root:root + 3]
        ahead, side = speed, 0.
        if test == "turn":
            side = turn
        elif steer:
            aim = -math.atan(position[1] / .8)
            side = float(np.clip(2. * (aim - heading), -1., 1.))
        now = step * CONTROL_DT
        if not go <= now < halt:
            ahead, side = JOG[0] if whole and halt <= now < halt + JOG[1] else 0., 0.
        simulation.session = simulation.running if go <= now < rest else simulation.standing
        if test == "shoved" and step in shoves:
            data.qvel[simulation.root_dof:simulation.root_dof + 2] += .25 * np.array(
                [math.cos(shoves[step]), math.sin(shoves[step])])
        simulation.set_velocity((ahead, 0., side))
        simulation.control_step()
        for _ in range(SUBSTEPS):
            simulation.physics_step()
            power.append(np.abs(data.ctrl * data.qvel[joints]).sum())
        grounded = any(0 in model.geom_bodyid[pair] for pair in data.contact.geom[:data.ncon])
        flight += not grounded
        if limp is None and reflex.trips(-data.xmat[trunk].reshape(3, 3)[2], simulation.adapter.body_gyro()):
            limp = round((step + 1) * CONTROL_DT, 2)
        path.append([*position, heading])
        if record is not None:
            record.append(data.qpos.copy())
        if data.xmat[trunk][8] < .5 or position[2] < .05:
            fell = True
            break
    path = np.array(path)
    time = len(path) * CONTROL_DT
    result = dict(seed=seed, fell=fell, limp_reflex_s=limp, seconds=round(time, 2), airborne=round(flight / len(path), 3),
                  distance=round(float(path[-1, 0]), 3), sideways=round(float(np.abs(path[:, 1]).max()), 3),
                  motor_watts=round(float(np.mean(power)), 2))
    past = np.flatnonzero(path[:, 0] >= 2.)
    result["two_metres_s"] = round((int(past[0]) + 1) * CONTROL_DT, 2) if len(past) else None
    if time > go + 2.5:
        section = path[round((go + 1.5) / CONTROL_DT):round(halt / CONTROL_DT) - (halt < seconds)]
        length = np.linalg.norm(np.diff(section[::15, :2], axis=0), axis=1).sum()
        result["speed"] = round(float(length / (len(section[::15]) - 1) / .3), 3)
        result["turn_rate"] = round(float((section[-1, 3] - section[0, 3]) / (len(section) * CONTROL_DT)), 3)
        if test == "turn":
            result["turn_wanted"] = turn
    if halt < seconds and not fell:
        result["drift_after_stop"] = round(float(np.linalg.norm(path[-1, :2] - path[-50, :2])), 3)
    if whole and not fell:
        result["moved_before"] = round(float(np.linalg.norm(path[:round(go / CONTROL_DT), :2] - path[0, :2], axis=1).max()), 3)
        result["stopping_distance"] = round(float(path[-1, 0] - path[round(halt / CONTROL_DT), 0]), 3)
        result["tilt_at_end"] = round(math.degrees(math.acos(min(1., data.xmat[trunk][8]))), 1)
        result["joint_speed_at_end"] = round(float(np.abs(data.qvel[joints]).max()), 3)
    return result


def summarize(trials):
    good = [trial for trial in trials if not trial["fell"]]
    median = lambda name: (round(float(np.median([t[name] for t in good if t.get(name) is not None])), 3)
                           if any(t.get(name) is not None for t in good) else None)
    summary = dict(trials=len(trials), stayed_up=len(good),
                   reflex_never_tripped=sum(t["limp_reflex_s"] is None for t in trials))
    for name in ("speed", "two_metres_s", "airborne", "sideways", "motor_watts", "drift_after_stop", "moved_before",
                 "stopping_distance"):
        summary[name] = median(name)
    for name in ("tilt_at_end", "joint_speed_at_end", "drift_after_stop"):
        if any(name in t for t in good):
            summary[f"worst_{name}"] = max(t[name] for t in good if name in t)
    summary["slowest"] = min((t["speed"] for t in good if "speed" in t), default=None)
    turned = [t["turn_rate"] / t["turn_wanted"] for t in good if "turn_wanted" in t]
    summary["turn_achieved"] = round(float(np.median(turned)), 2) if turned else None
    return {name: value for name, value in summary.items() if value is not None}


def _job(job):
    policy, test, seed, speed = job
    return run(policy, test, seed, speed=speed)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--walking", action="store_true", help="test Hiwonder's walking policy instead")
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=TESTS)
    parser.add_argument("--speeds", type=float, nargs="+", default=[1.6], help="requested speeds, m/s")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    policy = WALKING if args.walking else args.policy
    report = {}
    # Load once and fork, so that the workers share the model.
    load(policy)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        for speed in args.speeds:
            for test in args.tests:
                jobs = [(policy, test, args.seed + i, speed) for i in range(args.trials)]
                trials = list(pool.map(_job, jobs))
                report[f"{test} at {speed:g}"] = dict(summary=summarize(trials), trials=trials)
                print(f"{test:9s} {speed:g} m/s", summarize(trials), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(
            policy=policy.name if not args.walking else "Hiwonder walking.onnx",
            first_seed=args.seed, simulation=True, results=report), indent=1) + "\n")


if __name__ == "__main__":
    main()
