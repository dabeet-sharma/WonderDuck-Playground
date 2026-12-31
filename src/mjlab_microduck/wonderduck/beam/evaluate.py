"""Test the balance beam walk on random robots, one at a time.

    uv run python -m mjlab_microduck.wonderduck.beam.evaluate --out result.json

This uses the repository's replay simulator, not the fast one it was trained in.
Each trial has its own battery voltage, motor delay, floor grip, weight and starting
tilt, and a beam measurement that is a little off. A person has put the duck on the
start of a beam 40 mm high. It stands still for a second, walks to 12 cm before the end,
stops there and stands still for three seconds. ``--walking`` tests Hiwonder's walking
policy with the same steering, for comparison.

Two of the tests make the beam measurement worse: 0.1 s late, or three times as far off.

A trial counts as done if the duck did all of that without ever touching the floor, and
moved less than 2 cm in its last two seconds.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import math
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np

from ..flip.evaluate import load
from ..infer_velocity import CONTROL_DT
from ..running.evaluate import SUBSTEPS, LimpFall
from ..running.fastsim import WALKING
from ..running.task import yaw_of
from .task import HEIGHT, add_beam, stance, steering

POLICY = Path(__file__).resolve().parents[4] / "policies/balance-beam/policy.onnx"
FIRST_SEED = 960000
TESTS = ("walk", "shoved", "weak battery", "slippery beam", "late measurement", "rough measurement")
LENGTH, BEHIND = 1.6, .1  # Length of the beam, and how much of it is behind the duck at the start, metres.
FINISH = LENGTH - BEHIND - .12
HOLD, REST, LIMIT = 1., 3., 30.  # Seconds before walking, after stopping, and at most for the walk.


def simulator(policy, width):
    return load(policy, _change(width))


_CHANGES = {}


def _change(width):
    """The same function for the same width, so that ``load`` keeps its simulator."""
    return _CHANGES.setdefault(width, partial(add_beam, width=width, length=LENGTH, start=-BEHIND))


def run(policy, test, width, seed, *, speed=.15, record=None):
    """Run one robot and return what happened."""
    rng = np.random.default_rng(seed)
    simulation = simulator(policy, width)
    simulation.clip_targets = True  # The robot's software holds targets inside the joints' travel.
    model, data, root, trunk = simulation.model, simulation.data, simulation.root_qpos, simulation.trunk
    model.body_mass[:], model.body_inertia[:], model.body_ipos[:] = simulation.nominal
    volts, grip, weight = rng.uniform(7., 8.2), rng.uniform(.6, 1.3), rng.uniform(.95, 1.05)
    volts = 6.6 if test == "weak battery" else volts
    grip = .4 if test == "slippery beam" else grip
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
    home = model.key("home").qpos
    data.qpos[root:root + 21] = home[root:root + 21]
    data.qpos[root + 7:root + 21] = stance(home[root + 7:root + 21], width)[0]
    data.qpos[root + 1:root + 3] = rng.uniform(-.005, .005), home[root + 2] + HEIGHT + .002
    (roll, pitch), yaw = np.radians(rng.uniform(-2, 2, 2)), np.radians(rng.uniform(-3, 3))
    data.qpos[root + 3:root + 7] = [1, roll / 2, pitch / 2, yaw / 2]
    data.qpos[root + 3:root + 7] /= np.linalg.norm(data.qpos[root + 3:root + 7])
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    simulation.motor.reset(data.qpos)
    simulation.adapter.reset(data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]].astype(np.float32))
    side_bias, turn_bias = rng.uniform(-.003, .003), rng.uniform(-.02, .02)
    rough = 3. if test == "rough measurement" else 1.
    delay = 5 if test == "late measurement" else 0  # Control steps.
    seen = []
    floor = model.geom("ground").id
    push_times = {round(t / CONTROL_DT): rng.uniform(0, math.tau) for t in (3., 5., 7.)}
    reflex, limp, arrived, touched, fell, path, power = LimpFall(), None, None, False, False, [], []
    for step in range(round((HOLD + LIMIT + REST) / CONTROL_DT)):
        now = step * CONTROL_DT
        x, y = data.qpos[root:root + 2]
        yaw = float(yaw_of(data.qpos[None, root + 3:root + 7])[0])
        if arrived is None and x >= FINISH:
            arrived = now
        if arrived is not None and now >= arrived + REST or arrived is None and now > HOLD + LIMIT:
            break
        seen.append((y + rough * (side_bias + rng.uniform(-.004, .004)), yaw + rough * (turn_bias + rng.uniform(-.03, .03))))
        side, turn = steering(*seen[max(0, step - delay)])
        ahead = speed if now >= HOLD and arrived is None else 0.
        if test == "shoved" and step in push_times:
            data.qvel[simulation.root_dof:simulation.root_dof + 2] += .1 * np.array(
                [math.cos(push_times[step]), math.sin(push_times[step])])
        simulation.set_velocity((ahead, float(side), float(turn)))
        simulation.control_step()
        for _ in range(SUBSTEPS):
            simulation.physics_step()
            power.append(np.abs(data.ctrl * data.qvel[joints]).sum())
            touched |= bool((data.contact.geom[:data.ncon] == floor).any())
        if limp is None and reflex.trips(-data.xmat[trunk].reshape(3, 3)[2], simulation.adapter.body_gyro()):
            limp = round(now + CONTROL_DT, 2)
        path.append(data.qpos[root:root + 21].copy())
        if touched or data.xmat[trunk][8] < .5:
            fell = True
            break
    if record is not None:
        record.extend(path)
    path = np.array(path)
    result = dict(seed=seed, stayed_on=not fell, limp_reflex_s=limp, distance=round(float(path[:, 0].max()), 3),
                  off_middle_mm=round(float(np.abs(path[:, 1]).max()) * 1000, 1), motor_watts=round(float(np.mean(power)), 2))
    if arrived is not None:
        result["speed"] = round(FINISH / (arrived - HOLD), 3)
        if not fell:
            late = path[-round(2 / CONTROL_DT):, :2]
            result["moved_after_stop_mm"] = round(float(np.linalg.norm(late - late[0], axis=1).max()) * 1000, 1)
    result["done"] = bool(not fell and arrived is not None and result["moved_after_stop_mm"] < 20)
    return result


def summarize(trials):
    summary = dict(trials=len(trials), done=sum(t["done"] for t in trials), stayed_on=sum(t["stayed_on"] for t in trials),
                   reflex_never_tripped=sum(t["limp_reflex_s"] is None for t in trials))
    for name in ("distance", "speed", "off_middle_mm", "moved_after_stop_mm", "motor_watts"):
        values = [t[name] for t in trials if t.get(name) is not None]
        if values:
            summary[name] = round(float(np.median(values)), 3)
    return summary


def _job(job):
    return run(*job[:4], speed=job[4])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--walking", action="store_true", help="test Hiwonder's walking policy instead")
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=TESTS)
    parser.add_argument("--widths", type=float, nargs="+", default=[.08, .06, .05], help="beam widths, metres")
    parser.add_argument("--speed", type=float, default=.15, help="requested speed, m/s")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    policy = WALKING if args.walking else args.policy
    report = {}
    for width in args.widths:
        # Load once and fork, so that the workers share the model.
        simulator(policy, width)
        with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
            for test in args.tests:
                trials = list(pool.map(_job, [(policy, test, width, args.seed + i, args.speed) for i in range(args.trials)]))
                name = f"{test}, {width * 1000:g} mm"
                report[name] = dict(summary=summarize(trials), trials=trials)
                print(f"{name:22s}", summarize(trials), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(
            policy="Hiwonder walking.onnx" if args.walking else policy.name, speed=args.speed, beam_height=HEIGHT,
            beam_length=LENGTH, first_seed=args.seed, simulation=True, results=report), indent=1) + "\n")


if __name__ == "__main__":
    main()
