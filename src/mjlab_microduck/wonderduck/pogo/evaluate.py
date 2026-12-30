"""Test the pogo stick policy on random robots and sticks, one at a time.

    uv run python -m mjlab_microduck.wonderduck.pogo.evaluate --out result.json

This uses the repository's replay simulator, not the fast one it was trained in. Each
trial has its own battery voltage, motor delay, floor grip, weight, spring, sliding
friction, sensor errors (a motion sensor mounted up to 2 degrees crooked, joint sensors
up to 0.6 degrees off, and noise) and way of being let go: up to 3 degrees crooked and
up to 2 cm above the floor. A trial counts as bounced if the duck neither fell, wandered off by 60 cm nor
stood still for a second in the whole time.

With ``--ride`` each trial is a whole ride: a person lets go, the duck stands still on the
stick, bounces for ``--seconds``, stops and stands still again until it is lifted off.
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
from ..running.fastsim import lighten
from ..running.task import small_rotation
from .stick import JOINT, STRAPS, STROKE, TIP, Stick, add_pogo_stick
from .task import SPRING_Q, STICK_V, TOUCH, tilted

POLICY = Path(__file__).resolve().parents[4] / "policies/pogo-stick/policy.onnx"
STILL = POLICY.with_name("still.onnx")
FIRST_SEED = 800000
SECONDS = 20.
STRAY, IDLE = .6, 1.
SUBSTEPS = round(CONTROL_DT / PHYSICS_DT)
TESTS = ("bounce", "shoved", "weak battery", "slippery floor", "late sensor")
UPRIGHT = 3.         # Degrees. After a stop command the bounce goes on until the duck feels this upright.
PATIENCE = 2.        # It settles for this many degrees more with every second that it has waited.
WAIT, HOLD = (2., 3.), 10.  # A ride: seconds of standing before the bounce, and after it.
SHOVE = .15          # m/s, sideways, every three seconds.


@lru_cache(maxsize=2)
def load(policy):
    def scene(spec):
        lighten(spec)
        add_pogo_stick(spec)

    args = parse_args(["velocity", str(policy), "--collision-profile", "full"], replay=True)
    args.customize_scene = scene
    simulation = VelocitySimulation(args)
    model = simulation.model
    simulation.clip_targets = True  # The robot's software holds targets inside the joints' travel.
    simulation.nominal = model.body_mass.copy(), model.body_inertia.copy(), model.body_ipos.copy()
    simulation.tip = model.geom(TIP).id
    perfect = simulation.observations

    def observations():
        """What the policy sees, through the sensors of the robot in this trial."""
        seen, rng = perfect().astype(float), simulation.noise
        now = seen[0, :6].copy()
        if simulation.late:  # The motion sensor lags a whole step, 20 ms, behind.
            seen[0, :6] = now if simulation.before is None else simulation.before
        simulation.before = now
        seen[0, :3] = simulation.crooked @ seen[0, :3] + rng.uniform(-.06, .06, 3)
        seen[0, 3:6] = simulation.crooked @ seen[0, 3:6] + rng.uniform(-.02, .02, 3)
        seen[0, 6:20] += simulation.offset + rng.uniform(-.005, .005, 14)
        simulation.seen = seen.astype(np.float32)
        return simulation.seen

    simulation.observations = observations
    simulation.bouncing = simulation.session
    simulation.straps = [model.equality(name).id for name in STRAPS]
    return simulation


def forces(simulation):
    """Push of the floor on the tip and on anything else, and the pull or push at each foot, in newtons."""
    model, data = simulation.model, simulation.data
    tip, rest, force = 0., 0., np.zeros(6)
    for index in range(data.ncon):
        pair = data.contact.geom[index]
        if model.geom_bodyid[pair].all() or data.contact.efc_address[index] < 0:
            continue
        mujoco.mj_contactForce(model, data, index, force)
        if simulation.tip in pair:
            tip += force[0]
        else:
            rest += force[0]
    straps = [np.linalg.norm(data.efc_force[:data.nefc][
        (data.efc_type[:data.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
        & (data.efc_id[:data.nefc] == strap)][:3]) for strap in simulation.straps]
    return tip, rest, max(straps)


def upright(observation, waited=0.):
    """Whether the duck feels upright enough to stop, ``waited`` seconds after it was asked to."""
    down = observation[0, 3:6]
    return bool(-down[2] > math.cos(math.radians(UPRIGHT + PATIENCE * waited)) * np.linalg.norm(down))


@lru_cache(maxsize=2)
def second_policy(path):
    return load_session(path)


def run(policy, test, seed, *, seconds=SECONDS, record=None, stick=Stick(), still=None):
    """One attempt. Returns what happened. With the policy ``still`` it is a whole ride, else only the bounce."""
    rng = np.random.default_rng(seed)
    simulation = load(policy)
    model, data, trunk = simulation.model, simulation.data, simulation.trunk
    model.body_mass[:], model.body_inertia[:], model.body_ipos[:] = simulation.nominal
    volts, grip, weight = rng.uniform(7., 8.2), rng.uniform(.6, 1.2), rng.uniform(.95, 1.05)
    volts = 6.6 if test == "weak battery" else volts
    grip = .35 if test == "slippery floor" else grip
    simulation.motor.model.actuator.vin = volts
    limit = volts * simulation.motor.model.kt.value / simulation.motor.model.R.value
    model.actuator_forcerange[:] = -limit, limit
    model.geom_friction[simulation.tip, 0] = grip
    model.body_mass[trunk] *= weight
    model.body_inertia[trunk] *= weight
    model.body_ipos[trunk] += rng.uniform(-.005, .005, 3)
    joints = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    model.dof_frictionloss[joints] = 0.  # Left over from the previous robot; updated every step.
    spring = model.joint(JOINT)
    model.jnt_stiffness[spring.id] = stick.stiffness * rng.uniform(.85, 1.15)
    model.dof_damping[spring.dofadr[0]] = stick.damping * rng.uniform(.5, 2.)
    model.dof_frictionloss[spring.dofadr[0]] = stick.friction * rng.uniform(.3, 2.5)
    mujoco.mj_setConst(model, data)
    simulation.late, simulation.before = test == "late sensor", None
    simulation.noise = np.random.default_rng(seed + 10**6)
    simulation.crooked = small_rotation(simulation.noise, 1, 2.)[0]
    simulation.offset = simulation.noise.uniform(-.01, .01, 14)
    simulation.adapter.lag = int(rng.integers(3, 7))
    simulation.reset()
    crooked = np.radians(rng.uniform(-3, 3, (2, 1)))
    data.qpos[:] = tilted(model.key("home").qpos, *crooked, np.zeros(1), rng.uniform(0, .02, 1))[0]
    mujoco.mj_forward(model, data)

    hops, heights, peak, idle, air, squeeze = 0, [], 0., 0., 0., 0.
    floor_peak, foot_peak, lean, power, times = 0., 0., 0., [], []
    when = None
    failure, steps, step = None, round(seconds / CONTROL_DT), 0
    begin, stop, settled, sway = 0, steps, 0., 0.
    if still:
        begin = round(rng.uniform(*WAIT) / CONTROL_DT)
        ask = begin + steps + int(rng.integers(0, 20))  # Any moment of a hop.
        stop = steps = ask + round(HOLD / CONTROL_DT)
    step = -1
    while step + 1 < steps:
        step += 1
        if test == "shoved" and step % 150 == 149:
            way = rng.uniform(0, 2 * math.pi)
            for start in (0, STICK_V):
                data.qvel[start:start + 2] += SHOVE * np.array([math.cos(way), math.sin(way)])
        if still and ask <= step < stop and upright(simulation.seen, (step - ask) * CONTROL_DT):
            stop, steps = step, step + round(HOLD / CONTROL_DT)
        bouncing = begin <= step < stop
        simulation.session = simulation.bouncing if bouncing else second_policy(still)
        simulation.control_step()
        for _ in range(SUBSTEPS):
            simulation.physics_step()
            tip, rest, foot = forces(simulation)
            power.append(np.abs(data.ctrl * data.qvel[joints]).sum())
            floor_peak, foot_peak = max(floor_peak, tip), max(foot_peak, foot)
            squeeze = max(squeeze, float(data.qpos[SPRING_Q]))
            if tip > TOUCH:
                if peak > .005:
                    hops += 1
                    heights.append(peak)
                    times.append(data.time)
                peak, idle = 0., idle + PHYSICS_DT
            else:
                peak, idle, air = max(peak, float(data.site(TIP).xpos[2])), 0., air + PHYSICS_DT
            if step >= stop and tip <= TOUCH:
                settled = (step + 1 - ask) * CONTROL_DT
            if rest > TOUCH:
                failure = "fell"
        if not bouncing or step == begin:
            idle = 0.
        if step >= stop + 100:  # From two seconds after the stop.
            sway = max(sway, math.degrees(np.linalg.norm(data.qvel[3:6])))
        lean = max(lean, math.degrees(math.acos(min(1., data.xmat[trunk][8]))))
        away = float(np.hypot(*data.qpos[:2]))
        if record is not None:
            record.append(data.qpos.copy())
        failure = failure or ("fell" if lean > 50 else "wandered off" if away > STRAY
                              else "stopped bouncing" if idle > IDLE
                              else "did not stop" if settled > 4. else None)
        if failure:
            when = "before" if step < begin else "bouncing" if bouncing else "after"
            break
    up = (step + 1) * CONTROL_DT
    extra = dict(failed_when=when, stop_seconds=round(settled, 2), turning_deg_s=round(sway, 1)) if still else {}
    return dict(**extra, seed=seed, bounced=failure is None, failure=failure, seconds=round(up, 2), hops=hops,
                hop_mm=round(1000 * float(np.median(heights)), 1) if heights else 0.,
                hops_per_second=round(hops / up, 2), in_the_air=round(air / up, 3),
                away_cm=round(100 * away, 1), largest_lean_deg=round(lean, 1),
                squeeze_mm=round(1000 * squeeze, 1), hit_the_stop=bool(squeeze > STROKE),
                floor_force_n=round(float(floor_peak), 1), one_foot_force_n=round(float(foot_peak), 1),
                mean_watts=round(float(np.mean(power)), 2), peak_watts=round(float(np.max(power)), 1))


def summarize(trials):
    summary = dict(trials=len(trials), bounced=sum(t["bounced"] for t in trials),
                   fell=sum(t["failure"] == "fell" for t in trials),
                   wandered_off=sum(t["failure"] == "wandered off" for t in trials),
                   stopped_bouncing=sum(t["failure"] == "stopped bouncing" for t in trials),
                   hit_the_stop=sum(t["hit_the_stop"] for t in trials))
    for name in ("seconds", "hops", "hop_mm", "hops_per_second", "in_the_air", "away_cm", "largest_lean_deg",
                 "squeeze_mm", "floor_force_n", "one_foot_force_n", "mean_watts", "peak_watts"):
        summary[name] = round(float(np.median([t[name] for t in trials])), 3)
    if "failed_when" in trials[0]:
        summary["failed_when"] = {when: sum(t["failed_when"] == when for t in trials)
                                  for when in ("before", "bouncing", "after")}
        done = [t for t in trials if t["bounced"]] or trials
        for name in ("stop_seconds", "turning_deg_s"):
            summary[name] = round(float(np.median([t[name] for t in done])), 2)
            summary["highest_" + name] = max(t[name] for t in done)
    summary["highest_one_foot_force_n"] = max(t["one_foot_force_n"] for t in trials)
    return summary


def _job(job):
    return run(*job[:3], seconds=job[3], still=job[4])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=TESTS)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--seconds", type=float, default=SECONDS, help="how long to bounce")
    parser.add_argument("--ride", action="store_true", help="stand, bounce, stop and stand again")
    parser.add_argument("--still", type=Path, default=STILL, help="the policy that stands, for --ride")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = {}
    still = args.still if args.ride else None
    load(args.policy)  # Load once and fork, so that the workers share the model.
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        for test in args.tests:
            trials = list(pool.map(_job, [(args.policy, test, args.seed + i, args.seconds, still) for i in range(args.trials)]))
            report[test] = dict(summary=summarize(trials), trials=trials)
            print(f"{test:15s}", summarize(trials), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(policy=args.policy.name, first_seed=args.seed, seconds=args.seconds,
                                            ride=args.ride,
                                            simulation=True, results=report), indent=1) + "\n")


if __name__ == "__main__":
    main()
