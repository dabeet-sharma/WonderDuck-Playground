"""Test the moonwalk on random robots, one at a time.

    uv run python -m mjlab_microduck.wonderduck.moonwalk.evaluate --out result.json

This uses the repository's replay simulator, not the fast one it was trained in.
Each trial has its own battery voltage, motor delay, floor grip, weight and starting
tilt, and a steering command holds the course. ``--walking`` tests Hiwonder's walking
policy going backward, for comparison.

The ``handover`` test is the whole routine as on the robot: Hiwonder's standing policy
holds the duck for a second, the moonwalk policy takes over and goes back for five
seconds, stops for a second and a half, and the standing policy takes it back. It
passes if the duck then stands still and upright. Every test also notes when the
robot's limp-when-falling reflex would have tripped.

A trial counts as a fall if the trunk tips past 60 degrees or drops to the floor, and
as a moonwalk if the duck stayed up, went back at least 5 cm/s, did more than half of
the way back sliding and not stepping, and raised its heels at least 25 degrees.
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

from ..flip.task import STANDING
from ..infer_velocity import CONTROL_DT, load_session
from ..running.evaluate import SUBSTEPS, LimpFall, load
from ..running.fastsim import WALKING
from ..running.task import yaw_of
from .motion import SOLE, Legs, soles
from .task import CLEAR, TOP_SPEED

POLICY = Path(__file__).resolve().parents[4] / "policies/moonwalk/policy.onnx"
FIRST_SEED = 900000
TESTS = ("straight", "shoved", "stop", "turn", "weak battery", "slippery floor", "handover")
HOLD, GLIDE, SETTLE = 1., 5., 1.5  # The handover test: seconds standing before, moonwalking, and stopped.


def look(legs, motion):
    """How much a recorded motion (one pose per policy step) looks like a moonwalk."""
    motion = np.asarray(motion)
    toes, heels = soles(legs, motion)
    yaw = yaw_of(motion[:, 3:7])
    heading = np.stack([np.cos(yaw), np.sin(yaw)], 1)
    lowest = np.minimum(toes[..., 2], heels[..., 2])
    up = np.degrees(np.arcsin(np.clip((heels[..., 2] - toes[..., 2]) / SOLE, -1, 1)))
    raised = np.argmax(up, 1)[1:]
    row = np.arange(len(raised))
    clear = np.abs(up[1:, 0] - up[1:, 1]) > 8  # One heel is plainly higher.
    pace = np.linalg.norm(np.diff(toes[..., :2], axis=0), axis=2) / CONTROL_DT
    along = np.einsum("nfi,ni->nf", np.diff(toes[..., :2], axis=0), heading[1:])
    back, down = np.clip(-along, 0, None), lowest[1:] < CLEAR
    return dict(
        slid_share=round(float((back * down).sum() / max(back.sum(), 1e-6)), 3), one_heel_up=round(float(clear.mean()), 3),
        lift_mm=round(float(np.percentile(lowest.max(1), 95)) * 1000, 1),
        both_feet_down=round(float((lowest < CLEAR).all(1).mean()), 3),
        heel_up_deg=round(float(np.percentile(up.max(1), 90)), 1),
        toe_slip=round(float(pace[row, raised][clear].mean()), 3) if clear.any() else None,
        slide_speed=round(float(pace[row, 1 - raised][clear].mean()), 3) if clear.any() else None)


@lru_cache(maxsize=2)
def legs_of(policy):
    return Legs(load(policy).model)


def run(policy, test, seed, *, speed=TOP_SPEED, seconds=10., record=None):
    """Run one robot and return what happened."""
    rng = np.random.default_rng(seed)
    simulation = load(policy)
    model, data, root, trunk = simulation.model, simulation.data, simulation.root_qpos, simulation.trunk
    model.body_mass[:], model.body_inertia[:], model.body_ipos[:] = simulation.nominal
    volts, grip, weight = rng.uniform(7., 8.2), rng.uniform(.6, 1.3), rng.uniform(.95, 1.05)
    volts = 6.6 if test == "weak battery" else volts
    grip = .4 if test == "slippery floor" else grip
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
    turn = rng.choice([-1., 1.]) * .4
    shoves = {round(t / CONTROL_DT): rng.uniform(0, math.tau) for t in (3., 5., 7.)}
    motion, headings, heading, before, power, fell = [], [], 0., 0., [], False
    reflex, limp = LimpFall(), None
    own = simulation.session
    if test == "handover":
        seconds = HOLD + GLIDE + SETTLE + 2.
        if not hasattr(simulation, "standing"):
            simulation.standing = load_session(STANDING)
    for step in range(round(seconds / CONTROL_DT)):
        now = step * CONTROL_DT
        if test == "handover":
            simulation.session = own if HOLD <= now < HOLD + GLIDE + SETTLE else simulation.standing
        yaw = float(yaw_of(data.qpos[None, root + 3:root + 7])[0])
        heading += (yaw - before + math.pi) % math.tau - math.pi
        before = yaw
        ahead, side = -speed, turn
        if test != "turn":  # Going backward, so it steers the other way round.
            aim = math.atan(data.qpos[root + 1] / .5)
            side = float(np.clip(1.5 * (aim - heading), -.5, .5))
        if test == "stop" and now >= seconds - 3:
            ahead = side = 0.
        if test == "handover" and not HOLD <= now < HOLD + GLIDE:
            ahead = side = 0.
        if test == "shoved" and step in shoves:
            data.qvel[simulation.root_dof:simulation.root_dof + 2] += .15 * np.array(
                [math.cos(shoves[step]), math.sin(shoves[step])])
        simulation.set_velocity((ahead, 0., side))
        simulation.control_step()
        for _ in range(SUBSTEPS):
            simulation.physics_step()
            power.append(np.abs(data.ctrl * data.qvel[joints]).sum())
        if limp is None and reflex.trips(-data.xmat[trunk].reshape(3, 3)[2], simulation.adapter.body_gyro()):
            limp = round((step + 1) * CONTROL_DT, 2)
        motion.append(data.qpos[root:root + 21].copy())
        headings.append(heading)
        if data.xmat[trunk][8] < .5 or data.qpos[root + 2] < .05:
            fell = True
            break
    simulation.session = own
    if record is not None:
        record.extend(motion)
    path = np.array(motion)
    first, last = round(1.5 / CONTROL_DT), round((seconds - 3) / CONTROL_DT) if test == "stop" else len(path)
    if test == "handover":
        first, last = round((HOLD + 1.5) / CONTROL_DT), round((HOLD + GLIDE) / CONTROL_DT)
    result = dict(seed=seed, fell=fell, limp_reflex_s=limp, seconds=round(len(path) * CONTROL_DT, 2),
                  motor_watts=round(float(np.mean(power)), 2))
    part = path[first:last]
    if len(part) > 100:
        time = (len(part) - 1) * CONTROL_DT
        along = np.diff(part[:, :2], axis=0) * -np.stack([np.cos(headings[first:last]), np.sin(headings[first:last])], 1)[1:]
        result |= dict(backward_speed=round(float(along.sum() / time), 3),
                       turn_rate=round((headings[first:last][-1] - headings[first]) / time, 3),
                       sideways=round(float(np.abs(path[:, 1]).max()), 3), **look(legs_of(policy), part))
        result["moonwalk"] = bool(not fell and result["backward_speed"] >= .05 and result["slid_share"] > .5
                                  and result["heel_up_deg"] >= 25)
        if test == "turn":
            result["turn_wanted"] = turn
    if test == "handover":
        still = float(np.linalg.norm(data.qvel[simulation.root_dof:simulation.root_dof + 6]))
        result["ended_standing"] = bool(not fell and data.xmat[trunk][8] > .95 and still < .5 and data.qpos[root + 2] > .09)
    if test in ("stop", "handover") and not fell:
        result["drift_after_stop"] = round(float(np.linalg.norm(path[-1, :2] - path[-50, :2])), 3)
    return result


def summarize(trials):
    good = [trial for trial in trials if not trial["fell"]]
    summary = dict(trials=len(trials), stayed_up=len(good), moonwalk=sum(t.get("moonwalk", False) for t in trials),
                   reflex_never_tripped=sum(t["limp_reflex_s"] is None for t in trials))
    if "ended_standing" in trials[0]:
        summary["ended_standing"] = sum(t["ended_standing"] for t in trials)
    for name in ("backward_speed", "slid_share", "one_heel_up", "lift_mm", "both_feet_down", "heel_up_deg", "toe_slip", "slide_speed",
                 "sideways", "motor_watts", "drift_after_stop"):
        values = [t[name] for t in good if t.get(name) is not None]
        if values:
            summary[name] = round(float(np.median(values)), 3)
    turned = [t["turn_rate"] / t["turn_wanted"] for t in good if "turn_wanted" in t]
    if turned:
        summary["turn_achieved"] = round(float(np.median(turned)), 2)
    return summary


def _job(job):
    return run(*job[:3], speed=job[3])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--walking", action="store_true", help="test Hiwonder's walking policy going backward instead")
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=TESTS)
    parser.add_argument("--speed", type=float, default=TOP_SPEED, help="requested backward speed, m/s")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    policy = WALKING if args.walking else args.policy
    # Load once and fork, so that the workers share the model.
    legs_of(policy)
    report = {}
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        for test in args.tests:
            trials = list(pool.map(_job, [(policy, test, args.seed + i, args.speed) for i in range(args.trials)]))
            report[test] = dict(summary=summarize(trials), trials=trials)
            print(f"{test:15s}", summarize(trials), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(
            policy="Hiwonder walking.onnx" if args.walking else policy.name, speed=args.speed,
            first_seed=args.seed, simulation=True, results=report), indent=1) + "\n")


if __name__ == "__main__":
    main()
