"""Test the pirouette on random robots, one at a time.

    uv run python -m mjlab_microduck.wonderduck.pirouette.evaluate --out result.json

Uses the front flip's simulator and random robots (battery, motor delay, floor grip,
weight, starting tilt), with a floor that also resists a foot twisting on the spot and
a gyro that is slightly off. Hiwonder's standing policy is in charge before and after.
A pirouette counts if the duck

- turns at least 300 degrees in one go with nothing but its left foot on the floor,
- faces within 15 degrees of where it faced at the start, after one turn, and
- stands still and upright at the end, without its body having touched the floor.

Two more tests end the skill 0.1 s early and 0.1 s late, in case the robot's timing is
off, and one looks whether the duck still stands after 10 s instead of 4. Each trial also
reports whether the robot's limp reflex would trip once the standing policy is back; the
robot switches that reflex off during a skill.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np

from ..flip.evaluate import FIRST_SEED, START, SUBSTEPS, load, randomize
from ..flip.task import TOUCH, TURN
from ..infer_velocity import CONTROL_DT, PHYSICS_DT
from ..running.evaluate import LimpFall
from ..running.task import world_down
from .task import SKILL, Compass, commands, gripping_feet, turn_since

POLICY = Path(__file__).resolve().parents[4] / "policies/pirouette/policy.onnx"
TESTS = ("pirouette", "weak battery", "slippery floor", "cut short", "runs long", "long hold")
TIMING = {"cut short": -5, "runs long": 5}  # Steps that the robot ends the skill early or late.


def floor_forces(simulation):
    """The floor's push on the left foot, the right foot and everything else, in newtons."""
    model, data = simulation.model, simulation.data
    push, force = np.zeros(3), np.zeros(6)
    for index in range(data.ncon):
        pair = data.contact.geom[index]
        if model.geom_bodyid[pair].all() or data.contact.efc_address[index] < 0:
            continue
        mujoco.mj_contactForce(model, data, index, force)
        part = next((side for side, foot in enumerate(simulation.feet) if foot in pair), 2)
        push[part] += force[0]
    return push


def run(policy, test, seed, *, seconds=4., start=START, record=None):
    """One attempt. Returns what happened."""
    rng = np.random.default_rng(seed)
    simulation = load(policy, gripping_feet)
    randomize(simulation, test, rng)
    model, data, root, trunk = simulation.model, simulation.data, simulation.root_qpos, simulation.trunk
    joints = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    begin = round((start + rng.uniform(-.3, .3)) / CONTROL_DT)
    skill = SKILL + TIMING.get(test, 0)
    seconds = 10. if test == "long hold" else seconds
    reflex, limp = LimpFall(), None  # The robot switches this reflex off while a skill runs.
    gyro_scale, gyro_offset = rng.uniform(.98, 1.02, 3), rng.uniform(-.02, .02, 3)
    heading, turned, stretch, longest, one_foot_time, hop_time = 0., 0., 0., 0., 0., 0.
    body_peak, foot_peak, lean, wander, stopped_at, place, power, compass = 0., 0., 0., 0., None, np.zeros(2), [], None
    for step in range(round(seconds / CONTROL_DT)):
        since = step - begin
        dancing = 0 <= since < skill
        simulation.session = simulation.flipping if dancing else simulation.standing
        order = np.zeros(3)
        if dancing:
            mujoco.mj_forward(model, data)
            gyro = simulation.adapter.body_gyro() * gyro_scale + gyro_offset
            if since == 0:
                compass = Compass(-data.xmat[trunk].reshape(3, 3)[2])
                compass.gyro = gyro
                _, heading = turn_since(data.qpos[None, root + 3:root + 7], 0.)
                place = data.qpos[root:root + 2].copy()
            else:
                compass.update(gyro)
            order[0], order[2] = commands(since, compass.turned)
        simulation.velocity = simulation.target_velocity = order
        simulation.clip_targets = True  # The robot's software holds targets inside the joints' travel.
        simulation.control_step()
        for _ in range(SUBSTEPS):
            simulation.physics_step()
            if since < 0:
                continue
            quaternion = data.qpos[None, root + 3:root + 7]
            power.append(np.abs(data.ctrl * data.qvel[joints]).sum())
            left, right, body = floor_forces(simulation)
            turn, heading = turn_since(quaternion, heading)
            turned += float(turn[0])
            foot_peak, body_peak = max(foot_peak, left, right), max(body_peak, body)
            lean = max(lean, math.acos(np.clip(-world_down(quaternion)[0, 2], -1, 1)))
            wander = max(wander, float(np.hypot(*(data.qpos[root:root + 2] - place))))
            if right < TOUCH and body < TOUCH and turned < TURN + .5:
                stretch += float(turn[0]) * (left >= TOUCH)
                one_foot_time += PHYSICS_DT * (left >= TOUCH)
                hop_time += PHYSICS_DT * (left < TOUCH)
            else:
                stretch = 0.
            longest = max(longest, stretch)
            if stopped_at is None and turned > TURN - math.radians(15):
                stopped_at = data.time
        if since < skill:
            reflex.ticks = 0
        elif limp is None and reflex.trips(-data.xmat[trunk].reshape(3, 3)[2], simulation.adapter.body_gyro()):
            limp = round((since + 1 - skill) * CONTROL_DT, 2)
        if record is not None:
            record.append(data.qpos.copy())
    moving = float(np.linalg.norm(data.qvel[:6]))
    standing = bool(data.xmat[trunk][8] > .95 and moving < .5 and data.qpos[root + 2] > .09 and body_peak < TOUCH)
    off = math.degrees(turned - TURN)
    return dict(
        seed=seed, done=bool(standing and abs(off) < 15 and math.degrees(longest) >= 300), standing=standing,
        limp_reflex_s=limp,
        degrees_off=round(off, 1), one_foot_deg=round(math.degrees(longest)), one_foot_s=round(one_foot_time, 2),
        both_feet_up_s=round(hop_time, 3),
        seconds_to_turn=None if stopped_at is None else round(stopped_at - begin * CONTROL_DT, 2),
        lean_deg=round(math.degrees(lean)), wandered_m=round(wander, 3), body_force_n=round(float(body_peak), 1),
        foot_force_n=round(float(foot_peak), 1), peak_watts=round(float(np.max(power)), 1))


def summarize(trials):
    summary = dict(trials=len(trials), done=sum(t["done"] for t in trials), standing=sum(t["standing"] for t in trials),
                   reflex_never_tripped=sum(t["limp_reflex_s"] is None for t in trials),
                   degrees_off=round(float(np.median([abs(t["degrees_off"]) for t in trials])), 1),
                   degrees_off_9_in_10=round(float(np.percentile([abs(t["degrees_off"]) for t in trials], 90)), 1))
    for name in ("one_foot_deg", "one_foot_s", "both_feet_up_s", "seconds_to_turn", "lean_deg", "wandered_m",
                 "foot_force_n", "peak_watts"):
        values = [t[name] for t in trials if t[name] is not None]
        if values:
            summary[name] = round(float(np.median(values)), 3)
    return summary


def _job(job):
    return run(*job)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=TESTS)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = {}
    load(args.policy, gripping_feet)  # Load once and fork, so that the workers share the model.
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        for test in args.tests:
            trials = list(pool.map(_job, [(args.policy, test, args.seed + i) for i in range(args.trials)]))
            report[test] = dict(summary=summarize(trials), trials=trials)
            print(f"{test:15s}", report[test]["summary"], flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(policy=args.policy.name, first_seed=args.seed, simulation=True,
                                            results=report), indent=1) + "\n")


if __name__ == "__main__":
    main()
