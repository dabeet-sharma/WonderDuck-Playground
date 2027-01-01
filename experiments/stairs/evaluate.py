"""Measure how high a step an exported policy can climb, in plain CPU MuJoCo.

    uv run python experiments/stairs/evaluate.py POLICY.onnx --heights 10 20 30

Each trial walks up a straight flight with its own start pose, speed, floor
friction and motor delay. The policy gets the deployed observation: it cannot
see the stairs. A steering command keeps it pointed uphill, as an operator would.
A trial succeeds when both feet stand on the landing with the trunk upright.
With --down it starts on the landing and has to reach the floor instead, and
with --stand it then has to stand still when the speed command stops.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from mjlab_microduck.wonderduck.infer_velocity import CONTROL_DT, PHYSICS_DT, VelocitySimulation, parse_args
from mjlab_microduck.wonderduck.tasks.stair_terrain import Staircase, add_columns

HALF_WIDTH = 1.
START_X = -.6
LANDING = .8
MAX_TILT_DEG = 55.
STAND_DRIFT = .03  # metres the trunk may drift in the last second of standing
TRAINING_CONTACT_TIME = .04


def simulate(policy, stairs, seed, *, seconds=None, profile="ground", on_step=None, contact_time=TRAINING_CONTACT_TIME,
             down=False, stand=0.):
    """Run one trial and return its outcome.

    ``down`` starts on the landing and walks down to the floor. ``stand`` is the
    time in seconds the robot then has to stand still, with no speed command.

    ``contact_time`` is the time constant of the stair contacts. Training uses
    0.04 s, which lets a foot sink several millimetres; smaller is harder.
    """
    rng = np.random.default_rng(seed)
    np.random.seed(seed)  # The inference adapter draws its motor delay here.
    friction, speed = rng.uniform(.6, 1.5), rng.uniform(.12, .22)
    start = np.array([rng.uniform(-.05, .35), rng.uniform(-.1, .1)])
    yaw = rng.uniform(-.25, .25)
    if down:
        start[0] = stairs.top_x + rng.uniform(.2, .5)
        yaw += math.pi

    def customize(spec):
        for geom in list(spec.worldbody.geoms):
            if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:
                spec.delete(geom)
        for index, geom in enumerate(add_columns(
                spec.worldbody, stairs, START_X, stairs.top_x + LANDING, HALF_WIDTH)):
            geom.name = f"stair_{index}"
            geom.solref = [contact_time, 1.]
            if contact_time >= TRAINING_CONTACT_TIME:
                # Same contact softness as the training terrain.
                geom.solimp = [.85, .95, .001, .5, 2.]

    args = parse_args(["velocity", str(policy), "--collision-profile", profile], replay=True)
    args.customize_scene = customize
    sim = VelocitySimulation(args)
    model, data = sim.model, sim.data
    feet = [model.site(f"{side}_foot").id for side in ("left", "right")]
    for side in ("left", "right"):
        model.geom(f"{side}_foot_collision").friction[0] = friction
    root = sim.root_qpos
    data.qpos[root:root + 2] = start
    if down:
        data.qpos[root + 2] += stairs.top_z
    data.qpos[root + 3:root + 7] = math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)
    mujoco.mj_forward(model, data)

    # Where the flight is behind the robot, in its direction of travel.
    goal = stairs.first_riser - .1 if down else stairs.top_x + .1
    seconds = seconds or 1.5 * abs(goal - start[0]) / speed + 3.
    outcome, highest, arrived, rest = "timeout", 0, None, None
    for step in range(round((seconds + stand) / CONTROL_DT)):
        rotation = data.xmat[sim.trunk].reshape(3, 3)
        heading = math.atan2(rotation[1, 0], rotation[0, 0])
        position = data.qpos[root:root + 3]
        # Aim at the centre line: the operator corrects sideways drift too.
        wanted = (math.pi + math.atan(position[1] / .5) * .5) if down else -math.atan(position[1] / .5) * .5
        error = (wanted - heading + math.pi) % (2. * math.pi) - math.pi
        steer = np.clip(1.5 * error, -.6, .6)
        sim.set_velocity((0., 0., 0.) if arrived is not None else (speed, 0., steer))
        sim.control_step()
        for _ in range(round(CONTROL_DT / PHYSICS_DT)):
            sim.physics_step()
        if on_step is not None:
            on_step(sim, step)
        foot = data.site_xpos[feet]
        tread = np.clip(np.floor((foot[:, 0] - stairs.first_riser) / stairs.tread_depth) + 1, 0, stairs.num_steps)
        planted = np.abs(foot[:, 2] - tread * stairs.step_height) < .012
        if planted.all():
            passed = stairs.num_steps - tread.max() if down else tread.min()
            highest = max(highest, int(passed))
        if math.degrees(math.acos(np.clip(data.xmat[sim.trunk][8], -1., 1.))) > MAX_TILT_DEG:
            outcome = "fell"
            break
        if (abs(position[1]) > HALF_WIDTH - .1 or position[0] < START_X + .1
                or position[0] > stairs.top_x + LANDING - .05):
            outcome = "off_course"
            break
        if arrived is None and highest >= stairs.num_steps and (position[0] < goal if down else position[0] > goal):
            if not stand:
                outcome = "success"
                break
            arrived = step
        if arrived is not None:
            elapsed = (step - arrived) * CONTROL_DT
            if rest is None and elapsed >= stand - min(stand, 1.):
                rest = position[:2].copy()
            if elapsed >= stand:
                # Standing means staying put, not marching on the spot across the floor.
                outcome = "success" if np.linalg.norm(position[:2] - rest) < STAND_DRIFT else "kept_moving"
                break
    return dict(seed=seed, outcome=outcome, treads=highest, seconds=round((step + 1) * CONTROL_DT, 2),
                friction=round(friction, 3), speed=round(speed, 3))


def _job(job):
    policy, height, depth, steps, seed, contact_time, down, stand = job
    return simulate(policy, Staircase(height, depth, steps), seed, contact_time=contact_time, down=down, stand=stand)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--heights", type=float, nargs="+", default=[5, 10, 15, 20, 25, 30, 35, 40], help="Step heights in mm")
    parser.add_argument("--tread", type=float, default=120., help="Tread depth in mm")
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--first-seed", type=int, default=0,
                        help="Seed of the first trial; score a policy on seeds that were not used to pick it")
    parser.add_argument("--contact-time", type=float, default=TRAINING_CONTACT_TIME,
                        help="Stair contact time constant in s; 0.04 as in training, 0.01 for hard steps")
    parser.add_argument("--down", action="store_true", help="Start on the landing and walk down to the floor")
    parser.add_argument("--stand", type=float, default=0.,
                        help="Seconds the robot has to stand still after the flight, with no speed command")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--json", type=Path, help="Also write every trial to this file")
    args = parser.parse_args()
    report = []
    with ProcessPoolExecutor(args.workers) as pool:
        for height in args.heights:
            jobs = [(args.policy, height / 1000., args.tread / 1000., args.steps, seed, args.contact_time,
                     args.down, args.stand)
                    for seed in range(args.first_seed, args.first_seed + args.trials)]
            trials = list(pool.map(_job, jobs))
            count = lambda name: sum(trial["outcome"] == name for trial in trials)
            print(f"{height:5.1f} mm: {count('success'):3d}/{len(trials)} reached the {'floor' if args.down else 'top'}, {count('fell')} fell, "
                  f"{count('timeout')} timed out, {count('off_course')} left the stairs, "
                  f"{count('kept_moving')} did not stand still, "
                  f"mean treads {np.mean([trial['treads'] for trial in trials]):.1f}/{args.steps}", flush=True)
            report.append(dict(step_height_mm=height, tread_depth_mm=args.tread, steps=args.steps,
                               contact_time_s=args.contact_time, first_seed=args.first_seed,
                               direction="down" if args.down else "up", stand_s=args.stand, trials=trials))
    if args.json:
        args.json.write_text(json.dumps(dict(policy=args.policy.name, results=report), indent=1) + "\n")


if __name__ == "__main__":
    main()
