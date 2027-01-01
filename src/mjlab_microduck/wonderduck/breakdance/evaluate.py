"""Test the windmill on random robots, one at a time.

    uv run python -m mjlab_microduck.wonderduck.breakdance.evaluate --out result.json

Same test as the front flip's: the repository's replay simulator, random battery,
motor delay, floor grip, weight and starting tilt, and Hiwonder's standing policy
before and after. The grip of the plastic shell is random too. A trial counts as done
if the duck went round at least once in a windmill, with the feet off the floor, and
stands still and upright three seconds after it. See ``measure.py`` for what counts.

The duck lies on the floor when the standing policy takes it back. The robot's limp
reflex is watched by robotd's own rule: it is off during a skill and stays off until
the duck has stood upright and quiet for a second. If it trips after that, the motors
go slack for ``LIMP`` seconds. ``--strict`` keeps the reflex ready all the time instead,
which is harsher than the robot. Two more tests end the skill 0.1 s early and 0.1 s
late, and one looks whether the duck still stands 10 s after the start.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np

from ..flip import evaluate as flip
from ..running.evaluate import LimpFall
from ..running.fastsim import CONTROL_DT
from ..running.task import world_down
from .measure import TURN, turns_since
from .task import SKILL

POLICY = Path(__file__).resolve().parents[4] / "policies/breakdance/policy.onnx"
TESTS = ("windmill", "weak battery", "slippery floor", "cut short", "runs long", "long hold")
SECONDS = 1.3 + SKILL * CONTROL_DT + 3.
LIMP = 1.5  # How long the motors stay slack when the limp reflex trips; robotd's longest.
GRIP = .3, 1.2  # Of the plastic shell, in the other two tests.
SLIPPERY = .2  # Grip of the shell in the slippery test; the feet get 0.4.


def feet_on_floor(simulation, motion):
    """For each recorded pose, whether a foot touches the floor."""
    model, data, touching = simulation.model, mujoco.MjData(simulation.model), []
    for pose in motion:
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_collision(model, data)
        pairs = data.contact.geom[:data.ncon]
        world = (model.geom_bodyid[pairs] == 0).any(1)
        touching.append(bool((np.isin(pairs, simulation.feet).any(1) & world).any()))
    return np.array(touching)


def run(policy, test, seed, *, seconds=SECONDS, record=None, strict=False, **settings):
    """One attempt. Returns what happened."""
    motion = [] if record is None else record
    grip = SLIPPERY if test == "slippery floor" else np.random.default_rng([seed, 1]).uniform(*GRIP)
    result = flip.run(policy, test, seed, seconds=seconds, record=motion, skill=SKILL, body_grip=grip,
                      limp_for=LIMP, reflex=LimpFall(arming=not strict),
                      turning=lambda down, before: (0., 0.), **settings)
    poses = np.array(motion)
    feet = feet_on_floor(flip.load(policy), motion)
    spin, roll = turns_since(poses[:-1, 3:7], poses[1:, 3:7])
    spin, roll = np.cumsum(spin * ~feet[1:]), np.cumsum(roll)
    height = world_down(poses[:, 3:7])[:, 2]
    tipped = np.flatnonzero(height > -.5)
    turns = max(0., float(np.minimum(spin, roll).max()) / TURN)
    keep = ("seed", "standing", "limp_reflex_s", "times_limp", "body_force_n", "foot_force_n", "moved_m",
            "peak_watts")
    return {name: result[name] for name in keep} | dict(
        done=bool(turns >= 1 and result["standing"]), turns=round(turns, 2),
        shell_grip=round(float(grip), 2),
        down_s=round(len(tipped) * CONTROL_DT, 2),
        feet_on_floor_while_down_s=round(float((feet & (height > -.5)).sum()) * CONTROL_DT, 2))


def summarize(trials):
    summary = dict(trials=len(trials), done=sum(t["done"] for t in trials),
                   standing=sum(t["standing"] for t in trials),
                   went_limp=sum(t["times_limp"] > 0 for t in trials),
                   twice=sum(t["turns"] >= 2 for t in trials), fewest_turns=min(t["turns"] for t in trials))
    for name in ("turns", "down_s", "feet_on_floor_while_down_s", "body_force_n", "foot_force_n", "moved_m",
                 "peak_watts"):
        summary[name] = round(float(np.median([t[name] for t in trials])), 3)
    return summary


def _job(job):
    *job, strict = job
    return run(*job, strict=strict)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=TESTS)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=flip.FIRST_SEED)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--strict", action="store_true", help="keep the limp reflex ready all the time")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = {}
    flip.load(args.policy)  # Load once and fork, so that the workers share the model.
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        for test in args.tests:
            trials = list(pool.map(_job, [(args.policy, test, args.seed + i, args.strict) for i in range(args.trials)]))
            report[test] = dict(summary=summarize(trials), trials=trials)
            print(f"{test:15s}", summarize(trials), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(policy=args.policy.name, first_seed=args.seed, simulation=True,
                                            results=report), indent=1) + "\n")


if __name__ == "__main__":
    main()
