"""Test the cartwheel on random robots, one at a time.

    uv run python -m mjlab_microduck.wonderduck.cartwheel.evaluate --out result.json

Same test as the front flip's: the repository's replay simulator, random battery,
motor delay, floor grip, weight and starting tilt, and Hiwonder's standing policy
before and after. A trial counts as landed if the trunk went round sideways exactly
once and the duck stands still and upright at the end. Turning forwards or
backwards does not count. As for the flip, three more tests end the skill 0.1 s early,
0.1 s late, and look whether the duck still stands after 10 s. ``--side left`` tests the mirrored policy of ``mirror.py``.
"""

import argparse
from functools import partial
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..flip import evaluate as flip
from ..running.task import world_down
from .task import SKILL, lean_of, sideways_turn

POLICY = Path(__file__).resolve().parents[4] / "policies/cartwheel/policy.onnx"
LEFT_POLICY = POLICY.with_name("policy-left.onnx")
TESTS = ("cartwheel", "weak battery", "slippery floor", "cut short", "runs long", "long hold")


def turning(down, before, side="right"):
    """The turn towards ``side`` since the last step, and the lean to that side now."""
    if side == "left":
        down = down * [1, -1, 1]
    return sideways_turn(down, before)[0], lean_of(down)[0]


def run(policy, test, seed, *, seconds=4., record=None, side="right", **settings):
    """One attempt. Returns what happened, with how far the chest or back tipped towards the floor."""
    motion = [] if record is None else record
    result = flip.run(policy, test, seed, seconds=seconds, record=motion, skill=SKILL,
                      turning=partial(turning, side=side), **settings)
    down = world_down(np.array(motion)[:, 3:7])
    result["off_axis_deg"] = round(float(np.degrees(np.arcsin(np.abs(down[:, 0]).max()))))
    return result


def summarize(trials):
    return flip.summarize(trials) | dict(off_axis_deg=float(np.median([t["off_axis_deg"] for t in trials])))


def _job(job):
    *job, side = job
    return run(*job, side=side)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, help="default: the released policy for that side")
    parser.add_argument("--side", choices=("right", "left"), default="right", help="the way it should go")
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=TESTS)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=flip.FIRST_SEED)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.policy = args.policy or (LEFT_POLICY if args.side == "left" else POLICY)
    report = {}
    flip.load(args.policy)  # Load once and fork, so that the workers share the model.
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        for test in args.tests:
            trials = list(pool.map(_job, [(args.policy, test, args.seed + i, args.side) for i in range(args.trials)]))
            report[test] = dict(summary=summarize(trials), trials=trials)
            print(f"{test:15s}", summarize(trials), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(policy=args.policy.name, side=args.side, first_seed=args.seed, simulation=True,
                                            results=report), indent=1) + "\n")


if __name__ == "__main__":
    main()
