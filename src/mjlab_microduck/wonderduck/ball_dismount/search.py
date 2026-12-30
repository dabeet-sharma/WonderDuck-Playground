"""Search for a way off the ball that ends on the feet.

    uv run python -m mjlab_microduck.wonderduck.ball_dismount.search stepdown.json --minutes 10

Tries a hundred motions at a time, each from the same eight recorded moments on
the ball, keeps the best ten and tries variations of those. A motion is a list
of leg, neck and head angles, one set every 0.1 s, the same for both legs. It is
scored on how hard anything but the feet hits the floor and on whether the duck
stands at the end, with Hiwonder's standing policy in charge after 1.5 s.
Training starts from what this finds.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from ..flip.task import spread
from ..running.fastsim import CONTROL_DT
from .task import AFTER, SKILL, DismountTask

SPACING, KNOTS = .1, 16
JOINTS = [2, 3, 4, 5, 6]  # Left hip, knee and ankle, neck, head.


def score(task, motions, states):
    """Play every motion from each of ``states``; lower is better."""
    count, each = len(motions), len(states)
    task.rng = np.random.default_rng(0)
    task.restart(np.arange(task.count))
    # The same moments and the same average robot for every motion.
    pick = np.tile(states, count)
    state = task.states[pick]
    average = np.tile([4., 7.7, 1., 1., 1.] + [0.] * 6, (task.count, 1))
    task.pool.reset(np.arange(task.count), state[:, :28], state[:, 28:54], average, state[:, 54:])
    task.action[:] = task.before[:] = state[:, 54:] - task.pool.home
    ended, stood = np.zeros(task.count, bool), np.zeros(task.count, bool)
    for step in range(SKILL + AFTER):
        task.observe()
        at = min(step, SKILL - 1) * CONTROL_DT / SPACING
        knot = min(int(at), KNOTS - 2)
        part = at - knot
        bends = (1 - part) * motions[:, knot] + part * motions[:, knot + 1]
        targets = spread(np.repeat(bends, each, 0), task.pool.home, task.pool.limits)
        _, failed, done, _ = task.step(targets - task.pool.home)
        stood |= done & ~ended
        ended |= failed | done
    cost = np.minimum(task.knock, 150) / 100 + ~stood + np.clip(task.landing - 40, 0, 100) / 100
    per = lambda value: np.nan_to_num(value, nan=9.).reshape(count, each).mean(1)
    return per(cost), per(task.knock), per(stood)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--minutes", type=float, default=10)
    parser.add_argument("--motions", type=int, default=128, help="motions per round")
    parser.add_argument("--each", type=int, default=8, help="recorded moments each motion is tried from")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--start", type=Path, help="a motion from an earlier search, to refine")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    task = DismountTask(args.motions * args.each, seed=args.seed)
    low, high = task.pool.limits[JOINTS].T
    middle, width = np.tile(task.pool.home[JOINTS], (KNOTS, 1)), np.tile((high - low) * .25, (KNOTS, 1))
    if args.start:
        middle, width = np.array(json.loads(args.start.read_text())["targets"]), width * .3
    best, winner, began, rounds = np.inf, None, time.time(), 0
    while time.time() - began < args.minutes * 60:
        states = rng.integers(len(task.states), size=args.each)
        motions = np.clip(middle + width * rng.normal(size=(args.motions, KNOTS, 5)), low, high)
        motions[0] = middle
        if winner is not None:
            motions[1] = winner
        cost, knock, stood = score(task, motions, states)
        order = np.argsort(cost)[:10]
        middle = .3 * middle + .7 * motions[order].mean(0)
        width = .35 * width + .65 * motions[order].std(0) + .012
        winner, best = motions[order[0]].copy(), cost[order[0]]
        rounds += 1
        if rounds % 5 == 0:
            print(f"round {rounds}: knock {knock[order[0]]:.0f} N, standing at the end in {stood[order[0]]:.0%}; "
                  f"the middle motion: knock {knock[0]:.0f} N, standing {stood[0]:.0%}", flush=True)
            args.output.write_text(json.dumps(dict(
                times=[round(SPACING * k, 3) for k in range(KNOTS)], targets=np.round(middle, 3).tolist())) + "\n")


if __name__ == "__main__":
    main()
