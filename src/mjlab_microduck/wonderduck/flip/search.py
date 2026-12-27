"""Search for a take-off that spins the duck forward as far as it can.

    uv run python -m mjlab_microduck.wonderduck.flip.search takeoff.json --minutes 7

Tries a thousand jumps at a time, keeps the best fifty and tries variations of
those. A jump is a list of leg, neck and head angles, one set every 0.06 s. It is
scored on how far the trunk turns before anything touches the floor again, and a
little on how long and how high it flies. Training starts from what this finds.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from ..running.fastsim import CONTROL_DT, RobotPool
from .task import TOUCH, spread

SPACING, KNOTS, STEPS = .06, 15, 50
KEPT_SECONDS = .66  # Later angles are played after the touchdown and don't matter.
JOINTS = [2, 3, 4, 5, 6]  # Left hip, knee and ankle, neck, head.


def score(pool, jumps):
    """Play each jump on the same average robot."""
    n = len(jumps)
    average = np.tile([4., 7.7, 1., 1., 1.] + [0.] * 6, (n, 1))
    pool.reset(np.arange(n), np.tile(pool.home_qpos, (n, 1)), np.zeros((n, 20)), average)
    turned, spin, stretch, best_spin, airtime, height = (np.zeros(n) for _ in range(6))
    over = np.zeros(n, bool)
    for step in range(STEPS):
        at = step * CONTROL_DT / SPACING
        knot = min(int(at), KNOTS - 2)
        part = at - knot
        pool.step(spread((1 - part) * jumps[:, knot] + part * jumps[:, knot + 1], pool.home, pool.limits))
        turn = np.nan_to_num(pool.qvel[:, 4]) * CONTROL_DT
        feet, body = pool.extra[:, :2].max(1) > TOUCH, pool.extra[:, 8] > TOUCH
        flying = ~feet & ~body & ~over
        turned += np.where(over, 0, turn)
        spin, stretch = np.where(flying, spin + turn, 0), np.where(flying, stretch + CONTROL_DT, 0)
        better = spin > best_spin
        best_spin, airtime = np.where(better, spin, best_spin), np.where(better, stretch, airtime)
        height = np.where(flying, np.maximum(height, pool.qpos[:, 2]), height)
        over |= body | (feet & (turned > 1) & (best_spin > 1))
    return np.nan_to_num(best_spin + 3 * airtime + 2 * np.minimum(height, .25)), best_spin, airtime


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--minutes", type=float, default=7)
    parser.add_argument("--jumps", type=int, default=1000, help="jumps per round")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    pool = RobotPool(args.jumps, "ground")
    low, high = pool.limits[JOINTS].T
    middle, width = np.tile(pool.home[JOINTS], (KNOTS, 1)), np.tile((high - low) * .35, (KNOTS, 1))
    best, winner, began, rounds = -np.inf, None, time.time(), 0
    while time.time() - began < args.minutes * 60:
        jumps = np.clip(middle + width * rng.normal(size=(args.jumps, KNOTS, 5)), low, high)
        jumps[0] = middle
        if winner is not None:
            jumps[1] = winner
        points, turned, airtime = score(pool, jumps)
        order = np.argsort(-points)[:50]
        middle = .3 * middle + .7 * jumps[order].mean(0)
        width = .35 * width + .65 * jumps[order].std(0) + .012
        if points[order[0]] > best:
            best, winner = points[order[0]], jumps[order[0]].copy()
        rounds += 1
        if rounds % 10 == 0:
            print(f"round {rounds}: turns {np.degrees(turned[order[0]]):.0f} degrees in the air, "
                  f"{airtime[order[0]]:.2f} s", flush=True)
            count = round(KEPT_SECONDS / SPACING) + 1
            args.output.write_text(json.dumps(dict(
                times=[round(SPACING * k, 3) for k in range(count)],
                targets=np.round(winner[:count], 3).tolist())) + "\n")


if __name__ == "__main__":
    main()
