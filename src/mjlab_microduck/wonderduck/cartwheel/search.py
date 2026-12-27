"""Search for a cartwheel to start the training from.

    uv run python -m mjlab_microduck.wonderduck.cartwheel.search motion.json --minutes 4

Tries hundreds of motions at a time, keeps the best forty and tries variations of
those. A motion is a list of angles for all 14 joints, one set every 0.1 s. It is
scored on how far it turns side over side and on ending upright, on one average
robot. It does not have to hold up on others; that is what the training is for.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from ..flip.task import TURN
from ..running.fastsim import CONTROL_DT, RobotPool
from ..running.task import world_down
from .task import AVERAGE, lean_of, sideways_turn

SPACING, KNOTS, STEPS = .1, 13, 70


def score(pool, motions):
    """Play each motion. Returns points, the furthest turn and how upright it ends."""
    n = len(motions)
    pool.reset(np.arange(n), np.tile(pool.home_qpos, (n, 1)), np.zeros((n, 20)), np.tile(AVERAGE, (n, 1)))
    turned, before, furthest, face_down, knock = (np.zeros(n) for _ in range(5))
    for step in range(STEPS):
        at = step * CONTROL_DT / SPACING
        knot = min(int(at), KNOTS - 2)
        part = min(at - knot, 1)
        pool.step(np.clip((1 - part) * motions[:, knot] + part * motions[:, knot + 1], *pool.limits.T))
        down = np.nan_to_num(world_down(pool.qpos[:, 3:7]))
        turned, before = turned + sideways_turn(down, before), lean_of(down)
        furthest = np.maximum(furthest, np.minimum(turned, TURN))
        face_down += down[:, 0] ** 2 * CONTROL_DT
        knock = np.maximum(knock, pool.extra[:, 8])
    height = np.exp(-np.square((pool.qpos[:, 2] - pool.home_qpos[2]) / .04))
    upright = np.clip(-down[:, 2], 0, 1) * (furthest > 4.5) * (turned < TURN + .8)
    points = furthest + 2 * upright * (1 + 2 * height) - 1.5 * face_down - .003 * np.maximum(knock - 40, 0)
    return np.nan_to_num(points, nan=-99.), furthest, upright


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--minutes", type=float, default=4)
    parser.add_argument("--motions", type=int, default=600, help="motions per round")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    pool = RobotPool(args.motions, "ground")
    low, high = pool.limits.T
    middle, width = np.tile(pool.home, (KNOTS, 1)), np.tile((high - low) * .35, (KNOTS, 1))
    best, winner, began, rounds = -np.inf, None, time.time(), 0
    while time.time() - began < args.minutes * 60:
        motions = np.clip(middle + width * rng.normal(size=(args.motions, KNOTS, 14)), low, high)
        motions[0] = middle
        if winner is not None:
            motions[1] = winner
        points, turned, upright = score(pool, motions)
        order = np.argsort(-points)[:40]
        middle = .3 * middle + .7 * motions[order].mean(0)
        width = .35 * width + .65 * motions[order].std(0) + .012
        if points[order[0]] > best:
            best, winner = points[order[0]], motions[order[0]].copy()
        rounds += 1
        if rounds % 5 == 0:
            print(f"round {rounds}: turns {np.degrees(turned[order[0]]):.0f} degrees, "
                  f"ends {upright[order[0]]:.2f} upright, {best:.2f} points", flush=True)
            args.output.write_text(json.dumps(dict(
                times=[round(SPACING * k, 3) for k in range(KNOTS)],
                targets=np.round(winner, 3).tolist())) + "\n")


if __name__ == "__main__":
    main()
