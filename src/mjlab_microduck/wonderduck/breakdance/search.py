"""Search for a windmill to start the training from.

    uv run python -m mjlab_microduck.wonderduck.breakdance.search motion.json --minutes 8

Tries hundreds of motions at a time, keeps the best forty and tries variations of
those, like the cartwheel's search. A motion is scored on how far round the windmill
goes with the feet off the floor, on one average robot.

To make it longer, let a trained policy do the first part and search for the rest:

    uv run python -m mjlab_microduck.wonderduck.breakdance.search longer.json \
      --policy runs/breakdance/model_XXXXX.pt --keep 1.5
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from ..cartwheel.task import AVERAGE
from ..running.fastsim import CONTROL_DT, RobotPool
from ..running.policy import Actor
from ..running.task import world_down
from .measure import turns_since

SPACING, SECONDS = .1, 3.
GRIP = .6  # Of the plastic shell on the floor.


def begin(pool):
    n = pool.count
    pool.reset(np.arange(n), np.tile(pool.home_qpos, (n, 1)), np.zeros((n, 20)), np.tile(AVERAGE, (n, 1)))
    pool.set_body_friction(np.arange(n), np.full(n, GRIP))


def play_policy(pool, checkpoint, steps):
    """The joint targets a trained policy gives on the average robot."""
    actor = Actor()
    actor.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["actor"])
    begin(pool)
    action, speed, targets = np.zeros((1, 14)), np.zeros((1, 14)), []
    for _ in range(steps):
        seen = np.concatenate([pool.qvel[:1, 3:6], world_down(pool.qpos[:1, 3:7]), pool.qpos[:1, 7:] - pool.home,
                               speed, action, np.zeros((1, 13))], 1)
        speed = pool.qvel[:1, 6:].copy()
        with torch.no_grad():
            action = actor(torch.from_numpy(seen.astype(np.float32))).numpy().astype(float)
        targets.append(np.clip(pool.home + action[0], *pool.limits.T))
        pool.step(np.tile(targets[-1], (pool.count, 1)))
    return np.array(targets).reshape(-1, 14)


def score(pool, motions, opening=()):
    """Play ``opening`` and then each motion. Returns points, the spin and the roll."""
    n = len(motions)
    begin(pool)
    spun, rolled, on_feet, knock = (np.zeros(n) for _ in range(4))
    for step in range(len(opening) + round((motions.shape[1] - 1) * SPACING / CONTROL_DT)):
        if step < len(opening):
            targets = np.broadcast_to(opening[step], (n, 14))
        else:
            at = (step - len(opening)) * CONTROL_DT / SPACING + 1e-6
            knot, part = int(at), at - int(at)
            targets = (1 - part) * motions[:, knot] + part * motions[:, knot + 1]
        before = pool.qpos[:, 3:7].copy()
        pool.step(np.clip(targets, *pool.limits.T))
        spin, roll = turns_since(before, pool.qpos[:, 3:7])
        feet = pool.extra[:, :2].max(1) > .1
        spun, rolled = spun + spin * ~feet, rolled + roll
        on_feet += feet * (step * CONTROL_DT > .5) * CONTROL_DT
        knock = np.maximum(knock, pool.extra[:, 8])
    points = np.minimum(spun, rolled) + .15 * (spun + rolled) - on_feet - .004 * np.maximum(knock - 50, 0)
    return np.nan_to_num(points, nan=-99.), spun, rolled


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--minutes", type=float, default=8)
    parser.add_argument("--motions", type=int, default=600, help="motions per round")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=SECONDS, help="length of the whole motion")
    parser.add_argument("--policy", type=Path, help="checkpoint of a policy that does the first part")
    parser.add_argument("--keep", type=float, default=1.5, help="how much of that policy's motion to keep, seconds")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    pool = RobotPool(args.motions, "ground")
    low, high = pool.limits.T
    opening = play_policy(pool, args.policy, round(args.keep / CONTROL_DT)) if args.policy else np.zeros((0, 14))
    began_at = len(opening) * CONTROL_DT
    knots = round((args.seconds - began_at) / SPACING) + 1
    middle, width = np.tile(pool.home, (knots, 1)), np.tile((high - low) * .35, (knots, 1))
    best, winner, began, rounds = -np.inf, None, time.time(), 0
    while time.time() - began < args.minutes * 60:
        motions = np.clip(middle + width * rng.normal(size=(args.motions, knots, 14)), low, high)
        motions[0] = middle
        if winner is not None:
            motions[1] = winner
        points, spun, rolled = score(pool, motions, opening)
        order = np.argsort(-points)[:40]
        middle = .3 * middle + .7 * motions[order].mean(0)
        width = .35 * width + .65 * motions[order].std(0) + .012
        if points[order[0]] > best:
            best, winner = points[order[0]], motions[order[0]].copy()
        rounds += 1
        if rounds % 5 == 0:
            print(f"round {rounds}: spins {np.degrees(spun[order[0]]):.0f} degrees, "
                  f"rolls {np.degrees(rolled[order[0]]):.0f}, {best:.2f} points", flush=True)
            args.output.write_text(json.dumps(dict(
                times=[round(CONTROL_DT * k, 3) for k in range(len(opening))]
                + [round(began_at + SPACING * k, 3) for k in range(knots)],
                targets=np.round([*opening, *winner], 3).tolist())) + "\n")


if __name__ == "__main__":
    main()
