"""Search for a motion that takes the WonderDuck from standing onto its head.

    uv run python experiments/headstand/find_tip_over.py --minutes 2

Tries hundreds of motions at a time on an ordinary processor, keeps the best
thirty and tries variations of those. The best one is played without feedback, so
it topples soon after it gets there. Training uses the states along the way as
practice starts; the policy has to learn to stop and balance by itself.
"""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from mjlab_microduck.wonderduck.cartwheel.task import AVERAGE
from mjlab_microduck.wonderduck.headstand_pose import GOAL_PITCH, GOAL_POSE, MOTION_FILE
from mjlab_microduck.wonderduck.running.fastsim import CONTROL_DT, RobotPool
from mjlab_microduck.wonderduck.running.task import world_down

SPACING, KNOTS, SECONDS = 0.1, 13, 1.8
JOINTS = [2, 3, 4, 5, 6]  # Left hip, knee and ankle, neck, head. The right leg mirrors the left.


def play(pool, motions):
    """Play each motion on the same average robot. Returns points, turn and the states."""
    n = len(motions)
    ids = np.arange(n)
    pool.reset(ids, np.tile(pool.home_qpos, (n, 1)), np.zeros((n, 20)), np.tile(AVERAGE, (n, 1)))
    turned, before, furthest, held, best, knock = (np.zeros(n) for _ in range(6))
    goal = np.array([GOAL_POSE[name] for name in pool.joint_names])
    turns, states = [], []
    for step in range(round(SECONDS / CONTROL_DT)):
        at = min(step * CONTROL_DT / SPACING, KNOTS - 1 - 1e-6)
        knot, part = int(at), at - int(at)
        bends = (1 - part) * motions[:, knot] + part * motions[:, knot + 1]
        targets = np.tile(pool.home, (n, 1))
        targets[:, 2:5], targets[:, 11:14], targets[:, 5:7] = bends[:, :3], -bends[:, :3], bends[:, 3:]
        pool.step(np.clip(targets, *pool.limits.T))
        down = np.nan_to_num(world_down(pool.qpos[:, 3:7]))
        pitch = np.arctan2(down[:, 0], -down[:, 2])
        turned += (pitch - before + math.pi) % (2 * math.pi) - math.pi
        before = pitch
        off_feet = pool.extra[:, :2].max(1) < 0.1
        error = np.abs(turned - GOAL_PITCH)
        up = (error < 0.45) & off_feet & (np.abs(down[:, 1]) < 0.3) & (pool.extra[:, 2:4].min(1) > 0.15)
        shape = np.exp(-((pool.qpos[:, 7:] - goal) ** 2).mean(1) / 0.25)
        slow = np.exp(-(error / 0.25) ** 2 - (pool.qvel[:, 4] / 1.5) ** 2)
        held += up * CONTROL_DT
        best = np.maximum(best, up * slow * (1 + shape))
        furthest = np.maximum(furthest, np.minimum(turned, GOAL_PITCH) * off_feet)
        knock = np.maximum(knock, pool.extra[:, 8])
        turns.append(turned.copy())
        states.append(np.concatenate([pool.qpos, pool.qvel], 1))
    points = furthest + 1.5 * best + 2 * held - 0.01 * np.maximum(knock - 60, 0)
    return np.nan_to_num(points, nan=-99.0), np.array(turns), states, knock


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=MOTION_FILE)
    parser.add_argument("--minutes", type=float, default=2)
    parser.add_argument("--motions", type=int, default=400, help="motions per round")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--start", type=Path, help="JSON list of joint angles to start the search from")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    pool = RobotPool(args.motions, "ground")
    low, high = pool.limits[JOINTS].T
    middle, width = np.tile(pool.home[JOINTS], (KNOTS, 1)), np.tile((high - low) * 0.35, (KNOTS, 1))
    best, winner, began, rounds = -np.inf, None, time.time(), 0
    if args.start:
        winner = middle = np.array(json.loads(args.start.read_text())["targets"])
        width = width * 0.15
    while time.time() - began < args.minutes * 60:
        motions = np.clip(middle + width * rng.normal(size=(args.motions, KNOTS, 5)), low, high)
        motions[0] = middle
        if winner is not None:
            motions[1] = winner
        points, turns, _, knock = play(pool, motions)
        order = np.argsort(-points)[:30]
        middle = 0.3 * middle + 0.7 * motions[order].mean(0)
        width = 0.35 * width + 0.65 * motions[order].std(0) + 0.012
        if points[order[0]] > best:
            best, winner = points[order[0]], motions[order[0]].copy()
        rounds += 1
        if rounds % 5 == 0:
            print(f"round {rounds}: {best:.2f} points, knock {knock[order[0]]:.0f} N", flush=True)
    _, turns, states, knock = play(pool, np.tile(winner, (args.motions, 1, 1)))
    turn = turns[:, 0]
    # Stop where it is closest to resting on its head; after that it topples.
    speed = np.array([state[0, 21 + 4] for state in states])
    last = int(np.argmin(np.abs(turn - GOAL_PITCH) + 0.05 * np.abs(speed)))
    print(f"gets to {math.degrees(turn[last]):.0f} degrees after {(last + 1) * CONTROL_DT:.2f} s, "
          f"hardest knock {knock[0]:.0f} N")
    frames = [np.r_[state[0, 2:21], state[0, 21:]].round(4).tolist() for state in states[:last + 1]]
    args.out.write_text(json.dumps(dict(
        joints=list(pool.joint_names), layout="height, quaternion wxyz, 14 joints, 20 velocities",
        targets=winner.round(4).tolist(), frames=frames)) + "\n")


if __name__ == "__main__":
    main()
