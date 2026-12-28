"""Search for a leap to start the training from.

    uv run python -m mjlab_microduck.wonderduck.longjump.search leap.json --minutes 4

One average robot runs with the running policy. From a touchdown of its left foot on,
changes are added to what the policy asks of the joints, for 0.6 seconds. The search
tries a thousand sets of changes at a time, keeps the best fifty and tries variations
of those. A leap is scored on the length of floor that it leaves untouched, and on
running on afterwards. It does not have to hold up on other robots; that is what the
training is for.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from ..cartwheel.task import AVERAGE
from ..running.fastsim import CONTROL_DT, RobotPool
from ..running.task import world_down, yaw_of
from .task import SPEED, running_actor, steering

SPACING, KNOTS = .06, 11
LEAP = round(SPACING * (KNOTS - 1) / CONTROL_DT)  # Policy steps.
AFTER = 45


class Runners:
    """Robots that run with the running policy and nothing in their way."""

    def __init__(self, count):
        self.pool, self.count = RobotPool(count), count
        self.actor = running_actor()
        everyone = np.arange(count)
        self.pool.reset(everyone, np.tile(self.pool.home_qpos, (count, 1)), np.zeros((count, 20)),
                        np.tile(AVERAGE, (count, 1)))
        self.action, self.velocity = np.zeros((count, 14)), np.zeros((count, 14))
        self.command = np.zeros((count, 3))

    def save(self):
        return [value[0].copy() for value in (self.pool.qpos, self.pool.qvel, self.action, self.velocity, self.command)]

    def restore(self, saved):
        qpos, qvel, action, velocity, command = (np.tile(value, (self.count, 1)) for value in saved)
        self.pool.reset(np.arange(self.count), qpos, qvel, np.tile(AVERAGE, (self.count, 1)))
        self.action, self.velocity, self.command = action, velocity, command

    def step(self, change=0.):
        pool = self.pool
        side = steering(yaw_of(pool.qpos[:, 3:7]), pool.qpos[:, 1])
        self.command += .2 * (np.column_stack([np.full(self.count, SPEED), np.zeros(self.count), side]) - self.command)
        seen = np.concatenate([pool.qvel[:, 3:6], world_down(pool.qpos[:, 3:7]), pool.qpos[:, 7:] - pool.home,
                               self.velocity, self.action, self.command, np.zeros((self.count, 10))], 1)
        self.velocity = pool.qvel[:, 6:].copy()
        with torch.no_grad():
            action = self.actor(torch.from_numpy(np.nan_to_num(seen).astype(np.float32))).numpy()
        self.action = action + change
        pool.step(np.clip(pool.home + self.action, *pool.limits.T))


def spread(knots):
    """Changes at the knots, as changes at every policy step."""
    at = np.arange(LEAP) * CONTROL_DT / SPACING
    low = np.minimum(at.astype(int), KNOTS - 2)
    part = (at - low)[:, None]
    return (1 - part) * knots[..., low, :] + part * knots[..., low + 1, :]


def untouched(first, furthest):
    """The longest stretch of floor that no foot touches, before or after, and where it starts.

    Given the first and furthest touch at every step (1e9 and -1e9 for none), one column per robot.
    """
    so_far = np.maximum.accumulate(furthest, 0)[:-1]
    to_come = np.minimum.accumulate(first[::-1], 0)[::-1][1:]
    lengths = np.where((so_far > -1e8) & (to_come < 1e8), to_come - so_far, 0)
    when = lengths.argmax(0)
    everyone = np.arange(first.shape[1])
    return lengths[when, everyone], so_far[when, everyone]


def score(runners, start, motions):
    """Try each motion. Returns points, the length of the leap and whether the robot stayed up."""
    pool, n = runners.pool, len(motions)
    runners.restore(start)
    changes = spread(motions)
    up, touches = np.ones(n, bool), []
    knock, tilt = np.zeros(n), np.zeros(n)
    for step in range(LEAP + AFTER):
        runners.step(changes[:, step] if step < LEAP else 0.)
        touches.append(pool.extra[:, 10:12].copy())
        down = np.nan_to_num(world_down(pool.qpos[:, 3:7]))
        up &= (down[:, 2] < -.6) & (pool.qpos[:, 2] > .06)
        tilt += np.square(down[:, :2]).sum(1) * CONTROL_DT
        knock = np.maximum(knock, pool.extra[:, 8])
    best, _ = untouched(*np.moveaxis(np.array(touches), 2, 0))
    points = best * up - .05 * tilt - .02 * (knock > 0) - .1 * ~up - .0004 * np.square(motions).sum((1, 2)) / KNOTS
    return np.nan_to_num(points, nan=-9.), best, up


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--minutes", type=float, default=4)
    parser.add_argument("--motions", type=int, default=1000, help="motions per round")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    runners = Runners(args.motions)
    # Up to speed, then on to the next touchdown of the left foot.
    before, step = True, 0
    while True:
        runners.step()
        step += 1
        touching = runners.pool.extra[0, 0] > .5
        if step > 100 and touching and not before:
            break
        before = touching
    start = runners.save()
    middle, width = np.zeros((KNOTS, 14)), np.full((KNOTS, 14), .35)
    width[:, [0, 1, 7, 8, 9, 10]] = .1  # Sideways joints and the head's turn matter less.
    best, winner, began, rounds = -np.inf, None, time.time(), 0
    while time.time() - began < args.minutes * 60:
        motions = middle + width * rng.normal(size=(args.motions, KNOTS, 14))
        motions[0] = middle
        if winner is not None:
            motions[1] = winner
        points, length, up = score(runners, start, motions)
        order = np.argsort(-points)[:50]
        middle = .3 * middle + .7 * motions[order].mean(0)
        width = .35 * width + .65 * motions[order].std(0) + .008
        if points[order[0]] > best:
            best, winner = points[order[0]], motions[order[0]].copy()
        rounds += 1
        if rounds % 5 == 0:
            print(f"round {rounds}: leaps {100 * length[order[0]]:.1f} cm (typical of the best "
                  f"{100 * np.median(length[order]):.1f}), {up.mean():.0%} stay up", flush=True)
            args.output.write_text(json.dumps(dict(
                times=[round(SPACING * k, 3) for k in range(KNOTS)], length_m=round(float(length[order[0]]), 3),
                changes=np.round(winner, 3).tolist())) + "\n")


if __name__ == "__main__":
    main()
