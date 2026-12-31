"""Search for a skip to start the training from.

    uv run python -m mjlab_microduck.wonderduck.jumprope.search hop.json --minutes 3

Tries hundreds of versions of ``hop.Hop`` at a time, each on a few random robots with
the rope turning, keeps the best and tries variations of those. The rope starts below the
floor and comes up as the hops get better.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from ..running.fastsim import CONTROL_DT, RobotPool
from ..running.task import world_down
from .hop import SIZE, Hop
from .rope import AXIS_HEIGHT, RADIUS, SHADOW, Turner, add_shadow

TOUCH, REACH = .1, .03   # Newtons, and metres up to which the rope's distance is measured.


def score(pool, rng, settings, each, turns, passes, sink):
    """Play each setting on ``each`` robots. Returns points, passes cleared and share still up."""
    n, u = pool.count, rng.uniform
    everyone = np.arange(n)
    parameters = np.column_stack([
        rng.choice([3, 4, 5, 6], n), u(7., 8.2, n), u(.9, 1.1, n), u(.6, 1.2, n), u(.97, 1.03, n),
        u(-.003, .003, (n, 3)), u(-.003, .003, (n, 3))])
    qpos = np.tile(pool.home_qpos, (n, 1))
    pool.reset(everyone, qpos, np.zeros((n, pool.model.nv)), parameters)
    hop, turner = Hop(pool.home, np.repeat(settings, each, 0)), Turner(n)
    turner.start(everyone, turns, passes)
    alive, points, cleared, closest = np.ones(n, bool), np.zeros(n), np.zeros(n), np.full(n, REACH)
    down, gyro = world_down(pool.qpos[:, 3:7]), pool.qvel[:, 3:6].copy()
    rope = np.column_stack([np.ones(n), np.zeros(n), np.zeros(n), np.full(n, AXIS_HEIGHT - sink), np.full(n, RADIUS),
                            np.zeros(n), np.zeros(n)])
    after = 0
    while after < 25:
        targets = hop.act(turner.before_bottom(), down, gyro)
        down, gyro = np.nan_to_num(world_down(pool.qpos[:, 3:7])), np.nan_to_num(pool.qvel[:, 3:6]).copy()
        rope[:, 5] = turner.angle
        rope[:, 6], _ = turner.step(CONTROL_DT)
        pool.set_rope(everyone, SHADOW, rope, REACH)
        pool.step(np.clip(targets, *pool.limits.T))
        near, _ = pool.read_rope()
        closest = np.minimum(closest, near)
        over = (turner.angle > .7) & (turner.angle < 3.) & (closest < REACH)  # Behind the duck again.
        points += alive * over * (np.clip(closest, -.008, .003) * 100 + 1.5 * (closest > .001))
        cleared += alive * over * (closest > .001)
        closest = np.where(over, REACH, closest)
        away = np.nan_to_num(np.abs(pool.qpos[:, :2]).max(1), nan=9.)
        alive &= (down[:, 2] < -.92) & (pool.extra[:, 8] < TOUCH) & (away < .08)
        points += alive * (.03 - .15 * away - .1 * np.square(down[:, 0]) - .05 * np.square(gyro).sum(1) / 50)
        after += not turner.turning().any()
    points += 3. * alive
    group = lambda x: x.reshape(-1, each).mean(1)
    return group(points), group(cleared), group(alive.astype(float))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=Path, help="go on from an earlier result")
    parser.add_argument("--minutes", type=float, default=3)
    parser.add_argument("--settings", type=int, default=128, help="settings per round")
    parser.add_argument("--each", type=int, default=4, help="robots per setting")
    parser.add_argument("--turns", type=float, default=1.5, help="of the rope, per second")
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--sink", type=float, default=.012, help="how far below its place the rope starts, metres")
    parser.add_argument("--width", type=float, default=1., help="how widely to vary at first")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    pool = RobotPool(args.settings * args.each, "ground", change=add_shadow)
    middle = np.array(json.loads(args.start.read_text())) if args.start else np.r_[.33, np.zeros(SIZE - 1)]
    width = args.width * np.r_[.015, .3, .03, .3, .03, .3, .03, np.full(SIZE - 7, .12)]
    floor, began, rounds, sink = width * .06, time.time(), 0, args.sink
    while time.time() - began < args.minutes * 60:
        settings = middle + width * rng.normal(size=(args.settings, SIZE))
        settings[0] = middle
        points, cleared, up = score(pool, rng, settings, args.each, args.turns, args.passes, sink)
        best = np.argsort(-points)[:args.settings // 8]
        middle = .4 * middle + .6 * settings[best].mean(0)
        width = .5 * width + .5 * settings[best].std(0) + floor
        rounds += 1
        if rounds % 5 == 0:
            print(f"round {rounds}, {time.time() - began:.0f} s: best {cleared[best].mean():.2f} of {args.passes} cleared with "
                  f"the rope {sink * 1000:.1f} mm low, {up[best].mean():.2f} up, {points[best].mean():.2f} points; "
                  f"middle {cleared[0]:.2f}, {up[0]:.2f} up", flush=True)
        if cleared[best].mean() > .7 * args.passes and up[best].mean() > .8:
            sink = max(0., sink - .001)
        args.output.write_text(json.dumps([round(float(value), 4) for value in middle]) + "\n")


if __name__ == "__main__":
    main()
