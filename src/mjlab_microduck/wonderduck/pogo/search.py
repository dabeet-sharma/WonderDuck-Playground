"""Search for a bounce to start the training from.

    uv run python -m mjlab_microduck.wonderduck.pogo.search pump.json --minutes 5

Tries hundreds of settings of ``pump.Pump`` at a time, each on a few random robots and
sticks, keeps the best and tries variations of those.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from ..running.fastsim import CONTROL_DT
from ..running.task import world_down
from .pump import NUMBERS, Pump
from .stick import Stick
from .task import HOP, TOUCH, PogoTask


def score(task, settings, each, seconds):
    """Play each setting on ``each`` robots. Returns points, time up and typical hop height."""
    pool, everyone = task.pool, np.arange(task.count)
    task.push = 0.
    task.restart(everyone)
    pump = Pump(pool.home, {name: np.repeat(column, each) for name, column in zip(NUMBERS, settings.T)})
    alive, up, points, high, hops = (np.zeros(task.count) for _ in range(5))
    alive[:] = 1
    peak = np.zeros(task.count)
    # The robot reports what it feels one step late.
    down, gyro = world_down(pool.qpos[:, 3:7]), pool.qvel[:, 3:6].copy()
    steps = round(seconds / CONTROL_DT)
    for step in range(steps):
        targets = pump.act(step, down, gyro)
        down, gyro = np.nan_to_num(world_down(pool.qpos[:, 3:7])), np.nan_to_num(pool.qvel[:, 3:6]).copy()
        pool.step(np.clip(targets, *pool.limits.T))
        away = np.linalg.norm(np.nan_to_num(pool.qpos[:, :2], nan=9.), axis=1)
        alive *= (down[:, 2] < -.8) & (pool.extra[:, 8] < TOUCH) & (away < .4)
        up += alive
        touching = pool.extra[:, 0] > TOUCH
        height = np.clip(pool.extra[:, 2], 0, .1)
        landed = alive * touching * (peak > .005)
        hops += landed
        high += landed * peak
        peak = np.where(touching, 0, np.maximum(peak, height))
        points += alive * (.5 + 3 * np.clip(height / HOP, 0, 1) - 1. * away - .02 * np.abs(gyro).sum(1))
        if not alive.any():
            break
    group = lambda x: x.reshape(-1, each).mean(1)
    return group(points) / steps, group(up) * CONTROL_DT, group(high) / np.maximum(group(hops), 1e-6), group(hops)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--minutes", type=float, default=5)
    parser.add_argument("--settings", type=int, default=256, help="settings per round")
    parser.add_argument("--each", type=int, default=4, help="robots per setting")
    parser.add_argument("--foot-radius", type=float, default=Stick.foot_radius, help="metres")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    task = PogoTask(args.settings * args.each, seed=args.seed, stick=Stick(foot_radius=args.foot_radius))
    middle, width = np.array(list(NUMBERS.values())).T
    floor, began, rounds, seconds = width * .03, time.time(), 0, 1.5
    while time.time() - began < args.minutes * 60:
        settings = middle + width * rng.normal(size=(args.settings, len(middle)))
        settings[0] = middle
        points, up, high, hops = score(task, settings, args.each, seconds)
        best = np.argsort(-points)[:args.settings // 8]
        middle = .3 * middle + .7 * settings[best].mean(0)
        width = .3 * width + .7 * settings[best].std(0) + floor
        rounds += 1
        print(f"round {rounds}, {time.time() - began:.0f} s: best {up[best].mean():.2f} of {seconds:.1f} s up, "
              f"hops {high[best].mean() * 1000:.0f} mm, {hops[best].mean():.1f} hops, {points[best].mean():.3f} points",
              flush=True)
        if up[best].mean() > .8 * seconds:
            seconds = min(seconds * 1.3, 8.)
        args.output.write_text(json.dumps({name: round(float(value), 5) for name, value in zip(NUMBERS, middle)},
                                          indent=1) + "\n")


if __name__ == "__main__":
    main()
