"""Search for leg movements that put the duck's weight on the pushing toes.

    uv run python -m mjlab_microduck.wonderduck.moonwalk.search runs/first/model_XXXXX.pt waves.json

Whichever foot carries more weight grips, and the other one slides. A teacher that has
only learned to balance stands on the flat foot, so it slides the wrong one. Learning
did not find the way out of that by itself. This tries a thousand small corrections to
the drawing at a time, with the teacher keeping the balance, keeps the best sixty and
tries variations of those. The result is in ``waves.json``.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from ..running.fastsim import CONTROL_DT
from ..running.policy import Actor
from .motion import corrected, feet
from .task import MoonwalkTask, load_waves

SPEED, STEPS, SETTLED = .11, 200, 50


class Trial(MoonwalkTask):
    """Every robot follows its own drawing and does nothing but moonwalk."""

    def _drawn(self, early=0.):
        frames = self.drawn.shape[1]
        return self.drawn[np.arange(self.count), np.round((self.phase + early) * frames).astype(int) % frames]

    def begin(self, drawn):
        self.drawn = drawn
        self.restart(np.arange(self.count))
        self.phase[:], self.next_command[:], self.request[:] = .25, 10**6, [-SPEED, 0, 0]


def score(task, teacher):
    """Points for each drawing, and the share of weight on the pushing toes and how fast each foot slides."""
    up, points, sums = np.ones(task.count, bool), np.zeros(task.count), np.zeros((task.count, 5))
    for step in range(STEPS):
        with torch.no_grad():
            action = teacher(torch.from_numpy(task.observe()[0])).numpy().astype(np.float64)
        before = task.toes
        _, fell, _, info = task.step(action)
        up &= ~fell
        rewards = info["rewards"]
        if step < SETTLED:
            points += up * CONTROL_DT * rewards["upright"]
            continue
        pushing = np.stack([task.phase < .5, task.phase >= .5], 1)
        force = task.pool.extra[:, :2]
        load = (force * pushing).sum(1) / np.maximum(force.sum(1), 1.)
        pace = np.linalg.norm(task.toes[..., :2] - before[..., :2], axis=2) / CONTROL_DT
        push, slide = (pace * pushing).sum(1), (pace * ~pushing).sum(1)
        # How far the sliding foot is from where the drawing has it.
        late = np.minimum((np.abs(task.ahead - feet(task.phase, SPEED)[0]) * ~pushing).sum(1), .04)
        sums += up[:, None] * np.column_stack([load, push, slide, late, np.ones(task.count)])
        points += up * CONTROL_DT * (
            1 + rewards["upright"] + 4 * (np.clip(load, .2, .85) - .4) + 15 * np.clip(-task.forward, -.05, SPEED)
            - 6 * np.minimum(push, .4) - 12 * np.clip(slide - 2.5 * SPEED, 0, .6) - 3 * late / .015
            + .5 * rewards["off_floor"] / task.lift_cost + .1 * rewards["drawing"] + .3 * rewards["heel"]
            + .5 * rewards["off_course"])
    return np.nan_to_num(points, nan=-99.), sums[:, :4] / np.maximum(sums[:, 4:], 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--minutes", type=float, default=4)
    parser.add_argument("--further", action="store_true", help="start from the current waves.json")
    parser.add_argument("--drawings", type=int, default=1000, help="drawings per round")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    teacher = Actor()
    teacher.load_state_dict(torch.load(args.teacher, map_location="cpu", weights_only=True)["actor"])
    task = Trial(args.drawings, guided=True, waves=False, partway=0., push=0., seed=args.seed)
    plain = task.drawn.copy()
    middle = load_waves() if args.further else np.zeros((5, 5))
    width = np.outer([.05, .14, .14, .16, .14], [.5, 1, 1, .6, .6])
    began, rounds = time.time(), 0
    while time.time() - began < args.minutes * 60:
        waves = middle + width * rng.normal(size=(args.drawings, 5, 5))
        waves[0] = middle
        task.begin(corrected(plain, waves))
        points, ways = score(task, teacher)
        load, push, slide, late = ways.T
        order = np.argsort(-points)[:60]
        middle = .3 * middle + .7 * waves[order].mean(0)
        width = .4 * width + .6 * waves[order].std(0) + .003
        rounds += 1
        print(f"round {rounds}: best sixty have {load[order].mean():.0%} of the weight on the pushing toes, which slip at "
              f"{push[order].mean():.3f} m/s; the other foot slides at {slide[order].mean():.3f} m/s, "
              f"{1000 * late[order].mean():.0f} mm from its place", flush=True)
        args.output.write_text(json.dumps(dict(waves=np.round(middle, 4).tolist())) + "\n")


if __name__ == "__main__":
    main()
