"""Train the windmill on an ordinary processor.

    uv run python -m mjlab_microduck.wonderduck.breakdance.train runs/breakdance --minutes 20

Starts from the motion that ``search.py`` found, not from an earlier policy.
"""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from ..flip.train import export, fresh_actor, imitate
from ..running.train import Critic, learn
from .task import SKILL, BreakdanceTask


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=Path, help="checkpoint of an earlier run")
    parser.add_argument("--copy", action="store_true", help="with --start: copy the motion again, if it has changed")
    parser.add_argument("--robots", type=int, default=1024)
    parser.add_argument("--minutes", type=float, default=20)
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--partway", type=float, default=.4, help="share of attempts that start part-way through")
    parser.add_argument("--floor-cost", type=float, default=1., help="cost of hard knocks")
    parser.add_argument("--tidiness", type=float, default=.3, help="weight of the smooth-motion costs")
    parser.add_argument("--follow", type=float, default=3., help="pay for copying the motion of search.py")
    parser.add_argument("--std", type=float, help="exploration noise at the start; default: 0.3, or as --start left it")
    parser.add_argument("--entropy", type=float, default=.002)
    parser.add_argument("--rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    task = BreakdanceTask(args.robots, seed=args.seed, midair=args.partway, airborne_bonus=0.,
                          tidiness=args.tidiness, floor_cost=args.floor_cost, follow=args.follow)
    actor, critic = fresh_actor(), Critic(task.observe()[1].shape[1])
    if args.start:
        saved = torch.load(args.start, map_location="cpu", weights_only=True)
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
    if args.copy or not args.start:
        imitate(task, actor, steps=SKILL + 50)
    if args.std or not args.start:
        actor.log_std.data.fill_(float(np.log(args.std or .3)))
    # It always goes the same way round, so left and right can't be treated alike.
    learn(task, actor, critic, args, save=partial(export, task="breakdance"), mirror=0.)


if __name__ == "__main__":
    main()
