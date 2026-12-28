"""Train the pogo stick policy on an ordinary processor.

    uv run python -m mjlab_microduck.wonderduck.pogo.train runs/pogo --minutes 30
"""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from ..flip.train import export, fresh_actor, imitate
from ..running.train import Critic, learn
from .stick import Stick
from .task import HOP, PogoTask


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=Path, help="checkpoint of an earlier run")
    parser.add_argument("--robots", type=int, default=1024)
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--foot-radius", type=float, default=Stick.foot_radius, help="metres")
    parser.add_argument("--hop", type=float, default=HOP, help="wanted height of the tip, metres")
    parser.add_argument("--tilt", type=float, default=3., help="how crooked it may be let go, degrees")
    parser.add_argument("--push", type=float, default=0., help="largest shove, m/s")
    parser.add_argument("--tidiness", type=float, default=.3, help="weight of the smooth-motion costs")
    parser.add_argument("--follow", type=float, default=0., help="pay for copying the bounce of search.py")
    parser.add_argument("--help-at-start", type=float, default=0., help="a steadying hand, from 1 (firm) to 0")
    parser.add_argument("--std", type=float, help="exploration noise at the start; default: 0.3, or as --start left it")
    parser.add_argument("--entropy", type=float, default=.002)
    parser.add_argument("--rate", type=float, default=3e-4)
    parser.add_argument("--fall-cost", type=float, default=6.)
    parser.add_argument("--stride", type=float, default=1., help="below 1 for smaller steps, to finish a policy")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    task = PogoTask(args.robots, seed=args.seed, tidiness=args.tidiness, push=args.push, tilt=args.tilt,
                    hop=args.hop, follow=args.follow, help=args.help_at_start, stick=Stick(foot_radius=args.foot_radius))
    task.fall_cost = args.fall_cost
    actor, critic = fresh_actor(), Critic(task.observe()[1].shape[1])
    if args.start:
        saved = torch.load(args.start, map_location="cpu", weights_only=True)
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
    elif args.follow:
        imitate(task, actor)
    if args.std or not args.start:
        actor.log_std.data.fill_(float(np.log(args.std or .3)))
    learn(task, actor, critic, args, warmup=0 if args.start else 12, average=.98, stride=args.stride, save=partial(export, task="pogo_stick"))


if __name__ == "__main__":
    main()
