"""Train coming down from the headstand on an ordinary processor.

    uv run python -m mjlab_microduck.wonderduck.headstand_down.train runs/down --minutes 60
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..flip.train import export as export_skill, fresh_actor
from ..running.train import Critic, learn
from .task import DownTask


def export(actor, path):
    export_skill(actor, path, task="headstand_down")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=Path, help="checkpoint of an earlier run")
    parser.add_argument("--robots", type=int, default=1024)
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--knock-cost", type=float, default=1., help="cost of hitting the floor with the head or body")
    parser.add_argument("--any-way", action="store_true", help="allow rolling on over onto the back")
    parser.add_argument("--tidiness", type=float, default=.3, help="weight of the smooth-motion costs")
    parser.add_argument("--std", type=float, help="exploration noise at the start; default: 0.4, or as --start left it")
    parser.add_argument("--entropy", type=float, default=.002)
    parser.add_argument("--rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    task = DownTask(args.robots, seed=args.seed, knock_cost=args.knock_cost, tidiness=args.tidiness,
                    same_way=not args.any_way)
    actor, critic = fresh_actor(), Critic(task.observe()[1].shape[1])
    if args.start:
        saved = torch.load(args.start, map_location="cpu", weights_only=True)
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
    if args.std or not args.start:
        actor.log_std.data.fill_(float(np.log(args.std or .4)))
    learn(task, actor, critic, args, save=export)


if __name__ == "__main__":
    main()
