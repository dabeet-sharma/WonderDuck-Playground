"""Train the jump rope policy on an ordinary processor.

    uv run python -m mjlab_microduck.wonderduck.jumprope.train runs/jump-rope --minutes 40 --follow 1 --sink .01
"""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from ..flip.train import export, fresh_actor, imitate
from ..running.train import Critic, learn
from .task import COSINE, PLACE, SINE, TURNED, JumpRopeTask


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=Path, help="checkpoint of an earlier run")
    parser.add_argument("--robots", type=int, default=1024)
    parser.add_argument("--minutes", type=float, default=40)
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--sink", type=float, default=0., help="how far below its place the rope starts, metres")
    parser.add_argument("--passes", type=int, nargs=2, default=(1, 12), help="fewest and most skips in an attempt")
    parser.add_argument("--margin", type=float, default=.004, help="wanted space between rope and feet, metres")
    parser.add_argument("--hard", type=float, default=0., help="share of robots with a weak battery or slippery feet")
    parser.add_argument("--push", type=float, default=0., help="largest shove, m/s")
    parser.add_argument("--stray", type=float, default=1., help="weight of staying on the spot")
    parser.add_argument("--help-at-start", type=float, default=0., help="a steadying hand, from 1 (firm) to 0")
    parser.add_argument("--new-place", action="store_true", help="forget what --start made of the place input")
    parser.add_argument("--no-trip", action="store_true", help="go on after the rope touched the duck")
    parser.add_argument("--follow", type=float, default=0., help="pay for copying the skip of search.py")
    parser.add_argument("--tidiness", type=float, default=.3, help="weight of the smooth-motion costs")
    parser.add_argument("--std", type=float, help="exploration noise at the start; default: 0.2, or as --start left it")
    parser.add_argument("--entropy", type=float, default=.001)
    parser.add_argument("--rate", type=float, default=3e-4)
    parser.add_argument("--fall-cost", type=float, default=5.)
    parser.add_argument("--stride", type=float, default=1., help="below 1 for smaller steps, to finish a policy")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    task = JumpRopeTask(args.robots, seed=args.seed, sink=args.sink, passes=tuple(args.passes), margin=args.margin,
                        hard=args.hard, push=args.push, trip=not args.no_trip, follow=args.follow,
                        tidiness=args.tidiness, fall_cost=args.fall_cost, stray=args.stray, help=args.help_at_start)
    actor, critic = fresh_actor(), Critic(task.observe()[1].shape[1])
    actor.std[[SINE, COSINE]], actor.std[[TURNED, PLACE]] = .7, .3
    if args.start:
        saved = torch.load(args.start, map_location="cpu", weights_only=True)
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
        if args.new_place:
            with torch.no_grad():
                actor.std[PLACE] = .3
                actor.mlp[0].weight[:, PLACE] = 0.
    elif args.follow:
        imitate(task, actor, steps=150)
    if args.std or not args.start:
        actor.log_std.data.fill_(float(np.log(args.std or .2)))
    learn(task, actor, critic, args, warmup=10, average=.98, stride=args.stride,
          save=partial(export, task="jump_rope"))


if __name__ == "__main__":
    main()
