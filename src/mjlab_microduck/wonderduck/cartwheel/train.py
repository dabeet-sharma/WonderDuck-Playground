"""Train the cartwheel on an ordinary processor.

    uv run python -m mjlab_microduck.wonderduck.cartwheel.train runs/cartwheel --minutes 40

Starts from the motion that ``search.py`` found, not from an earlier policy.
"""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from ..flip.train import export, fresh_actor, imitate
from ..running.fastsim import CONTROL_DT
from ..running.train import Critic, learn
from .task import CartwheelTask


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=Path, help="checkpoint of an earlier run")
    parser.add_argument("--robots", type=int, default=1024)
    parser.add_argument("--minutes", type=float, default=40)
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--partway", type=float, default=.4, help="share of attempts that start part-way round")
    parser.add_argument("--floor-cost", type=float, default=1., help="cost of knocks, and of touching after landing")
    parser.add_argument("--tidiness", type=float, default=.3, help="weight of the smooth-motion costs")
    parser.add_argument("--follow", type=float, default=3., help="pay for copying the motion of search.py")
    parser.add_argument("--grip", type=float, nargs=2, default=CartwheelTask.floor_grip, metavar=("LOW", "HIGH"),
                        help="floor grips to practise on")
    parser.add_argument("--volts", type=float, nargs=2, default=CartwheelTask.volts, metavar=("LOW", "HIGH"),
                        help="battery voltages to practise on")
    parser.add_argument("--timing", type=float, default=0., help="practise with the skill ended up to this many seconds early or late")
    parser.add_argument("--std", type=float, help="exploration noise at the start; default: 0.3, or as --start left it")
    parser.add_argument("--entropy", type=float, default=.002)
    parser.add_argument("--rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    CartwheelTask.floor_grip, CartwheelTask.volts = tuple(args.grip), tuple(args.volts)
    CartwheelTask.timing = round(args.timing / CONTROL_DT)
    task = CartwheelTask(args.robots, seed=args.seed, midair=args.partway, airborne_bonus=0.,
                         tidiness=args.tidiness, floor_cost=args.floor_cost, follow=args.follow)
    actor, critic = fresh_actor(), Critic(task.observe()[1].shape[1])
    if args.start:
        saved = torch.load(args.start, map_location="cpu", weights_only=True)
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
    else:
        imitate(task, actor)
    if args.std or not args.start:
        actor.log_std.data.fill_(float(np.log(args.std or .3)))
    # It always goes to the same side, so left and right can't be treated alike.
    learn(task, actor, critic, args, save=partial(export, task="cartwheel"), mirror=0.)


if __name__ == "__main__":
    main()
