"""Train the pirouette on an ordinary processor.

    uv run python -m mjlab_microduck.wonderduck.pirouette.train runs/pirouette --minutes 30

Starts from Hiwonder's standing policy, which already keeps its balance, and asks for
small turns first.
"""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from ..flip.train import export
from ..flip.task import standing_policy
from ..running.train import Critic, learn
from .task import CLOCK, TO_GO, TURN, PirouetteTask


def from_standing():
    """Hiwonder's standing policy, with the clock and the turn that is left as new inputs that do nothing yet."""
    actor = standing_policy()
    with torch.no_grad():
        actor.mean[48:], actor.std[48:] = 0., 1.
        actor.std[CLOCK], actor.std[TO_GO] = .5, 3.
        actor.mlp[0].weight[:, 48:] = 0.
    return actor


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=Path, help="checkpoint of an earlier run")
    parser.add_argument("--robots", type=int, default=1024)
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--tidiness", type=float, default=.3, help="weight of the smooth-motion costs")
    parser.add_argument("--variety", type=float, default=.2, help="how much robots differ at first, 0 to 1")
    parser.add_argument("--furthest-goal", type=float, default=30., help="largest turn at first, degrees")
    parser.add_argument("--std", type=float, help="exploration noise at the start; default: 0.2, or as --start left it")
    parser.add_argument("--entropy", type=float, default=.001)
    parser.add_argument("--rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    task = PirouetteTask(args.robots, seed=args.seed, tidiness=args.tidiness, variety=args.variety,
                         furthest_goal=min(np.radians(args.furthest_goal), TURN))
    actor, critic = from_standing(), Critic(task.observe()[1].shape[1])
    if args.start:
        saved = torch.load(args.start, map_location="cpu", weights_only=True)
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
    if args.std or not args.start:
        actor.log_std.data.fill_(float(np.log(args.std or .2)))
    # It always turns to the same side, so left and right can't be treated alike.
    learn(task, actor, critic, args, save=partial(export, task="pirouette"), mirror=0.)


if __name__ == "__main__":
    main()
