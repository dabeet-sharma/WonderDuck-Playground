"""Train the balance beam walk on an ordinary processor.

    uv run python -m mjlab_microduck.wonderduck.beam.train runs/beam --minutes 40

Starts from Hiwonder's walking policy, on a beam that is wide enough for it.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
import torch

from ..moonwalk.train import from_walking
from ..running.policy import export as export_policy
from ..running.train import Critic, learn
from .task import WIDEST, BeamTask


def export(actor, path):
    export_policy(actor, path)
    model = onnx.load(str(path))
    for entry in model.metadata_props:
        if entry.key == "task":
            entry.value = "balance_beam"
    onnx.save(model, str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=Path, help="checkpoint of an earlier run; default: the walking policy")
    parser.add_argument("--robots", type=int, default=1024)
    parser.add_argument("--minutes", type=float, default=40)
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--width", type=float, default=WIDEST, help="width of the beam at the start, metres")
    parser.add_argument("--narrowest", type=float, default=.04)
    parser.add_argument("--pass-mark", type=float, default=.85, help="share that must stay on before it gets narrower")
    parser.add_argument("--lane", type=float, default=.03, help="how far from the middle a foot may stand for free, metres")
    parser.add_argument("--lane-cost", type=float, default=30., help="cost of setting the feet further apart than that")
    parser.add_argument("--push", type=float, default=.1, help="largest shove, m/s")
    parser.add_argument("--tidiness", type=float, default=.5, help="weight of the calm-motion costs")
    parser.add_argument("--std", type=float, help="exploration noise at the start; default: 0.2, or as --start left it")
    parser.add_argument("--warmup", type=int, help="updates in which only the critic learns; default: 15, or 0 with --start")
    parser.add_argument("--stride", type=float, default=1., help="below 1: smaller changes at a time, to finish a policy")
    parser.add_argument("--entropy", type=float, default=.001)
    parser.add_argument("--rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    task = BeamTask(args.robots, width=args.width, narrowest=args.narrowest, pass_mark=args.pass_mark,
                    lane=args.lane, lane_cost=args.lane_cost,
                    seed=args.seed, push=args.push, tidiness=args.tidiness)
    actor, critic = from_walking(), Critic(task.observe()[1].shape[1])
    if args.start:
        saved = torch.load(args.start, map_location="cpu", weights_only=True)
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
    if args.std or not args.start:
        actor.log_std.data.fill_(float(np.log(args.std or .2)))
    warmup = args.warmup if args.warmup is not None else 0 if args.start else 15
    learn(task, actor, critic, args, warmup=warmup, save=export, average=.98, stride=args.stride)


if __name__ == "__main__":
    main()
