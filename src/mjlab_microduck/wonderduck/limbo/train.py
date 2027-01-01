"""Train the limbo on an ordinary processor.

    uv run python -m mjlab_microduck.wonderduck.limbo.train runs/limbo --minutes 40

Starts from Hiwonder's walking policy, which is made to walk around a crouch instead of around
its usual pose. The height it has to stay under goes down as it learns.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
import torch

from ..moonwalk.train import from_walking
from ..running.policy import Actor, export as export_policy
from ..running.train import Critic, learn
from .task import CROUCHES, LOW, LimboTask, low_input


def export(actor, path):
    export_policy(actor, path)
    model = onnx.load(str(path))
    for entry in model.metadata_props:
        if entry.key == "task":
            entry.value = "limbo"
        if entry.key == "collision_profile":
            entry.value = LimboTask.profile
    onnx.save(model, str(path))


class LimboActor(Actor):
    """The walking policy's network around a crouch that depends on the height it is told.

    The joint angles it sees and the targets it gives are measured from that crouch, so
    Hiwonder's walk carries over. The crouch is part of the network and of its ONNX file.
    """

    def __init__(self):
        super().__init__()
        lows = low_input(np.array(CROUCHES["top"]))
        joints = np.array(CROUCHES["joints"])
        slopes = np.diff(joints, axis=0) / np.diff(lows)[:, None]
        bends = np.diff(slopes, axis=0, prepend=np.zeros((1, 14)), append=np.zeros((1, 14)))
        bends[-1] = -slopes[-1]  # It goes no lower than the last crouch.
        self.register_buffer("lows", torch.tensor(lows, dtype=torch.float32))
        self.register_buffer("bends", torch.tensor(bends, dtype=torch.float32))

    def crouch(self, low):
        """How far the joints are from standing in the crouch for the input ``low``."""
        return torch.relu(low - self.lows) @ self.bends

    def forward(self, obs):
        crouch = self.crouch(obs[:, LOW:LOW + 1])
        nothing = torch.zeros_like(crouch)
        seen = obs - torch.cat([nothing[:, :6], crouch, nothing, crouch, nothing[:, :13]], 1)
        return super().forward(seen) + crouch


def walking_start():
    """The walking policy, with the height as a new input that only sets the crouch yet."""
    actor = LimboActor()
    actor.load_state_dict(from_walking().state_dict(), strict=False)
    with torch.no_grad():
        actor.mean[51:], actor.std[51:] = 0., 1.
        actor.std[LOW] = .4
        actor.mlp[0].weight[:, 51:] = 0.
    return actor


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=Path, help="checkpoint of an earlier run; default: the walking policy")
    parser.add_argument("--robots", type=int, default=1024)
    parser.add_argument("--minutes", type=float, default=40)
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--lowest-bar", type=float, default=.20, help="lowest height asked for at first, metres")
    parser.add_argument("--deepest", type=float, default=.128, help="lowest height it is ever asked for, metres")
    parser.add_argument("--height-pay", type=float, default=1., help="how much staying low counts")
    parser.add_argument("--push", type=float, default=.1, help="largest shove, m/s")
    parser.add_argument("--slippery", type=float, default=0., help="share of robots on a floor with little grip")
    parser.add_argument("--tidiness", type=float, default=.5, help="weight of the calm-motion costs")
    parser.add_argument("--std", type=float, help="exploration noise at the start; default: 0.2, or as --start left it")
    parser.add_argument("--warmup", type=int, default=15, help="updates in which only the critic learns")
    parser.add_argument("--mirror", type=float, default=.5, help="how strongly left and right must be treated alike")
    parser.add_argument("--entropy", type=float, default=.002)
    parser.add_argument("--rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    task = LimboTask(args.robots, seed=args.seed, push=args.push, tidiness=args.tidiness, slippery=args.slippery,
                     lowest_bar=args.lowest_bar, deepest=args.deepest, height_pay=args.height_pay)
    actor, critic = walking_start(), Critic(task.observe()[1].shape[1])
    if args.start:
        saved = torch.load(args.start, map_location="cpu", weights_only=True)
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
    if args.std or not args.start:
        actor.log_std.data.fill_(float(np.log(args.std or .2)))
    learn(task, actor, critic, args, warmup=args.warmup, save=export, mirror=args.mirror)


if __name__ == "__main__":
    main()
