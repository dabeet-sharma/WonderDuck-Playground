"""Train the moonwalk on an ordinary processor.

    uv run python -m mjlab_microduck.wonderduck.moonwalk.train runs/teacher --guided --minutes 15
    uv run python -m mjlab_microduck.wonderduck.moonwalk.train runs/moonwalk \\
        --teacher runs/teacher/model_XXXXX.pt --minutes 20

First a teacher learns to correct the drawing in ``motion.py`` until the duck stays up.
It is told the beat, which the robot can't do. Then the real policy, which starts as
Hiwonder's walking policy, copies the teacher and goes on learning without the beat.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import torch

from ..flip.train import imitate
from ..running.fastsim import WALKING
from ..running.policy import Actor, export as export_policy
from ..running.train import Critic, learn
from .task import MoonwalkTask


def export(actor, path):
    export_policy(actor, path)
    model = onnx.load(str(path))
    for entry in model.metadata_props:
        if entry.key == "task":
            entry.value = "moonwalk"
    onnx.save(model, str(path))


def from_walking():
    """Hiwonder's walking policy as a network that can go on learning."""
    graph = onnx.load(str(WALKING)).graph
    values = {item.name: torch.from_numpy(numpy_helper.to_array(item).copy()) for item in graph.initializer}
    actor = Actor()
    actor.mean.copy_(values["obs_normalizer._mean"][0])
    actor.std.copy_(values[graph.node[1].input[1]][0])
    actor.mlp.load_state_dict({name[4:]: value for name, value in values.items() if name.startswith("mlp.")})
    return actor


def corrector():
    """An untrained network that leaves the drawing nearly as it is."""
    actor = from_walking()
    actor.mean[48:], actor.std[48:] = 0., torch.tensor([.1, .1, .5] + [1.] * 10)
    for layer in actor.mlp:
        if hasattr(layer, "reset_parameters"):
            layer.reset_parameters()
    with torch.no_grad():
        actor.mlp[-1].weight *= .05
        actor.mlp[-1].bias *= 0
    return actor


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=Path, help="checkpoint of an earlier run; default: the walking policy")
    parser.add_argument("--robots", type=int, default=1024)
    parser.add_argument("--minutes", type=float, default=40)
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--partway", type=float, default=.5, help="share of attempts that start in the middle of a step")
    parser.add_argument("--guided", action="store_true", help="train a teacher that is told the beat")
    parser.add_argument("--plain", action="store_true", help="leave out the corrections of search.py")
    parser.add_argument("--teacher", type=Path, help="checkpoint of a teacher to copy first")
    parser.add_argument("--copy", type=int, default=6, help="rounds of copying the teacher")
    parser.add_argument("--push", type=float, default=.1, help="largest shove, m/s")
    parser.add_argument("--slip-cost", type=float, default=2., help="cost of the pushing toes slipping")
    parser.add_argument("--lift-cost", type=float, default=1., help="cost of lifting a foot off the floor")
    parser.add_argument("--slippery", type=float, default=0., help="share of robots on a floor with little grip")
    parser.add_argument("--tidiness", type=float, default=.5, help="weight of the calm-motion costs")
    parser.add_argument("--std", type=float, help="exploration noise at the start; default: 0.3, or as --start left it")
    parser.add_argument("--warmup", type=int, default=25, help="updates in which only the critic learns")
    parser.add_argument("--mirror", type=float, default=0., help="how strongly left and right must be treated alike")
    parser.add_argument("--entropy", type=float, default=.002)
    parser.add_argument("--rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    teacher = None
    if args.teacher:
        learned = torch.load(args.teacher, map_location="cpu", weights_only=True)
        teacher = Actor()
        teacher.load_state_dict(learned["actor"])
    task = MoonwalkTask(args.robots, seed=args.seed, partway=args.partway, push=args.push,
                        slip_cost=args.slip_cost, lift_cost=args.lift_cost, tidiness=args.tidiness, guided=args.guided, teacher=teacher,
                        waves=not args.plain, slippery=args.slippery)
    actor, critic = corrector() if args.guided else from_walking(), Critic(task.observe()[1].shape[1])
    if args.start:
        saved = torch.load(args.start, map_location="cpu", weights_only=True)
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
    elif teacher:
        critic.load_state_dict(learned["critic"])  # What a situation is worth hardly changes.
        imitate(task, actor, rounds=args.copy)
        torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict()), args.output / "copied.pt")
    if args.std or not args.start:
        actor.log_std.data.fill_(float(np.log(args.std or .3)))
    learn(task, actor, critic, args, warmup=args.warmup, save=export, mirror=args.mirror)


if __name__ == "__main__":
    main()
