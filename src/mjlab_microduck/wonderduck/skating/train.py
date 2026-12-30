"""Teach a policy to skate on an ordinary processor.

    uv run python -m mjlab_microduck.wonderduck.skating.train runs/skating --minutes 40

The policy first copies the written gait in ``gait.py``, then practises on its own.
Longer training on a GPU can go on from the result, see scripts/prepare_skating_start.py.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..running.policy import Actor, export
from ..running.train import Critic, learn
from .task import SkatingTask


def imitate(task, actor, rounds=8, steps=150):
    """Copy the written gait. After the first round the network skates part of the time itself,
    so that it also sees how the gait recovers from the network's own mistakes."""
    seen, wanted = [], []
    optimizer = torch.optim.Adam(actor.mlp.parameters(), lr=1e-3)
    print(f"finding the beat in the hips: {np.degrees(task.learn_the_beat()):.0f} degrees off", flush=True)
    task.teacher.rest_phase = 0.
    observation = task.observe()[0]
    for turn in range(rounds):
        falls = 0
        leading = task.rng.uniform(size=(task.count, 1)) < (1. if turn == 0 else .2)
        for step in range(steps):
            seen.append(torch.from_numpy(observation))
            wanted.append(torch.from_numpy(task.taught.astype(np.float32)))
            action = task.taught
            if turn:
                with torch.no_grad():
                    action = np.where(leading, action, actor(seen[-1]).numpy())
            _, fell, ended, info = task.step(action + task.rng.normal(0, .05, action.shape))
            falls += fell.sum()
            if turn:
                task.follow_the_beat(np.flatnonzero(~leading[:, 0]))
            task.restart(np.flatnonzero(fell | ended))
            observation = task.observe()[0]
        inputs, targets = torch.cat(seen[-4 * steps:]), torch.cat(wanted[-4 * steps:])
        if turn == 0:
            actor.mean.copy_(inputs.mean(0))
            actor.std.copy_(inputs.std(0) + 1e-2)
            actor.mean[[49, *range(51, 61)]], actor.std[[49, *range(51, 61)]] = 0., 1.  # Always zero.
        for _ in range(3):
            for part in torch.randperm(len(inputs)).split(4096):
                loss = (actor(inputs[part]) - targets[part]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        minutes = steps * task.count * .02 / 60
        print(f"copying the written gait, round {turn + 1}: error {float(loss.detach()) ** .5:.3f} rad, "
              f"{falls / minutes:.2f} falls per minute, {info['tracked']['flat_out']:.2f} m/s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=Path, help="checkpoint of an earlier run; default: copy the written gait")
    parser.add_argument("--robots", type=int, default=1024)
    parser.add_argument("--minutes", type=float, default=40)
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--push", type=float, default=.2, help="largest bump, m/s")
    parser.add_argument("--tidiness", type=float, default=1., help="weight of the calm-motion costs")
    parser.add_argument("--follow", type=float, default=0., help="pay for staying close to the written gait")
    parser.add_argument("--std", type=float, help="exploration noise at the start; default: 0.12, or as --start left it")
    parser.add_argument("--entropy", type=float, default=.001)
    parser.add_argument("--rate", type=float, default=2e-4)
    parser.add_argument("--warmup", type=int, default=15, help="rounds in which only the critic learns")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    task = SkatingTask(args.robots, seed=args.seed, push=args.push, tidiness=args.tidiness, follow=args.follow)
    actor, critic = Actor(), Critic(task.observe()[1].shape[1])
    if args.start:
        saved = torch.load(args.start, map_location="cpu", weights_only=True)
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
    else:
        imitate(task, actor)
        torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict()), args.output / "copied.pt")
        export(actor, args.output / "copied.onnx")
    if args.std or not args.start:
        actor.log_std.data.fill_(float(np.log(args.std or .12)))
    learn(task, actor, critic, args, warmup=0 if args.start else args.warmup, average=.98)


if __name__ == "__main__":
    main()
