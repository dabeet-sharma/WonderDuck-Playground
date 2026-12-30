"""Train stepping down from the basketball on an ordinary processor.

    uv run python -m mjlab_microduck.wonderduck.ball_dismount.train runs/dismount --minutes 60
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..flip.train import export as export_skill, fresh_actor
from ..running.train import Critic, learn
from ..flip.task import spread
from ..running.fastsim import CONTROL_DT
from .task import SKILL, DismountTask


def imitate(task, actor, path, rounds=4):
    """Teach the network the motion that search.py found, before the learning starts."""
    found = json.loads(Path(path).read_text())
    times, knots = np.array(found["times"]), np.array(found["targets"])
    steps = np.arange(SKILL) * CONTROL_DT
    bends = np.stack([np.interp(steps, times, column) for column in knots.T], 1)
    example = spread(bends, task.pool.home, task.pool.limits) - task.pool.home
    optimizer = torch.optim.Adam(actor.parameters(), lr=1e-3)
    for turn in range(rounds):
        seen, wanted = [], []
        for _ in range(250):
            observation = torch.from_numpy(task.observe()[0])
            mine = task.in_charge()
            lead = example[np.minimum(task.age, SKILL - 1)]
            seen.append(observation[mine])
            wanted.append(torch.from_numpy(lead[mine]).float())
            with torch.no_grad():
                own = actor(observation).numpy()
            # First the example moves the robots, then more and more the network itself.
            action = np.where(task.rng.uniform(size=(task.count, 1)) < 1 - turn / rounds, lead, own)
            _, failed, ended, _ = task.step(action + task.rng.normal(0, .05, action.shape))
            task.restart(np.flatnonzero(failed | ended))
        inputs, targets = torch.cat(seen), torch.cat(wanted)
        for _ in range(6):
            for part in torch.randperm(len(inputs)).split(4096):
                loss = (actor(inputs[part]) - targets[part]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        print(f"copying the found motion, round {turn + 1}: error {float(loss.detach()) ** .5:.3f} rad", flush=True)
    task.recent.clear()
    task.restart(np.arange(task.count))


def export(actor, path):
    export_skill(actor, path, task="ball_dismount")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=Path, help="checkpoint of an earlier run")
    parser.add_argument("--example", type=Path, help="a motion found by search.py, to copy first")
    parser.add_argument("--robots", type=int, default=1024)
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--knock-cost", type=float, default=1., help="cost of hitting the floor with anything but the feet")
    parser.add_argument("--tidiness", type=float, default=.3, help="weight of the smooth-motion costs")
    parser.add_argument("--std", type=float, help="exploration noise at the start; default: 0.4, or as --start left it")
    parser.add_argument("--entropy", type=float, default=.002)
    parser.add_argument("--rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    task = DismountTask(args.robots, seed=args.seed, knock_cost=args.knock_cost, tidiness=args.tidiness)
    actor, critic = fresh_actor(), Critic(task.observe()[1].shape[1])
    if args.start:
        saved = torch.load(args.start, map_location="cpu", weights_only=True)
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
    elif args.example:
        imitate(task, actor, args.example)
    if args.std or not args.start:
        actor.log_std.data.fill_(float(np.log(args.std or .4)))
    learn(task, actor, critic, args, save=export)


if __name__ == "__main__":
    main()
