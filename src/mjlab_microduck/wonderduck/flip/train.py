"""Train the front flip on an ordinary processor.

    uv run python -m mjlab_microduck.wonderduck.flip.train runs/flip --minutes 60

Starts from the take-off that ``search.py`` found, not from an earlier policy.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
import torch

from ..running.policy import Actor, export as export_policy
from ..running.train import Critic, learn
from .task import FlipTask


def export(actor, path, task="front_flip"):
    """Write the ONNX file, marked as a skill that also touches the floor with its body."""
    export_policy(actor, path)
    model = onnx.load(str(path))
    for entry in model.metadata_props:
        if entry.key == "collision_profile":
            entry.value = "ground"
        if entry.key == "task":
            entry.value = task
    onnx.save(model, str(path))


def fresh_actor():
    """An untrained network, with inputs scaled to the size they have in a flip."""
    actor = Actor()
    actor.std.copy_(torch.tensor([3.] * 3 + [.7] * 3 + [.6] * 14 + [6.] * 14 + [1.] * 14 + [.5] + [1.] * 12))
    with torch.no_grad():
        actor.mlp[-1].weight *= .1
    return actor


def imitate(task, actor, rounds=4, steps=100):
    """Teach the network the found take-off before the learning starts.

    From the second round on the network moves the robots itself, so that it also
    sees how to get back to the motion.
    """
    optimizer = torch.optim.Adam(actor.mlp.parameters(), lr=1e-3)
    seen, wanted = [], []
    for turn in range(rounds):
        task.restart(np.arange(task.count))
        for _ in range(steps):
            observation = torch.from_numpy(task.observe()[0])
            action, applies = task.example()
            seen.append(observation[applies])
            wanted.append(torch.from_numpy(action[applies].astype(np.float32)))
            if turn:
                with torch.no_grad():
                    own = actor(observation).numpy()
                lead = task.rng.uniform(size=(task.count, 1)) < .5
                action = np.where(lead, action, own)
            _, failed, ended, _ = task.step(action + task.rng.normal(0, .1, action.shape))
            task.restart(np.flatnonzero(failed | ended))
        inputs, targets = torch.cat(seen), torch.cat(wanted)
        for _ in range(4):
            for part in torch.randperm(len(inputs)).split(4096):
                loss = (actor(inputs[part]) - targets[part]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        print(f"copying the take-off, round {turn + 1}: error {float(loss.detach()) ** .5:.3f} rad", flush=True)
    task.recent.clear()
    task.restart(np.arange(task.count))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=Path, help="checkpoint of an earlier run")
    parser.add_argument("--robots", type=int, default=1024)
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--midair", type=float, default=.4, help="share of attempts that start part-way round")
    parser.add_argument("--airborne-bonus", type=float, default=3., help="extra pay for turning in the air")
    parser.add_argument("--floor-cost", type=float, default=1., help="cost of touching the floor with the head or body")
    parser.add_argument("--tidiness", type=float, default=.3, help="weight of the smooth-motion costs")
    parser.add_argument("--follow", type=float, default=5., help="pay for copying the take-off of search.py")
    parser.add_argument("--clean", type=float, default=0., help="cost of landing on more than the feet")
    parser.add_argument("--knock", type=float, default=1., help="weight of the cost of a hard knock on the head or body")
    parser.add_argument("--std", type=float, help="exploration noise at the start; default: 0.4, or as --start left it")
    parser.add_argument("--entropy", type=float, default=.002)
    parser.add_argument("--rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    task = FlipTask(args.robots, seed=args.seed, midair=args.midair, airborne_bonus=args.airborne_bonus,
                    tidiness=args.tidiness, floor_cost=args.floor_cost, follow=args.follow, clean=args.clean, knock=args.knock)
    actor, critic = fresh_actor(), Critic(task.observe()[1].shape[1])
    if args.start:
        saved = torch.load(args.start, map_location="cpu", weights_only=True)
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
    elif args.follow:
        imitate(task, actor)
    if args.std or not args.start:
        actor.log_std.data.fill_(float(np.log(args.std or .4)))
    learn(task, actor, critic, args, save=export)


if __name__ == "__main__":
    main()
