"""Train the long jump on an ordinary processor.

    uv run python -m mjlab_microduck.wonderduck.longjump.train runs/first --late --minutes 20
    uv run python -m mjlab_microduck.wonderduck.longjump.train runs/longjump --earlier \\
        --start runs/first/model_XXXXX.pt --minutes 90 --std 0.16 --follow 0 --fall-cost 3

The released running policy does the running and the jump policy only takes over near the
gap. In the first run it copies the running policy with the leap that ``search.py`` found
added, and then learns by trial and error. In the second run it takes over earlier, so
that it can also learn to place its steps.
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from mjlab_microduck.tasks.symmetry import _JOINT_PERM, _JOINT_SIGN, _OBS_PERM, _OBS_SIGN

from ..flip.train import fresh_actor
from ..running.policy import Actor, export
from ..running.train import Critic, learn
from .task import DISTANCE, LATE, LATE_SKILL, TAKEOVER, WIDTH, LongJumpTask, running_actor


def copy_leaps(task, actor, rounds=8, steps=160, updates=500, jitter=.05):
    """Teach the network to run on to the next touchdown and to leap from there.

    From the second round on the network moves the robots itself, so that it also
    learns what to do after its own mistakes.
    """
    runner = running_actor()
    optimizer = torch.optim.Adam(actor.mlp.parameters(), lr=1e-3)
    mirror = torch.tensor(_OBS_PERM), torch.tensor(_OBS_SIGN), torch.tensor(_JOINT_PERM), torch.tensor(_JOINT_SIGN)
    seen, wanted = [], []
    for turn in range(rounds):
        task.recent = {}
        for _ in range(steps):
            observation = torch.from_numpy(task.observe()[0])
            with torch.no_grad():
                example = runner(observation) + torch.from_numpy(task.example().astype(np.float32))
                action = (actor(observation) if turn else example).numpy()
            used = torch.from_numpy(task.in_charge())
            seen.append(observation[used])
            wanted.append(example[used])
            _, fell, timed_out, _ = task.step(action.astype(np.float64) + jitter * task.rng.normal(size=action.shape))
            task.restart(np.flatnonzero(fell | timed_out))
        x, y = torch.cat(seen), torch.cat(wanted)
        for group in optimizer.param_groups:
            group["lr"] = 1e-3 if turn < rounds - 1 else 3e-4
        for _ in range(updates):
            part = torch.randint(len(x), (4096,))
            obs, target = x[part], y[part]
            if torch.rand(()) < .5:  # A duck seen in a mirror leaps from the other foot.
                obs, target = obs[:, mirror[0]] * mirror[1], target[:, mirror[2]] * mirror[3]
            loss = (actor(obs) - target).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"copying, round {turn + 1}: {'copy' if turn else 'example'} cleared "
              f"{task.recent.get('cleared', 0):.0%}, error now {loss.item() ** .5:.3f} rad", flush=True)


def copy_earlier(task, actor, old, rounds=5, steps=150, updates=500, jitter=.05):
    """Teach the network to run on until ``LATE`` and then to do what ``old`` does."""
    runner = running_actor()
    optimizer = torch.optim.Adam(actor.mlp.parameters(), lr=1e-3)
    seen, wanted, turns = [], [], np.zeros(task.count, int)
    for turn in range(rounds):
        task.recent = {}
        for _ in range(steps):
            observation = torch.from_numpy(task.observe()[0])
            charged = task.in_charge()
            near = charged & ((task.distance() + task.width / 2 < LATE) | (turns > 0))
            turns = np.where(charged, turns + near, 0)
            with torch.no_grad():
                example = torch.where(torch.from_numpy(near & (turns <= LATE_SKILL))[:, None],
                                      old(observation), runner(observation))
                action = (actor(observation) if turn else example).numpy()
            used = torch.from_numpy(charged)
            seen.append(observation[used])
            wanted.append(example[used])
            _, fell, timed_out, _ = task.step(action.astype(np.float64) + jitter * task.rng.normal(size=action.shape))
            task.restart(np.flatnonzero(fell | timed_out))
        x, y = torch.cat(seen), torch.cat(wanted)
        for step in range(updates):
            for group in optimizer.param_groups:
                group["lr"] = 1e-3 if step < updates / 2 else 2e-4
            part = torch.randint(len(x), (4096,))
            loss = (actor(x[part]) - y[part]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"copying, round {turn + 1}: {'copy' if turn else 'example'} cleared "
              f"{task.recent.get('cleared', 0):.0%}, error now {loss.item() ** .5:.3f} rad", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=Path, help="checkpoint of an earlier run; default: copy the found leap")
    parser.add_argument("--late", action="store_true", help="take over just in time for the found leap; for the first run")
    parser.add_argument("--earlier", action="store_true", help="let a --start from a --late run take over earlier")
    parser.add_argument("--robots", type=int, default=1024)
    parser.add_argument("--minutes", type=float, default=40)
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--widest", type=float, default=.10, help="widest gap at the start, metres; grows by itself")
    parser.add_argument("--push", type=float, default=.1, help="largest shove, m/s")
    parser.add_argument("--tidiness", type=float, default=.3, help="weight of the calm-gait costs")
    parser.add_argument("--follow", type=float, default=3., help="pay for copying the leap of search.py")
    parser.add_argument("--fall-cost", type=float, default=1.5, help="points lost by falling")
    parser.add_argument("--hard", type=float, default=0., help="share of robots with a weak battery, and with slippery feet")
    parser.add_argument("--std", type=float, help="exploration noise at the start; default: 0.15, or as --start left it")
    parser.add_argument("--entropy", type=float, default=0.)
    parser.add_argument("--rate", type=float, default=2e-4)
    parser.add_argument("--warmup", type=int, default=40, help="updates that only teach the critic, for a new one")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    task = LongJumpTask(args.robots, widest=args.widest, seed=args.seed, push=args.push, tidiness=args.tidiness,
                        follow=args.follow, fall_cost=args.fall_cost, hard=args.hard,
                        takeover=LATE if args.late else TAKEOVER)
    critic = Critic(task.observe()[1].shape[1])
    if args.start:
        saved = torch.load(args.start, map_location="cpu", weights_only=True)
        actor = Actor()
        actor.load_state_dict(saved["actor"])
        fresh = args.earlier or "iteration" not in saved  # Only copied so far.
        if args.earlier:
            old = copy.deepcopy(actor)
            copy_earlier(task, actor, old)
            task.widest = args.widest
            torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict()), args.output / "copied.pt")
        if not fresh:
            critic.load_state_dict(saved["critic"])
    else:
        actor, fresh = fresh_actor(), True
        # Make a centimetre more or less stand out.
        actor.mean[DISTANCE], actor.std[DISTANCE], actor.mean[WIDTH], actor.std[WIDTH] = .15, .12, .5, .2
        copy_leaps(task, actor)
        task.widest = args.widest
        task.restart(np.arange(args.robots))
        torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict()), args.output / "copied.pt")
    if args.std or not args.start:
        actor.log_std.data.fill_(float(np.log(args.std or .15)))
    learn(task, actor, critic, args, warmup=args.warmup if fresh else 0, critic_rate=5e-4)


if __name__ == "__main__":
    main()
