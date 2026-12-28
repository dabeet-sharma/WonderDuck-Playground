"""Train the run on an ordinary processor.

    uv run python -m mjlab_microduck.wonderduck.running.train runs/running --minutes 60

Starts from the released Microduck running policy (HannesVonEssen/microduck-running,
Apache-2.0), which already moves its legs in a run but falls over on a WonderDuck.
"""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from mjlab_microduck.tasks.symmetry import _JOINT_PERM, _JOINT_SIGN, _OBS_PERM, _OBS_SIGN

from .policy import Actor, export, from_microduck
from .task import RunningTask

REPOSITORY = "HannesVonEssen/microduck-running"
SHA256 = "052f6df6683fdae83deb369b7f2c7d13e45f87ed2907adee6e23b1ebf9dfe973"
STEPS, GAMMA, LAMBDA, CLIP = 24, .99, .95, .2


def download():
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # Plain download; works behind more firewalls.
    from huggingface_hub import hf_hub_download
    path = Path(hf_hub_download(REPOSITORY, "checkpoint.pt"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise SystemExit("This is not the released checkpoint (its checksum differs).")
    return path


class Critic(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(size, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(),
                                 nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x)[:, 0]


def learn(task, actor, critic, args, *, warmup=0, save=export, mirror=.5, average=0., stride=1.,
          critic_rate=None):
    """Improve ``actor`` on ``task`` until ``args.minutes`` or ``args.iterations`` run out.

    The task gives ``observe``, ``restart`` and ``step``; what ``step`` puts in
    ``info["tracked"]`` goes to the log. With ``in_charge`` it says which robots the
    policy moves at the moment, if not all. ``save`` writes the ONNX file. ``mirror`` is
    how strongly left and right must be treated alike; 0 for a one-sided motion. With
    ``average``, such as 0.98, ``save`` gets a running average of the policy, which is
    steadier than the policy at any one moment. ``stride`` below 1 makes smaller changes
    at a time, to finish a policy that no longer gets better in big steps. The critic
    learns at the policy's own, changing rate unless ``critic_rate`` is given.
    """
    observation, privileged = task.observe()
    optimizer = torch.optim.Adam([dict(params=list(actor.parameters())), dict(params=list(critic.parameters()))],
                                 lr=args.rate)
    rate = args.rate
    obs_perm, obs_sign = torch.tensor(_OBS_PERM), torch.tensor(_OBS_SIGN)
    act_perm, act_sign = torch.tensor(_JOINT_PERM), torch.tensor(_JOINT_SIGN)
    n, began = task.count, time.time()
    steady = copy.deepcopy(actor)
    log = (args.output / "log.jsonl").open("a")
    averages, falls, seconds = {}, 0, 0
    for iteration in range(args.iterations):
        buffer = {name: [] for name in ("obs", "priv", "action", "logp", "value", "reward", "done", "mean", "used")}
        for _ in range(STEPS):
            with torch.no_grad():
                obs, priv = torch.from_numpy(observation), torch.from_numpy(privileged)
                mean = actor(obs)
                std = actor.log_std.exp()
                action = mean + std * torch.randn_like(mean)
                logp = torch.distributions.Normal(mean, std).log_prob(action).sum(1)
                value = critic(priv)
            used = torch.from_numpy(task.in_charge()) if hasattr(task, "in_charge") else torch.ones(n, dtype=torch.bool)
            reward, fell, timed_out, info = task.step(action.numpy().astype(np.float64))
            over = np.flatnonzero(fell | timed_out)
            reward = torch.from_numpy(reward.astype(np.float32))
            late = np.flatnonzero(timed_out)
            if len(late):  # The run would have gone on: count what it was still worth.
                reward[late] += GAMMA * value[late]
            falls += int(fell.sum())
            for name, term in info["rewards"].items():
                averages[name] = averages.get(name, 0) + float(np.nan_to_num(term).mean()) / STEPS
            task.restart(over)
            observation, privileged = task.observe()
            for name, item in zip(buffer, (obs, priv, action, logp, value, reward,
                                           torch.from_numpy(fell | timed_out).float(), mean, used)):
                buffer[name].append(item)
        seconds += STEPS * n * .02
        data = {name: torch.stack(items) for name, items in buffer.items()}
        with torch.no_grad():
            following = critic(torch.from_numpy(privileged))
            advantage, running_sum = torch.zeros_like(data["value"]), 0
            for t in reversed(range(STEPS)):
                keep = 1 - data["done"][t]
                delta = data["reward"][t] + GAMMA * following * keep - data["value"][t]
                running_sum = delta + GAMMA * LAMBDA * keep * running_sum
                advantage[t] = running_sum
                following = data["value"][t]
            target = (advantage + data["value"]).flatten()
            advantage = advantage.flatten()
            used = data["used"].flatten()  # Steps that another policy took teach only the critic.
            advantage = (advantage - advantage[used].mean()) / (advantage[used].std() + 1e-8)
        teach = iteration >= warmup and int(used.sum()) >= 200  # Else the policy hardly had a say.
        flat = {name: data[name].flatten(0, 1) for name in ("obs", "priv", "action", "logp", "mean")}
        old_std = actor.log_std.detach().exp().clone()
        kls = []
        if iteration == warmup:  # The critic learned at a faster rate, which would wreck the policy.
            for group in optimizer.param_groups:
                group["lr"] = rate
        for _ in range(4):
            order = torch.randperm(n * STEPS)
            for part in order.chunk(4):
                obs, action = flat["obs"][part], flat["action"][part]
                mean, std = actor(obs), actor.log_std.exp()
                distribution = torch.distributions.Normal(mean, std)
                ratio = (distribution.log_prob(action).sum(1) - flat["logp"][part]).exp()
                gain, mine = advantage[part], used[part]
                policy_loss = -torch.min(ratio * gain, ratio.clamp(1 - CLIP, 1 + CLIP) * gain)[mine].mean()
                value_loss = (critic(flat["priv"][part]) - target[part]).square().mean()
                # A duck seen in a mirror should do the mirrored thing.
                some = slice(0, len(part) // 4)
                mirrored = actor(obs[some][:, obs_perm] * obs_sign)
                mirror_loss = (mirrored - (mean[some].detach()[:, act_perm] * act_sign)).square().mean()
                loss = value_loss
                if teach:
                    loss = loss + policy_loss - args.entropy * distribution.entropy().sum(1).mean() + mirror * mirror_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 1.)
                nn.utils.clip_grad_norm_(critic.parameters(), 1.)
                optimizer.step()
                with torch.no_grad():
                    old_mean = flat["mean"][part]
                    kl = (torch.log(std / old_std) + (old_std**2 + (old_mean - mean)**2) / (2 * std**2) - .5).sum(1)[mine].mean()
                    kls.append(float(kl) if teach else 0.)
                if teach:
                    if kl > .025 * stride:
                        rate = max(rate / 1.5, 2e-5 * stride)
                    elif 0 < kl < .007 * stride:
                        rate = min(rate * 1.5, 1e-3)
                    for group, fixed in zip(optimizer.param_groups, (None, critic_rate)):
                        group["lr"] = fixed or rate
                else:
                    optimizer.param_groups[1]["lr"] = 1e-3  # Only the critic learns yet.
        with torch.no_grad():
            for kept, new in zip(steady.parameters(), actor.parameters()):
                kept.lerp_(new, 1 - average)
        minutes = (time.time() - began) / 60
        done = minutes >= args.minutes or iteration == args.iterations - 1
        if iteration % 10 == 9 or done:
            row = dict(iteration=iteration + 1, minutes=round(minutes, 1),
                       falls_per_minute=round(falls / seconds * 60, 2),
                       **{name: round(float(value), 3) for name, value in info["tracked"].items()},
                       std=round(float(old_std.mean()), 3), rate=round(rate, 6), kl=round(float(np.mean(kls)), 4),
                       value_loss=round(float(value_loss.detach()), 3),
                       **{name: round(total / 10, 3) for name, total in averages.items()})
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            averages, falls, seconds = {}, 0, 0
        if iteration % 100 == 99 or done:
            path = args.output / f"model_{iteration + 1:05d}"
            torch.save(dict(actor=actor.state_dict(), steady=steady.state_dict(), critic=critic.state_dict(), iteration=iteration + 1),
                       path.with_suffix(".pt"))
            save(copy.deepcopy(steady), path.with_suffix(".onnx"))
        if done:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=Path, help="checkpoint of an earlier run; default: the Microduck policy")
    parser.add_argument("--robots", type=int, default=1024)
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--top-speed", type=float, default=1.6)
    parser.add_argument("--push", type=float, default=.15, help="largest shove, m/s")
    parser.add_argument("--tidiness", type=float, default=1., help="weight of the calm-gait costs")
    parser.add_argument("--std", type=float, help="exploration noise at the start; default: 0.35, or as --start left it")
    parser.add_argument("--entropy", type=float, default=.002)
    parser.add_argument("--rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    task = RunningTask(args.robots, top_speed=args.top_speed, seed=args.seed, push=args.push,
                       tidiness=args.tidiness)
    critic = Critic(task.observe()[1].shape[1])
    if args.start:
        saved = torch.load(args.start, map_location="cpu", weights_only=True)
        actor = Actor()
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
        warmup = 0
    else:
        actor = from_microduck(download(), task.pool.home)
        warmup = 15
    if args.std or not args.start:
        actor.log_std.data.fill_(float(np.log(args.std or .35)))
    learn(task, actor, critic, args, warmup=warmup)


if __name__ == "__main__":
    main()
