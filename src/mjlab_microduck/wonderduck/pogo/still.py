"""Stop bouncing and stand still on the pogo stick, so that a person can put the duck on or take it off.

    uv run python -m mjlab_microduck.wonderduck.pogo.still runs/still --minutes 30

The duck's feet are strapped ten centimetres above the floor, so it cannot get on or off
alone. This second policy holds it still before the bounce and after it. Practice starts
from moments that were recorded while the bounce policy was in charge, anywhere in a hop.
In a fifth of the attempts a person has just let go of the stick instead.

After a stop command the bounce goes on until the duck feels itself upright within UPRIGHT
degrees. That takes a fraction of a second, and stopping out of a lean is what tips it over.
"""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from ..running.policy import read
from ..flip.train import export, fresh_actor
from ..running.fastsim import CONTROL_DT
from ..running.task import world_down
from ..running.train import Critic, learn
from .evaluate import POLICY, UPRIGHT
from .stick import JOINT, STROKE
from .task import SPRING_Q, STICK_Q, TOUCH, PogoTask

HOLD = round(10 / CONTROL_DT)    # How long it must stay up. Standing on the rim of the foot takes seconds to tip.
SETTLE = round(1.5 / CONTROL_DT)  # After this it should not move at all any more.
PLACED = .2                      # Share of attempts that begin with a person letting go.
RECORDED = ("action", "before", "joint_velocity", "gyro", "down", "parameters", "spring", "encoder_offset",
            "crooked", "late", "air", "peak", "bounce", "going")


class StillTask(PogoTask):
    VOLTS, GRIP, LATE = (6.5, 8.2), (.3, 1.2), .45  # A safe stop matters most when things are not ideal.

    def __init__(self, count, *, bounce=POLICY, bounce_seconds=20., **options):
        self.moments = None
        super().__init__(count, **options)
        self.record(read(bounce), round(bounce_seconds / CONTROL_DT))
        self.restart(np.arange(count))

    def record(self, bounce, steps):
        """Bounce for a while and remember many moments of it, to begin the practice from.

        A long while, because the bounce drifts and turns more after twenty seconds than after five.
        """
        kept = {name: [] for name in (*RECORDED, "qpos", "qvel")}
        super().restart(np.arange(self.count))
        lost = np.zeros(self.count, bool)
        for step in range(steps):
            with torch.no_grad():
                action = bounce(torch.from_numpy(self.observe()[0])).numpy().astype(float)
            if step >= 50 and step % 9 == 0:  # Nine steps do not fit evenly into a hop.
                for name, values in kept.items():
                    source = self.pool if name in ("qpos", "qvel") else self
                    values.append(getattr(source, name)[~lost].copy())
            lost |= super().step(action)[1]
        self.moments = {name: np.concatenate(values) for name, values in kept.items()}
        # Mostly moments when a stop may begin, with some room for sensor errors, and some worse ones.
        lean = np.degrees(np.arccos(np.clip(-self.moments["down"][:, 2], -1, 1)))
        self.good, self.bad = np.flatnonzero(lean < UPRIGHT + 2), np.flatnonzero((lean >= UPRIGHT + 2) & (lean < 15))
        self.recent.clear()

    def restart(self, ids):
        super().restart(ids)
        if self.moments is None or not len(ids):
            return
        ids = np.asarray(ids)[self.rng.uniform(size=len(ids)) >= PLACED]
        pick = np.where(self.rng.uniform(size=len(ids)) < .8, self.rng.choice(self.good, len(ids)),
                        self.rng.choice(self.bad, len(ids)))
        begin = {name: values[pick] for name, values in self.moments.items()}
        for name in RECORDED:
            getattr(self, name)[ids] = begin[name]
        self.pool.set_spring(ids, JOINT, *begin["spring"].T)
        self.pool.reset(ids, begin["qpos"], begin["qvel"], begin["parameters"],
                        np.clip(self.pool.home + begin["action"], *self.pool.limits.T))

    def observe(self):
        actor, critic = super().observe()
        since = np.minimum(self.age * CONTROL_DT, 2)
        return actor, np.concatenate([critic, since[:, None]], 1).astype(np.float32)

    def step(self, action):
        if self.moments is None:
            return super().step(action)
        pool = self.pool
        self.age += 1
        self._shove()
        pool.step(np.clip(pool.home + action, *pool.limits.T))
        broken = ~np.isfinite(pool.qpos).all(1) | ~np.isfinite(pool.qvel).all(1)
        down = np.nan_to_num(world_down(pool.qpos[:, 3:7]))
        fell = broken | (down[:, 2] > -.75) | (pool.extra[:, 8] > TOUCH)
        super()._rewards(action, down, np.zeros(self.count))  # Only for its count of the time in the air.
        rewards = self._still(action, down, self.age > SETTLE)
        reward = np.nan_to_num(sum(rewards.values())) * CONTROL_DT - self.fall_cost * fell
        self.before, self.action = self.action, action.copy()
        ended = (self.age >= HOLD) & ~fell
        for i in np.flatnonzero(ended | fell):
            self._note("held", ended[i])
        for i in np.flatnonzero(self.age == SETTLE):
            self._note("lifted_late", self.air[i] > 0)
        return reward, fell, ended, dict(rewards=rewards, tracked=self.recent)

    def _still(self, action, down, settled):
        pool, k = self.pool, self.tidiness
        bell = lambda x, width: np.exp(-np.square(x / width))
        joints = pool.qpos[:, 7:21] - pool.home
        planted = pool.extra[:, 0] > TOUCH
        stick = world_down(pool.qpos[:, STICK_Q + 3:STICK_Q + 7])
        change = np.square(action - self.before).sum(1)
        limit, target = pool.limits, pool.home + action
        beyond = np.clip(limit[:, 0] - target, 0, 6).sum(1) + np.clip(target - limit[:, 1], 0, 6).sum(1)
        calm = bell(np.sqrt(np.square(pool.qvel[:, 6:20]).sum(1)), 1.5)
        return dict(
            alive=np.ones(self.count),
            planted=1. * planted - 1. * settled * ~planted,
            upright=bell(np.hypot(down[:, 0], down[:, 1]), .15) + bell(np.hypot(stick[:, 0], stick[:, 1]), .08),
            # On the rim of its foot the duck stays up for a few seconds and then tips over.
            flat=1.5 * planted * bell(np.hypot(stick[:, 0], stick[:, 1]), .015),
            still=planted * (calm + bell(np.linalg.norm(pool.qvel[:, :3], axis=1), .08)),
            wobble=-.03 * np.square(pool.qvel[:, 3:6]).sum(1).clip(0, 60),
            posture=-.3 * np.square(joints).sum(1),
            smooth=-.1 * k * np.minimum(change, 40),
            limits=-.1 * k * beyond,
            power=-.04 * k * pool.extra[:, 7],
            end_stop=-150. * np.clip(pool.qpos[:, SPRING_Q] - STROKE + .006, 0, .02),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=Path, help="checkpoint of an earlier run")
    parser.add_argument("--bounce", type=Path, default=POLICY, help="the policy that bounces first")
    parser.add_argument("--robots", type=int, default=1024)
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--push", type=float, default=.12, help="largest shove, m/s")
    parser.add_argument("--tidiness", type=float, default=.5, help="weight of the smooth-motion costs")
    parser.add_argument("--std", type=float, help="exploration noise at the start; default: 0.2, or as --start left it")
    parser.add_argument("--entropy", type=float, default=0.)
    parser.add_argument("--rate", type=float, default=3e-4)
    parser.add_argument("--fall-cost", type=float, default=10.)
    parser.add_argument("--stride", type=float, default=1., help="below 1 for smaller steps, to finish a policy")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    task = StillTask(args.robots, bounce=args.bounce, seed=args.seed, tidiness=args.tidiness, push=args.push)
    task.fall_cost = args.fall_cost
    actor, critic = fresh_actor(), Critic(task.observe()[1].shape[1])
    if args.start:
        saved = torch.load(args.start, map_location="cpu", weights_only=True)
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
    if args.std or not args.start:
        actor.log_std.data.fill_(float(np.log(args.std or .2)))
    learn(task, actor, critic, args, warmup=0 if args.start else 12, average=.98, stride=args.stride,
          save=partial(export, task="pogo_stick_still"))


if __name__ == "__main__":
    main()
