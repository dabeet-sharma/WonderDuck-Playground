"""The breakdance task: drop onto the head and shoulders and go round in windmills.

Built on the cartwheel task: Hiwonder's standing policy holds the duck, and the
breakdance policy is in charge for ``SKILL`` steps. Getting up afterwards is not
part of the training, because the standing policy already gets up from any side.
"""

import json
from pathlib import Path

import numpy as np
import torch

from ..cartwheel.task import AVERAGE, CartwheelTask
from ..flip.task import TOUCH
from ..running.fastsim import CONTROL_DT
from ..running.task import world_down
from .measure import TURN, turns_since

SKILL = round(3. / CONTROL_DT)  # How long the breakdance policy is in charge.
DROP = round(.5 / CONTROL_DT)  # After this the feet should stay off the floor.
GRIP = .15, 1.2  # Of the plastic shell on the floor.
MOTION = Path(__file__).with_name("motion.json")


def load_motion(limits):
    """Joint targets of the windmill that ``search.py`` found, one row per policy step."""
    found = json.loads(MOTION.read_text())
    times, knots = np.array(found["times"]), np.array(found["targets"])
    steps = np.arange(SKILL) * CONTROL_DT
    return np.clip(np.stack([np.interp(steps, times, column) for column in knots.T], 1), *limits.T)


class BreakdanceTask(CartwheelTask):
    """``midair`` is the share of attempts that start part-way through the found motion."""

    skill = SKILL

    def __init__(self, count, **settings):
        self.spun, self.rolled, self.grip = np.zeros(count), np.zeros(count), np.ones(count)
        super().__init__(count, **settings)

    def load_example(self):
        """Also play the motion once, to have poses to start from."""
        pool, targets = self.pool, load_motion(self.pool.limits)
        everyone = np.arange(self.count)
        pool.reset(everyone, np.tile(pool.home_qpos, (self.count, 1)), np.zeros((self.count, 20)),
                   np.tile(AVERAGE, (self.count, 1)))
        pool.set_body_friction(everyone, np.full(self.count, .6))
        frames = []
        for target in targets:
            frames.append((pool.qpos[0].copy(), pool.qvel[0].copy(), 0.))
            pool.step(np.tile(target, (self.count, 1)))
        self.frames = [np.array(item) for item in zip(*frames)]
        return targets - pool.home

    def restart(self, ids):
        super().restart(ids)
        if len(ids):
            self.spun[ids] = self.rolled[ids] = self.furthest[ids] = 0
            self.grip[ids] = self.rng.uniform(*GRIP, len(ids))
            self.pool.set_body_friction(ids, self.grip[ids])

    def observe(self):
        actor, critic = super().observe()
        more = np.stack([(self.age - self.begin) / SKILL, self.spun - self.rolled, self.grip], 1)
        return actor, np.concatenate([critic, more], 1).astype(np.float32)

    def step(self, action):
        pool = self.pool
        with torch.no_grad():
            holding = self.standing(torch.from_numpy(self.seen)).numpy()
        action = np.where(self.in_charge()[:, None], action, holding)
        wanted, applies = self.example()
        copying = applies * (self.age >= self.begin) * np.exp(-np.square(action - wanted).sum(1) / 2.)
        before = pool.qpos[:, 3:7].copy()
        pool.step(np.clip(pool.home + action, *pool.limits.T))
        self.age += 1
        broken = ~np.isfinite(pool.qpos).all(1) | ~np.isfinite(pool.qvel).all(1)
        down = np.nan_to_num(world_down(pool.qpos[:, 3:7]))
        started = self.age > self.begin
        on_feet = pool.extra[:, :2].max(1) > TOUCH
        spin, roll = (value * started for value in turns_since(before, pool.qpos[:, 3:7]))
        spin *= ~on_feet
        self.spun += spin
        self.rolled += roll
        self.turned = np.minimum(self.spun, self.rolled)
        gain = np.clip(self.turned - self.furthest, 0, 1)
        self.furthest += gain
        failed = broken | (~started & (down[:, 2] > -.6))
        rewards = self._rewards(action, spin, roll, gain, on_feet, started)
        rewards["follow"] = self.follow * copying
        reward = np.nan_to_num(sum(rewards.values())) * CONTROL_DT - 3. * failed
        self.before, self.action = self.action, action.copy()
        over = failed | (self.age >= self.end)
        self._remember(over)
        # The end of the skill is a real end: nothing after it is worth anything.
        return reward, over, np.zeros(self.count, bool), dict(rewards=rewards, tracked=self.recent)

    def _remember(self, over):
        """Keep running averages over the attempts that began from standing."""
        over = over & ~self.from_air
        if not over.any():
            return
        for name, value in dict(turns=self.furthest / TURN, once=self.furthest > .95 * TURN,
                                twice=self.furthest > 1.95 * TURN).items():
            now, part = float(np.mean(value[over])), min(1., over.sum() / 300)
            self.recent[name] = (1 - part) * self.recent.get(name, now) + part * now

    def _rewards(self, action, spin, roll, gain, on_feet, started):
        pool, extra, k = self.pool, self.pool.extra, self.tidiness
        change = np.square(action - self.before).sum(1)
        limit, target = pool.limits, pool.home + action
        beyond = np.clip(limit[:, 0] - target, 0, 6).sum(1) + np.clip(target - limit[:, 1], 0, 6).sum(1)
        dropped = self.age > self.begin + DROP
        return dict(
            turn=2. * gain / CONTROL_DT,
            going=.3 * np.clip(spin + roll, -.6, .6) / CONTROL_DT,
            feet=-3. * on_feet * dropped,
            legs_up=1.5 * np.clip(extra[:, 2:4].mean(1), 0, .15) / .15 * dropped,
            floor=-self.floor_cost * .06 * np.clip(extra[:, 8] - 15, 0, 100),
            tangled=-.2 * np.minimum(extra[:, 6], 4),
            smooth=-.05 * k * np.minimum(change, 40),
            limits=-.1 * k * beyond,
            power=-.02 * k * extra[:, 7] * started,
        )
