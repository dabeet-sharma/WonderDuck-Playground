"""The cartwheel task: once round sideways, over the head, and back onto the feet.

Built on the front flip task: Hiwonder's standing policy holds the duck, the
cartwheel policy is in charge for one second, and the standing policy takes it back.
Only turning side over side counts. A forward roll with a twist earns nothing.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch

from ..flip.task import NEARLY, TOUCH, TURN, FlipTask
from ..running.fastsim import CONTROL_DT
from ..running.task import small_rotation, world_down

SKILL = round(1. / CONTROL_DT)  # How long the cartwheel policy is in charge.
EPISODE = round(3. / CONTROL_DT)
MOTION = Path(__file__).with_name("motion.json")
AVERAGE = [4., 7.7, 1., 1., 1.] + [0.] * 6  # The average robot, see PARAMETERS in fastsim.py.


def lean_of(down):
    """How far the trunk has tipped to its right, -pi to pi."""
    return np.arctan2(-down[:, 1], -down[:, 2])


def sideways_turn(down, before):
    """The turn since the last step. Counts less when the chest or back faces the floor, down to nothing."""
    turn = (lean_of(down) - before + math.pi) % TURN - math.pi
    return turn * np.clip((.6 - down[:, 0] ** 2) / .35, 0, 1)


def load_motion(limits):
    """Joint targets of the cartwheel that ``search.py`` found, one row per policy step."""
    found = json.loads(MOTION.read_text())
    times, knots = np.array(found["times"]), np.array(found["targets"])
    steps = np.arange(round(times[-1] / CONTROL_DT)) * CONTROL_DT
    return np.clip(np.stack([np.interp(steps, times, column) for column in knots.T], 1), *limits.T)


class CartwheelTask(FlipTask):
    """``midair`` is the share of attempts that start part-way through the found motion."""

    skill = SKILL
    floor_grip, volts = (.5, 1.4), (6.8, 8.2)  # The floor grips and battery voltages to practise on.
    timing = 0  # The robot may end the skill this many steps early or late.

    def load_example(self):
        """Also play the motion once, to have poses to start from."""
        pool, targets = self.pool, load_motion(self.pool.limits)
        everyone = np.arange(self.count)
        pool.reset(everyone, np.tile(pool.home_qpos, (self.count, 1)), np.zeros((self.count, 20)),
                   np.tile(AVERAGE, (self.count, 1)))
        turned, before, frames = np.zeros(1), np.zeros(1), []
        for target in targets:
            frames.append((pool.qpos[0].copy(), pool.qvel[0].copy(), turned[0]))
            pool.step(np.tile(target, (self.count, 1)))
            down = world_down(pool.qpos[:1, 3:7])
            turned, before = turned + sideways_turn(down, before), lean_of(down)
        self.frames = [np.array(item) for item in zip(*frames)]
        return targets - pool.home

    def random_robots(self, n):
        """One row per robot, see PARAMETERS in fastsim.py."""
        rng, u = self.rng, self.rng.uniform
        return np.column_stack([
            rng.integers(3, 7, n), u(*self.volts, n), u(.9, 1.1, n), u(*self.floor_grip, n), u(.95, 1.05, n),
            u(-.006, .006, (n, 3)), u(-.005, .005, (n, 3))])

    def restart(self, ids):
        rng, n = self.rng, len(ids)
        if not n:
            return
        u = rng.uniform
        self.parameters[ids] = self.random_robots(n)
        later = u(size=n) < self.midair
        frame = np.where(later, rng.integers(5, self.skill, n), 0)
        qpos, qvel, turned = (values[frame].copy() for values in self.frames)
        qpos[:, 2] += u(0, .004, n)
        qpos[:, 7:] += u(-.05, .05, (n, 14))
        qvel *= np.where(later, u(.8, 1.2, n), 0)[:, None]
        # Turn everything to a random heading and tilt it a little.
        roll, pitch, yaw = u(-.04, .04, n), u(-.04, .04, n), u(-math.pi, math.pi, n)
        w, x, y, z = qpos[:, 3:7].T
        w, x, y, z = (w - roll / 2 * x - pitch / 2 * y, x + roll / 2 * w + pitch / 2 * z,
                      y + pitch / 2 * w - roll / 2 * z, z + roll / 2 * y - pitch / 2 * x)
        c, s = np.cos(yaw / 2), np.sin(yaw / 2)
        qpos[:, 3:7] = np.stack([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w], 1)
        qpos[:, 3:7] /= np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
        c, s = np.cos(yaw), np.sin(yaw)
        for values in (qpos, qvel):
            values[:, 0], values[:, 1] = c * values[:, 0] - s * values[:, 1], s * values[:, 0] + c * values[:, 1]
        self.pool.reset(ids, qpos, qvel, self.parameters[ids])
        for value in (self.action, self.before, self.joint_velocity, self.age, self.flown, self.airtime):
            value[ids] = 0
        self.action[ids] = self.before[ids] = np.where(later[:, None], self.takeoff[frame], 0)
        self.from_air[ids] = later
        self.turned[ids], self.furthest[ids] = turned, np.maximum(turned, 0)
        self.encoder_offset[ids] = u(-.015, .015, (n, 14))
        self.crooked[ids] = small_rotation(rng, n, 4)
        self.late[ids] = u(size=n) < .5
        down = world_down(qpos[:, 3:7])
        self.gyro[ids], self.down[ids], self.tilt[ids] = qvel[:, 3:6], down, lean_of(down)
        # Those that start part-way are treated as having begun ``frame`` steps ago.
        self.begin[ids] = np.where(later, -frame, rng.integers(10, 50, n))
        self.end[ids] = self.begin[ids] + self.skill + rng.integers(-self.timing, self.timing + 1, n)

    def example(self):
        since = self.age - self.begin
        wanted = self.takeoff[np.clip(since, 0, len(self.takeoff) - 1)] * (since >= 0)[:, None]
        return wanted, since < len(self.takeoff)

    def step(self, action):
        pool = self.pool
        with torch.no_grad():
            holding = self.standing(torch.from_numpy(self.seen)).numpy()
        action = np.where(self.in_charge()[:, None], action, holding)
        wanted, applies = self.example()
        copying = applies * (self.age >= self.begin) * np.exp(-np.square(action - wanted).sum(1) / 2.)
        pool.step(np.clip(pool.home + action, *pool.limits.T))
        self.age += 1
        broken = ~np.isfinite(pool.qpos).all(1) | ~np.isfinite(pool.qvel).all(1)
        down = np.nan_to_num(world_down(pool.qpos[:, 3:7]))
        self.turned += sideways_turn(down, self.tilt)
        self.tilt = lean_of(down)
        started = self.age > self.begin
        flying = (pool.extra[:, :2].max(1) < TOUCH) & (pool.extra[:, 8] < TOUCH)
        gain = np.clip(np.minimum(self.turned, TURN) - self.furthest, 0, 1) * started
        self.furthest += gain
        self.flown += gain * flying
        self.airtime += CONTROL_DT * (flying & started & (self.furthest < TURN - .1))
        done = self.furthest > NEARLY
        late = ~done & (self.age >= self.end)
        toppled = done & ((down[:, 2] > -.1) & (self.furthest > TURN - .3) | (self.turned > TURN + 1.3))
        early = ~started & (down[:, 2] > -.6)
        failed = broken | late | (np.abs(down[:, 0]) > .85) | toppled | early | (self.turned < -1.)
        rewards = self._rewards(action, down, gain, flying, done, started)
        rewards["follow"] = self.follow * copying
        reward = np.nan_to_num(sum(rewards.values())) * CONTROL_DT - 3. * failed
        self.before, self.action = self.action, action.copy()
        ended = (self.age >= EPISODE) & ~failed
        self._remember(failed, ended, down)
        return reward, failed, ended, dict(rewards=rewards, tracked=self.recent)

    def _rewards(self, action, down, gain, flying, done, started):
        pool, extra, k = self.pool, self.pool.extra, self.tidiness
        joints = pool.qpos[:, 7:] - pool.home
        bell = lambda x, width: np.exp(-np.square(x / width))
        change = np.square(action - self.before).sum(1)
        limit, target = pool.limits, pool.home + action
        beyond = np.clip(limit[:, 0] - target, 0, 6).sum(1) + np.clip(target - limit[:, 1], 0, 6).sum(1)
        standing = ~started | done
        off = np.arccos(np.clip(-down[:, 2], -1, 1))
        upright = .7 * bell(off, .4) + .3 * bell(off, .9)
        planted = (extra[:, :2] > TOUCH).mean(1)
        still = bell(np.linalg.norm(pool.qvel[:, 3:6], axis=1), 3.)
        posture = bell(np.sqrt(np.square(joints).sum(1)), 1.)
        body = extra[:, 8]
        return dict(
            turn=(1.5 + self.airborne_bonus * flying) * (1 + self.furthest / 3) * gain / CONTROL_DT,
            upright=2. * upright * standing,
            planted=2. * upright * planted * standing,
            height=2. * upright * bell(pool.qpos[:, 2] - pool.home_qpos[2], .025) * standing,
            still=2. * upright * planted * still * standing,
            posture=4. * upright * planted * posture * standing,
            facedown=-4. * np.square(down[:, 0]),
            # The head has to touch the floor on the way over, but gently, and not after landing.
            floor=-self.floor_cost * (.08 * np.clip(body - 15, 0, 100) + 2. * (body > TOUCH) * (self.furthest > 5.2)),
            landing=-.01 * np.clip(extra[:, :2] - 30, 0, 150).sum(1),
            smooth=-.05 * k * np.minimum(change, 40),
            limits=-.1 * k * beyond,
            power=-.02 * k * extra[:, 7],
            calm=-.004 * np.square(pool.qvel[:, 6:]).sum(1).clip(0, 300) * standing,
        )
