"""The limbo task: walk, stand and turn while staying lower than asked.

Built on the running task: same senses, same motors, same differences between robots.
There is no bar in training. The policy is told how high its highest point may be, and
pays for every millimetre above that. A small program (``allowed_height``) lowers and
raises that height around a real bar, so the policy never has to see one.
"""

import json
from pathlib import Path

import numpy as np

from ..running.fastsim import CONTROL_DT
from ..running.task import HEAD, HIPS, RunningTask

TALL = .295  # Highest point of the duck when it just stands, metres.
LOW = 55  # Input of the policy (forward body command) for how far below TALL it has to stay,
LOW_SCALE = 5.  # times this.
TOP_SPEED = .25
RATE = .25  # How fast the allowed height goes down and up, m/s.
LEGS = np.array([2, 3, 4, 11, 12, 13])
CROUCHES = json.loads(Path(__file__).with_name("crouches.json").read_text())  # Made by ``crouch.py``.


def low_input(height):
    """What the policy is told when its highest point may be ``height`` metres up."""
    return (TALL - np.asarray(height)) * LOW_SCALE


def folded(height):
    """Joint angles of the balanced crouch that is ``height`` metres high, one row for each height."""
    tops, joints = np.array(CROUCHES["top"])[::-1], np.array(CROUCHES["joints"])[::-1]
    return np.stack([np.interp(height, tops, joint) for joint in joints.T], -1)


class LimboTask(RunningTask):
    profile = "full"  # The folded head can touch the hips and the trunk.
    lowest = .045

    def __init__(self, count, *, lowest_bar=.20, deepest=.128, height_pay=1., slippery=0., **settings):
        self.lowest_bar, self.deepest = lowest_bar, deepest  # The lowest height asked for now, and ever.
        self.height_pay, self.slippery = height_pay, slippery
        n = count
        self.wanted, self.allowed, self.top = np.full(n, TALL), np.full(n, TALL), np.full(n, TALL)
        self.recent = {}
        super().__init__(count, top_speed=TOP_SPEED, **settings)

    def restart(self, ids):
        super().restart(ids)
        if not len(ids):
            return
        self.wanted[ids] = self.allowed[ids] = self.top[ids] = TALL
        slick = ids[self.rng.uniform(size=len(ids)) < self.slippery]
        if len(slick):
            self.parameters[slick, 3] = self.rng.uniform(.3, .5, len(slick))
            self.parameters[slick, 1] = self.rng.uniform(6.4, 8.2, len(slick))  # Some with a weak battery too.
            self.pool.reset(slick, self.pool.qpos[slick], self.pool.qvel[slick], self.parameters[slick])

    def _new_commands(self, ids):
        rng, n = self.rng, len(ids)
        u = rng.uniform
        stop, hard = u(size=n) < .35, u(size=n) < .5
        tall = u(size=n) < np.where(stop, .6, .25)  # Every routine ends with a stop while it stands up.
        turn = np.where(u(size=n) < .5, 0, u(-.6, .6, n))
        self.request[ids] = np.column_stack([u(.1, self.top_speed, n), np.zeros(n), turn]) * ~stop[:, None]
        height = np.where(hard, self.lowest_bar + u(0, .01, n), u(self.lowest_bar, .27, n))
        self.wanted[ids] = np.where(tall, TALL, height)
        self.next_command[ids] = self.age[ids] + rng.integers(75, 250, n)

    def observe(self):
        actor, critic = super().observe()
        actor[:, LOW] = low_input(self.allowed)
        critic = np.column_stack([critic, low_input(self.allowed), low_input(self.wanted), low_input(self.top),
                                  self.pool.extra[:, 8] * .1])
        return actor, critic.astype(np.float32)

    def step(self, action):
        self.allowed += np.clip(self.wanted - self.allowed, -RATE * CONTROL_DT, RATE * CONTROL_DT)
        reward, fell, ended, info = super().step(action)
        info["tracked"] = self.recent | dict(lowest_bar=self.lowest_bar)
        return reward, fell, ended, info

    def _rewards(self, action, velocity, down):
        pool, extra, k = self.pool, self.pool.extra, self.tidiness
        self.top = np.nan_to_num(pool.tops(), nan=1., posinf=1., neginf=1.)
        want, turn = self.command[:, 0], self.command[:, 2]
        moving, tall = self.request[:, 0] > 0, self.allowed > TALL - .002
        smooth = CONTROL_DT / .3
        self.turning += smooth * (pool.qvel[:, 5] - self.turning)
        self.forward += smooth * (velocity[:, 0] - self.forward)
        touching = extra[:, :2] > .5
        landed = touching & (self.air > 0)
        lifted = np.where(landed, np.clip(self.air, 0, .2) - .04, 0).sum(1)
        self.air = np.where(touching, 0, self.air + CONTROL_DT)
        joints = pool.qpos[:, 7:] - folded(self.allowed)
        over = np.clip(self.top - self.allowed, 0, .1)
        bell = lambda x, width: np.exp(-np.square(x / width))
        change = np.square(action - self.before).sum(1)
        limit, target = pool.limits, pool.home + action
        beyond = np.clip(limit[:, 0] - target, 0, 6).sum(1) + np.clip(target - limit[:, 1], 0, 6).sum(1)
        self._learned(over, velocity, moving, tall)
        return dict(
            alive=np.full(self.count, 1.),
            height=self.height_pay * ~tall * (2. * bell(over, .006) - 40. * over),
            speed=2. * bell(self.forward - want, .06),
            progress=3. * np.clip(self.forward / np.maximum(want, .1), -1, 1) * moving,
            off_speed=-6. * np.minimum(np.abs(self.forward - want), .3),
            off_course=-1.5 * np.minimum(np.abs(self.turning - turn), 1.5),
            turning=1.5 * bell(self.turning - turn, .25),
            sideways=.5 * bell(velocity[:, 1], .1),
            level=.5 * bell(down[:, 1], .2),
            steps=6. * lifted / CONTROL_DT * .1 * moving,
            smooth=-.03 * k * np.minimum(change, 30),
            limits=-.1 * k * beyond,
            wobble=-.03 * np.square(pool.qvel[:, 3:5]).sum(1).clip(0, 60),
            head=-.4 * np.square(joints[:, HEAD]).sum(1),
            legs=-.15 * np.square(joints[:, LEGS]).sum(1),
            hips=-1. * np.square(joints[:, HIPS]).sum(1),
            slip=-3. * (np.square(extra[:, 4:6]) * touching).sum(1).clip(0, 1),
            landing=-.02 * np.clip(extra[:, :2] - 12, 0, 100).sum(1),
            body=-2. * (extra[:, 8] > .1),
            power=-.02 * k * extra[:, 7],
            touching=-.1 * np.minimum(extra[:, 6], 4),
            still=~moving * (-.5 * (~touching).sum(1) - .5 * np.square(joints).sum(1).clip(0, 1.5)
                             - .003 * np.square(pool.qvel[:, 6:]).sum(1).clip(0, 300)),
        )

    def _learned(self, over, velocity, moving, tall):
        """Keep the score, and ask for less height while the duck stays under what it is asked for."""
        hard = (self.allowed == self.wanted) & (self.wanted < self.lowest_bar + .0101) & ~tall
        now = {}
        if hard.any():
            now = dict(under=(over[hard] < .002).mean(), over_mm=1000 * over[hard].mean())
        if (hard & moving).any():
            now["low_speed"] = (velocity[hard & moving, 0] / self.command[hard & moving, 0].clip(.05)).mean()
        if (tall & moving).any():
            now["tall_speed"] = (velocity[tall & moving, 0] / self.command[tall & moving, 0].clip(.05)).mean()
        for name, value in now.items():
            self.recent[name] = .99 * self.recent.get(name, value) + .01 * value
        if self.recent.get("under", 0) > .75 and self.recent.get("low_speed", 0) > .6 and self.rng.uniform() < .5:
            self.lowest_bar = max(self.lowest_bar - .0002, self.deepest)
