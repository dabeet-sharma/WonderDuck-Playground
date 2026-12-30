"""Coming down from the headstand: what the policy sees, what it is paid for, how robots vary.

As on the robot, three policies take turns. The headstand policy holds the duck
on its head, the come-down policy is in charge for a second and a half, and
Hiwonder's standing policy takes it from there and gets it onto its feet. The
come-down is paid for how soon the duck stands again and charged for every
knock against the floor on the way.
"""

import json
import math
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import torch

from ..flip.task import STANDING, TOUCH
from ..running.fastsim import CONTROL_DT, RobotPool
from ..running.policy import Actor
from ..running.task import small_rotation, world_down

HEADSTAND = Path(__file__).resolve().parents[4] / "policies/headstand/policy.onnx"
STATES = Path(__file__).with_name("hold_states.json")
SKILL = round(1.5 / CONTROL_DT)  # How long the come-down policy is in charge.
AFTER = round(2.5 / CONTROL_DT)  # Time the standing policy gets to finish.
RESTING = 14.0  # Newtons the head carries in a quiet headstand, with some room.


def load_policy(path):
    """A policy exported by the training code, for many robots at once."""
    graph = onnx.load(str(path)).graph
    values = {item.name: torch.from_numpy(numpy_helper.to_array(item).copy()) for item in graph.initializer}
    actor = Actor()
    actor.mean.copy_(values["obs_normalizer._mean"][0])
    actor.std.copy_(values[graph.node[1].input[1]][0])
    actor.mlp.load_state_dict({name[4:]: value for name, value in values.items() if name.startswith("mlp.")})
    return actor


class DownTask:
    def __init__(self, count, *, seed=0, knock_cost=1.0, tidiness=0.3, same_way=True):
        self.rng = np.random.default_rng(seed)
        self.pool = RobotPool(count, "ground")
        self.count = n = count
        self.knock_cost, self.tidiness = knock_cost, tidiness
        # Come back the way it went up, over the front, and not on over onto the back.
        self.same_way = same_way
        self.turned, self.lowest, self.tilt = (np.zeros(n) for _ in range(3))
        self.states = np.array(json.loads(STATES.read_text())["states"])
        self.headstand, self.standing = load_policy(HEADSTAND), load_policy(STANDING)
        self.action, self.before, self.joint_velocity = (np.zeros((n, 14)) for _ in range(3))
        self.gyro, self.down = np.zeros((n, 3)), np.zeros((n, 3))
        self.parameters, self.encoder_offset = np.zeros((n, 11)), np.zeros((n, 14))
        self.crooked, self.late = np.zeros((n, 3, 3)), np.zeros(n, bool)
        self.age, self.begin = np.zeros(n, int), np.zeros(n, int)
        self.phase, self.knock, self.stood = (np.zeros(n) for _ in range(3))
        self.seen, self.recent = None, {}
        self.restart(np.arange(n))

    def restart(self, ids):
        rng, n = self.rng, len(ids)
        if not n:
            return
        u = rng.uniform
        self.parameters[ids] = np.column_stack([
            rng.integers(3, 7, n), u(6.8, 8.2, n), u(.9, 1.1, n), u(.5, 1.4, n), u(.95, 1.05, n),
            u(-.006, .006, (n, 3)), u(-.005, .005, (n, 3))])
        state = self.states[rng.integers(len(self.states), size=n)]
        qpos = np.concatenate([np.zeros((n, 2)), state[:, :19]], 1)
        self.pool.reset(ids, qpos, state[:, 19:39], self.parameters[ids], state[:, 39:53])
        self.pool.set_body_friction(ids, u(.4, 1.3, n))
        self.action[ids] = self.before[ids] = state[:, 39:53] - self.pool.home
        self.joint_velocity[ids] = state[:, 25:39]
        self.phase[ids] = state[:, 53]
        down = world_down(qpos[:, 3:7])
        self.tilt[ids] = np.arctan2(down[:, 0], -down[:, 2])
        self.turned[ids] = self.lowest[ids] = np.where(self.tilt[ids] < 0, self.tilt[ids] + 2 * math.pi, self.tilt[ids])
        self.age[ids], self.knock[ids], self.stood[ids] = 0, 0, 0
        self.begin[ids] = rng.integers(10, 40, n)
        self.encoder_offset[ids] = u(-.015, .015, (n, 14))
        self.crooked[ids] = small_rotation(rng, n, 4)
        self.late[ids] = u(size=n) < .5
        self.gyro[ids], self.down[ids] = state[:, 22:25], world_down(qpos[:, 3:7])

    def in_charge(self):
        """Which robots the come-down policy moves now."""
        return (self.age >= self.begin) & (self.age < self.begin + SKILL)

    def observe(self):
        """Return the policy's 61 noisy values and the critic's exact ones."""
        pool, rng, n = self.pool, self.rng, self.count
        gyro, down = pool.qvel[:, 3:6], world_down(pool.qpos[:, 3:7])
        seen_gyro = np.where(self.late[:, None], self.gyro, gyro)
        seen_down = np.where(self.late[:, None], self.down, down)
        self.gyro, self.down = gyro.copy(), down
        joints = pool.qpos[:, 7:] - pool.home
        velocity = pool.qvel[:, 6:]
        noise = lambda size, width: rng.uniform(-size, size, (n, width))
        turn = lambda v: np.einsum("nij,nj->ni", self.crooked, v)
        actor = np.concatenate([
            turn(seen_gyro) + noise(.06, 3), turn(seen_down) + noise(.03, 3),
            joints + self.encoder_offset + noise(.01, 14), self.joint_velocity + noise(.25, 14),
            self.action, np.zeros((n, 13))], 1).astype(np.float32)
        # Only the headstand policy gets a command: how far round it went, and that it is up.
        holding = self.age < self.begin
        actor[:, 48], actor[:, 49] = np.where(holding, self.phase, 0), holding
        self.seen = actor
        self.joint_velocity = velocity.copy()  # The servos report speed one step late.
        extra, p = pool.extra, self.parameters
        since = np.clip(self.age - self.begin, -40, SKILL + AFTER) * CONTROL_DT
        critic = np.concatenate([
            gyro * .2, down, joints, velocity * .1, self.action, self.in_charge()[:, None], since[:, None],
            (since > SKILL * CONTROL_DT)[:, None], self.turned[:, None] / 3, pool.qpos[:, 2:3] * 10, pool.qvel[:, :3],
            extra[:, :2] * .1, extra[:, 2:4] * 10, extra[:, 8:9] * .1, self.knock[:, None] * .05,
            self.stood[:, None], p[:, :1] - 4.5, p[:, 1:2] - 7.5, p[:, 3:4], p[:, 5:6] * 100], 1)
        return actor, critic.astype(np.float32)

    def step(self, action):
        pool = self.pool
        seen = torch.from_numpy(self.seen)
        with torch.no_grad():
            holding, standing = self.headstand(seen).numpy(), self.standing(seen).numpy()
        mine, started = self.in_charge(), self.age >= self.begin
        action = np.where(mine[:, None], action, np.where(started[:, None], standing, holding))
        pool.step(np.clip(pool.home + action, *pool.limits.T))
        self.age += 1
        broken = ~np.isfinite(pool.qpos).all(1) | ~np.isfinite(pool.qvel).all(1)
        down, extra = np.nan_to_num(world_down(pool.qpos[:, 3:7])), pool.extra
        joints = pool.qpos[:, 7:] - pool.home
        bell = lambda x, width: np.exp(-np.square(x / width))
        # How far the trunk is tipped forward: about 3 on the head, 0 standing, more than 3.6 on the back.
        tilt = np.arctan2(down[:, 0], -down[:, 2])
        self.turned += (tilt - self.tilt + math.pi) % (2 * math.pi) - math.pi
        self.tilt = tilt
        unwound = np.clip(self.lowest - np.maximum(self.turned, 0), 0, 1) * started
        self.lowest = np.where(started, np.minimum(self.lowest, np.maximum(self.turned, 0)), self.lowest)
        over = started & (self.turned > 3.7)
        # A robot that lost its headstand before its turn came is not a come-down.
        lost = ~started & (down[:, 2] < .7)
        feet = (extra[:, :2] > TOUCH).mean(1)
        upright = bell(np.arccos(np.clip(-down[:, 2], -1, 1)), .5)
        tall = bell(pool.qpos[:, 2] - pool.home_qpos[2], .03)
        still = bell(np.linalg.norm(pool.qvel[:, :6], axis=1), 1.5)
        posture = bell(np.sqrt(np.square(joints).sum(1)), 1.)
        on_feet = (down[:, 2] < -.95) & (feet == 1) & (extra[:, 8] < TOUCH) & (pool.qpos[:, 2] > .1)
        self.stood = np.where(on_feet & started, self.stood + CONTROL_DT, 0)
        # The hardest knock so far is charged once, as it grows: 0.1 for every newton.
        hardest = np.maximum(self.knock, extra[:, 8] * started)
        worse = (np.clip(hardest - RESTING, 0, 150) - np.clip(self.knock - RESTING, 0, 150)) / CONTROL_DT
        self.knock = hardest
        change = np.square(action - self.before).sum(1)
        target = pool.home + action
        beyond = (np.clip(pool.limits[:, 0] - target, 0, 6) + np.clip(target - pool.limits[:, 1], 0, 6)).sum(1)
        k = self.tidiness
        way = float(self.same_way)
        rewards = dict(
            unwind=way * 1.5 * unwound / CONTROL_DT,
            upright=1.5 * upright * started,
            standing=5. * upright * feet * tall * (.5 + .5 * still) * (.5 + .5 * posture) * started,
            knock=-.1 * self.knock_cost * worse,
            landing=-.01 * np.clip(extra[:, :2] - 30, 0, 150).sum(1) * started,
            sideways=-.5 * np.square(down[:, 1]) * mine,
            smooth=-.05 * k * np.minimum(change, 40) * mine,
            limits=-.1 * k * beyond * mine,
            power=-.02 * k * extra[:, 7] * mine,
        )
        ended = (self.age >= self.begin + SKILL + AFTER) & ~broken
        failed = broken | (ended & (self.stood < .3)) | (over & self.same_way)
        reward = np.nan_to_num(sum(rewards.values())) * CONTROL_DT - 3. * failed
        ended &= ~failed
        self.before, self.action = self.action, action.copy()
        finished = failed | ended
        if finished.any():
            part = min(1., finished.sum() / 300)
            for name, value in dict(stood_up=ended, hardest_knock=self.knock, went_over=over).items():
                now = float(np.mean(value[finished]))
                self.recent[name] = (1 - part) * self.recent.get(name, now) + part * now
        # Count a lost headstand as an ordinary end, so that nothing is learned from it.
        return reward * ~lost, failed & ~lost, ended | lost, dict(rewards=rewards, tracked=self.recent)
