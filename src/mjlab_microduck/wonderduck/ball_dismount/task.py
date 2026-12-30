"""Stepping down from the basketball: what the policy sees, what it is paid for, how robots vary.

Every attempt starts at a moment recorded from one of the trained ball policies.
The step-down policy is in charge for a second and a half, then Hiwonder's
standing policy takes over, as it would on the robot. The step-down is paid for
ending on its feet on the floor, and charged for every knock on the way.
"""

import json
from pathlib import Path

import numpy as np
import torch

from ..flip.task import TOUCH, standing_policy
from ..running.fastsim import CONTROL_DT
from ..running.task import small_rotation, world_down
from .scene import ROBOT_Q, ROBOT_V, ball_pool

STATES = Path(__file__).with_name("ball_states.json")
SKILL = round(1.5 / CONTROL_DT)  # How long the step-down policy is in charge.
AFTER = round(2.5 / CONTROL_DT)  # Time the standing policy gets to settle.


class DismountTask:
    def __init__(self, count, *, seed=0, knock_cost=1., tidiness=.3, skill=SKILL):
        self.rng = np.random.default_rng(seed)
        self.pool = ball_pool(count)
        self.count = n = count
        self.knock_cost, self.tidiness, self.skill = knock_cost, tidiness, skill
        self.states = np.array(json.loads(STATES.read_text())["states"])
        self.standing = standing_policy()
        self.action, self.before, self.joint_velocity = (np.zeros((n, 14)) for _ in range(3))
        self.gyro, self.down = np.zeros((n, 3)), np.zeros((n, 3))
        self.parameters, self.encoder_offset = np.zeros((n, 11)), np.zeros((n, 14))
        self.crooked, self.late = np.zeros((n, 3, 3)), np.zeros(n, bool)
        self.age = np.zeros(n, int)
        self.knock, self.stood, self.landing = (np.zeros(n) for _ in range(3))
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
        nq = ROBOT_Q + 7
        qpos, qvel, targets = state[:, :nq], state[:, nq:nq + ROBOT_V + 6], state[:, nq + ROBOT_V + 6:]
        self.pool.reset(ids, qpos, qvel, self.parameters[ids], targets)
        self.pool.set_body_friction(ids, u(.4, 1.3, n))
        self.pool.set_geom_friction(ids, ("ball_sphere",), u(.6, 1.3, n))
        self.action[ids] = self.before[ids] = targets - self.pool.home
        self.joint_velocity[ids] = qvel[:, 6:ROBOT_V]
        self.age[ids], self.knock[ids], self.stood[ids], self.landing[ids] = 0, 0, 0, 0
        self.encoder_offset[ids] = u(-.015, .015, (n, 14))
        self.crooked[ids] = small_rotation(rng, n, 4)
        self.late[ids] = u(size=n) < .5
        self.gyro[ids], self.down[ids] = qvel[:, 3:6], world_down(qpos[:, 3:7])

    def in_charge(self):
        """Which robots the step-down policy moves now."""
        return self.age < self.skill

    def observe(self):
        """Return the policy's 61 noisy values and the critic's exact ones."""
        pool, rng, n = self.pool, self.rng, self.count
        gyro, down = pool.qvel[:, 3:6], world_down(pool.qpos[:, 3:7])
        seen_gyro = np.where(self.late[:, None], self.gyro, gyro)
        seen_down = np.where(self.late[:, None], self.down, down)
        self.gyro, self.down = gyro.copy(), down
        joints = pool.qpos[:, 7:ROBOT_Q] - pool.home
        velocity = pool.qvel[:, 6:ROBOT_V]
        noise = lambda size, width: rng.uniform(-size, size, (n, width))
        turn = lambda v: np.einsum("nij,nj->ni", self.crooked, v)
        actor = np.concatenate([
            turn(seen_gyro) + noise(.06, 3), turn(seen_down) + noise(.03, 3),
            joints + self.encoder_offset + noise(.01, 14), self.joint_velocity + noise(.25, 14),
            self.action, np.zeros((n, 13))], 1).astype(np.float32)
        # The step-down policy is told how long it has been in charge. The standing policy gets zeros.
        actor[:, 48] = np.where(self.in_charge(), self.age * CONTROL_DT, 0.)
        self.seen = actor
        self.joint_velocity = velocity.copy()  # The servos report speed one step late.
        extra, p = pool.extra, self.parameters
        since = self.age * CONTROL_DT
        ball = pool.qpos[:, ROBOT_Q:ROBOT_Q + 3] - pool.qpos[:, :3]
        critic = np.concatenate([
            gyro * .2, down, joints, velocity * .1, self.action, self.in_charge()[:, None], since[:, None],
            pool.qpos[:, 2:3] * 10, pool.qvel[:, :3], ball * 5, pool.qvel[:, ROBOT_V:ROBOT_V + 3],
            extra[:, :2] * .1, extra[:, 2:4] * 10, extra[:, 8:9] * .1, self.knock[:, None] * .05,
            self.stood[:, None], p[:, :1] - 4.5, p[:, 1:2] - 7.5, p[:, 3:4], p[:, 5:6] * 100], 1)
        return actor, np.nan_to_num(critic).astype(np.float32)

    def step(self, action):
        pool = self.pool
        with torch.no_grad():
            seen = torch.from_numpy(self.seen).clone()
            seen[:, 48] = 0.
            standing = self.standing(seen).numpy()
        mine = self.in_charge()
        action = np.where(mine[:, None], action, standing)
        pool.step(np.clip(pool.home + action, *pool.limits.T))
        self.age += 1
        broken = ~np.isfinite(pool.qpos).all(1) | ~np.isfinite(pool.qvel).all(1)
        down, extra = np.nan_to_num(world_down(pool.qpos[:, 3:7])), pool.extra
        joints = pool.qpos[:, 7:ROBOT_Q] - pool.home
        bell = lambda x, width: np.exp(-np.square(x / width))
        feet = (extra[:, :2] > TOUCH).mean(1)  # Feet on the floor; a foot on the ball does not count.
        upright = bell(np.arccos(np.clip(-down[:, 2], -1, 1)), .5)
        tall = bell(pool.qpos[:, 2] - pool.home_qpos[2], .03)
        still = bell(np.linalg.norm(pool.qvel[:, :6], axis=1), 1.5)
        posture = bell(np.sqrt(np.square(joints).sum(1)), 1.)
        away = np.linalg.norm(pool.qpos[:, :2] - pool.qpos[:, ROBOT_Q:ROBOT_Q + 2], axis=1)
        on_feet = ((down[:, 2] < -.95) & (feet == 1) & (extra[:, 8] < TOUCH) & (extra[:, 6] == 0)
                   & (np.abs(pool.qpos[:, 2] - pool.home_qpos[2]) < .03))
        self.stood = np.where(on_feet, self.stood + CONTROL_DT, 0)
        # The hardest knock of anything but the feet is charged once, as it grows: 0.1 for every newton.
        hardest = np.maximum(self.knock, extra[:, 8])
        worse = (np.clip(hardest, 0, 150) - np.clip(self.knock, 0, 150)) / CONTROL_DT
        self.knock = hardest
        self.landing = np.maximum(self.landing, extra[:, :2].max(1))
        change = np.square(action - self.before).sum(1)
        target = pool.home + action
        beyond = (np.clip(pool.limits[:, 0] - target, 0, 6) + np.clip(target - pool.limits[:, 1], 0, 6)).sum(1)
        k = self.tidiness
        # Legs under the body on the way down, so that the feet meet the floor first.
        legs_under = np.clip((pool.qpos[:, 2] - extra[:, 2:4].max(1)) / .09, 0, 1) * (-down[:, 2] > .8)
        rewards = dict(
            upright=1.5 * upright,
            feet_first=1.5 * legs_under * mine,
            standing=5. * upright * feet * tall * (.5 + .5 * still) * (.5 + .5 * posture),
            clear=1. * np.clip((away - .12) / .15, 0, 1) * (pool.qpos[:, 2] < .16),
            knock=-.1 * self.knock_cost * worse,
            landing=-.01 * np.clip(extra[:, :2] - 30, 0, 150).sum(1),
            smooth=-.05 * k * np.minimum(change, 40) * mine,
            limits=-.1 * k * beyond * mine,
            power=-.02 * k * extra[:, 7] * mine,
        )
        ended = (self.age >= self.skill + AFTER) & ~broken
        failed = broken | (ended & (self.stood < .3))
        reward = np.nan_to_num(sum(rewards.values())) * CONTROL_DT - 3. * failed
        ended &= ~failed
        self.before, self.action = self.action, action.copy()
        over = failed | ended
        if over.any():
            part = min(1., over.sum() / 300)
            for name, value in dict(stood_up=ended, hardest_knock=self.knock, hardest_landing=self.landing,
                                    no_knock=ended & (self.knock < 1.)).items():
                now = float(np.mean(value[over]))
                self.recent[name] = (1 - part) * self.recent.get(name, now) + part * now
        return reward, failed, ended, dict(rewards=rewards, tracked=self.recent, over=over)
