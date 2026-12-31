"""The running task: what the policy sees, what it is paid for, and how robots vary."""

import numpy as np

from .fastsim import CONTROL_DT, RobotPool

COMMAND_FILTER = 0.2  # The robot smooths its speed command the same way.
NUM_OBSERVATIONS, NUM_PRIVILEGED = 61, 20
EPISODE = round(12 / CONTROL_DT)
HEAD = slice(5, 9)
HIPS = np.array([0, 1, 9, 10])
FEET_APART = 0.05


def yaw_of(quaternion):
    w, x, y, z = quaternion.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def world_down(quaternion):
    """Gravity's direction in the trunk frame."""
    w, x, y, z = quaternion.T
    return np.stack([-2 * (x * z - w * y), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y))], 1)


def small_rotation(rng, count, degrees):
    """Rotation matrices of a sensor that is mounted slightly crooked."""
    axis = rng.normal(size=(count, 3))
    axis *= np.radians(degrees) * rng.uniform(0, 1, (count, 1)) / np.linalg.norm(axis, axis=1, keepdims=True)
    x, y, z = axis.T
    one = np.ones(count)
    return np.stack([one, -z, y, z, one, -x, -y, x, one], 1).reshape(-1, 3, 3)


class RunningTask:
    profile = "walk"  # Which parts of the robot can touch things, see ``RobotPool``.
    lowest = .06  # A trunk below this has fallen, metres.

    def __init__(self, count, *, top_speed=1.6, seed=0, push=0.15, tidiness=1.):
        self.rng = np.random.default_rng(seed)
        self.pool = self.make_pool(count)
        self.count, self.top_speed, self.push = count, top_speed, push
        self.tidiness = tidiness  # How much a calm, economical gait counts.
        n = count
        self.request, self.command = np.zeros((n, 3)), np.zeros((n, 3))
        self.action, self.before = np.zeros((n, 14)), np.zeros((n, 14))
        self.joint_velocity = np.zeros((n, 14))
        self.gyro, self.down = np.zeros((n, 3)), np.zeros((n, 3))
        self.parameters = np.zeros((n, 11))
        self.encoder_offset, self.crooked = np.zeros((n, 14)), np.zeros((n, 3, 3))
        self.late = np.zeros(n, bool)
        self.age, self.next_command, self.next_push = (np.zeros(n, int) for _ in range(3))
        self.turning, self.forward = np.zeros(n), np.zeros(n)
        self.air = np.zeros((n, 2))
        self.restart(np.arange(n))
        # Spread the episodes out, so that robots do not all restart together.
        self.age[:] = self.rng.integers(0, EPISODE, n)

    def make_pool(self, count):
        """The robots and their scene. Another task can put more in it."""
        return RobotPool(count, self.profile)

    def restart(self, ids):
        rng, n = self.rng, len(ids)
        if not n:
            return
        u = rng.uniform
        self.parameters[ids] = np.column_stack([
            rng.integers(3, 7, n), u(6.8, 8.2, n), u(.9, 1.1, n), u(.5, 1.4, n), u(.95, 1.05, n),
            u(-.006, .006, (n, 3)), u(-.005, .005, (n, 3))])
        qpos = np.tile(self.pool.home_qpos, (n, 1))
        qpos[:, 2] += u(0, .004, n)
        roll, pitch, yaw = u(-.04, .04, n), u(-.04, .04, n), u(-np.pi, np.pi, n)
        c, s = np.cos(yaw / 2), np.sin(yaw / 2)
        qpos[:, 3:7] = np.stack([c, c * roll / 2 - s * pitch / 2, s * roll / 2 + c * pitch / 2, s], 1)
        qpos[:, 3:7] /= np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
        qpos[:, 7:] += u(-.05, .05, (n, 14))
        qvel = np.zeros((n, 20))
        self.pool.reset(ids, qpos, qvel, self.parameters[ids])
        for value in (self.request, self.command, self.action, self.before, self.joint_velocity,
                      self.turning, self.forward, self.age, self.air):
            value[ids] = 0
        self.encoder_offset[ids] = u(-.015, .015, (n, 14))
        self.crooked[ids] = small_rotation(rng, n, 4)
        self.late[ids] = u(size=n) < .5
        self.gyro[ids], self.down[ids] = 0, world_down(qpos[:, 3:7])
        self.next_command[ids] = rng.integers(0, 40, n)
        self.next_push[ids] = rng.integers(100, 300, n)

    def _new_commands(self, ids):
        rng, n = self.rng, len(ids)
        speed = rng.uniform(.3, self.top_speed, n)
        speed = np.where(rng.uniform(size=n) < .3, self.top_speed, speed)
        turn = np.where(rng.uniform(size=n) < .5, 0, rng.uniform(-1, 1, n))
        stop = rng.uniform(size=n) < .12
        self.request[ids] = np.column_stack([speed, np.zeros(n), turn]) * ~stop[:, None]
        self.next_command[ids] = self.age[ids] + np.where(stop, 75, rng.integers(120, 300, n))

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
        commands = np.concatenate([self.command, np.zeros((n, 10))], 1)
        turn = lambda v: np.einsum("nij,nj->ni", self.crooked, v)
        actor = np.concatenate([
            turn(seen_gyro) + noise(.06, 3), turn(seen_down) + noise(.03, 3),
            joints + self.encoder_offset + noise(.01, 14), self.joint_velocity + noise(.25, 14),
            self.action, commands], 1)
        self.joint_velocity = velocity.copy()  # The servos report speed one step late.
        extra, p = pool.extra, self.parameters
        critic = np.concatenate([
            gyro, down, joints, velocity * .1, self.action, self.command, self.request,
            self._body_velocity(), pool.qpos[:, 2:3] * 10, extra[:, :2] * .1, extra[:, 2:4] * 20,
            self.air * 5, self.turning[:, None], (p[:, :1] - 4.5), p[:, 1:2] - 7.5, p[:, 3:4],
            p[:, 5:6] * 100], 1)
        return actor.astype(np.float32), critic.astype(np.float32)

    def _body_velocity(self):
        yaw = yaw_of(self.pool.qpos[:, 3:7])
        vx, vy, vz = self.pool.qvel[:, :3].T
        c, s = np.cos(yaw), np.sin(yaw)
        return np.stack([c * vx + s * vy, c * vy - s * vx, vz], 1)

    def step(self, action):
        pool = self.pool
        self.age += 1
        push = np.flatnonzero(self.age >= self.next_push)
        if len(push) and self.push:
            pool.qvel[push, :2] += self.rng.uniform(-self.push, self.push, (len(push), 2))
            self.next_push[push] = self.age[push] + self.rng.integers(100, 300, len(push))
        # The robot's software holds every target inside the joint's travel.
        pool.step(np.clip(pool.home + action, *pool.limits.T))
        velocity = self._body_velocity()
        broken = ~np.isfinite(pool.qpos).all(1) | ~np.isfinite(pool.qvel).all(1)
        down = world_down(pool.qpos[:, 3:7])
        fell = broken | (down[:, 2] > -.45) | (pool.qpos[:, 2] < self.lowest)
        rewards = self._rewards(action, velocity, down)
        reward = np.nan_to_num(sum(rewards.values())) * CONTROL_DT - 6. * fell
        self.before, self.action = self.action, action.copy()
        ended = self.age >= EPISODE
        due = np.flatnonzero(self.age >= self.next_command)
        if len(due):
            self._new_commands(due)
        self.command += COMMAND_FILTER * (self.request - self.command)
        sprinting = (self.request[:, 0] > 1.4) & (self.age > 100)
        tracked = dict(sprint=velocity[sprinting, 0].mean() if sprinting.any() else 0.)
        info = dict(rewards=rewards, velocity=velocity, fell=fell, tracked=tracked)
        return reward, fell, ended & ~fell, info

    def _rewards(self, action, velocity, down):
        pool, extra = self.pool, self.pool.extra
        want, turn = self.command[:, 0], self.command[:, 2]
        moving = self.request[:, 0] > 0
        smooth = CONTROL_DT / .3
        self.turning += smooth * (pool.qvel[:, 5] - self.turning)
        self.forward += smooth * (velocity[:, 0] - self.forward)
        touching = extra[:, :2] > .5
        landed = touching & (self.air > 0)
        flight = np.where(landed, np.clip(self.air, 0, .25) - .08, 0).sum(1)
        self.air = np.where(touching, 0, self.air + CONTROL_DT)
        joints = pool.qpos[:, 7:] - pool.home
        bell = lambda x, width: np.exp(-np.square(x / width))
        change = np.square(action - self.before).sum(1)
        limit, k = pool.limits, self.tidiness
        target = pool.home + action
        beyond = np.clip(limit[:, 0] - target, 0, 6).sum(1) + np.clip(target - limit[:, 1], 0, 6).sum(1)
        return dict(
            alive=np.full(self.count, 1.),
            speed=2. * bell(self.forward - want, .15 + .2 * want),
            progress=3. * np.clip(self.forward / np.maximum(want, .3), -1, 1) * moving,
            off_speed=-1.5 * np.minimum(np.abs(self.forward - want), 1.5),
            off_course=-1.5 * np.minimum(np.abs(self.turning - turn), 1.5),
            sideways=.5 * bell(velocity[:, 1], .2),
            turning=1.5 * bell(self.turning - turn, .35),
            upright=.75 * bell(np.hypot(down[:, 0], down[:, 1]), .35),
            steps=3. * flight / CONTROL_DT * .1 * moving,
            smooth=-.03 * k * np.minimum(change, 30),
            limits=-.1 * k * beyond,
            wobble=-.02 * np.square(pool.qvel[:, 3:5]).sum(1).clip(0, 60),
            head=-.3 * k * np.square(joints[:, HEAD]).sum(1),
            hips=-1. * np.square(joints[:, HIPS]).sum(1),
            slip=-.3 * (np.square(extra[:, 4:6]) * touching).sum(1).clip(0, 4),
            landing=-.01 * np.clip(extra[:, :2] - 25, 0, 100).sum(1),
            power=-.02 * k * extra[:, 7],
            touching=-.5 * np.minimum(extra[:, 6], 2),
            still=~moving * (-1. * np.square(joints).sum(1).clip(0, 1.5) - .5 * (~touching).sum(1)
                             - .003 * np.square(pool.qvel[:, 6:]).sum(1).clip(0, 300)),
        )
