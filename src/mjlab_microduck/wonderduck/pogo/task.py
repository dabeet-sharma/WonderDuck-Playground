"""The pogo stick task: what the policy sees, what it is paid for, and how robots and sticks vary."""

from functools import partial
import math

import numpy as np

from ..running.fastsim import CONTROL_DT, RobotPool
from ..running.task import small_rotation, world_down
from .pump import Pump
from .stick import AXIS_X, FRAME, HEIGHT, JOINT, STROKE, TIP, Stick, add_pogo_stick

EPISODE = round(30 / CONTROL_DT)  # Long, because a slow drift takes 10 to 20 seconds to tip it.
HOP = .03         # How high the tip should clear the floor, metres.
TOUCH = .1        # Newtons.
STRAY = 1.        # An attempt ends this far from where it started, metres.
IDLE = .6         # Or after this long on the ground, seconds. The first bounce may take twice as long.
STICK_Q, STICK_V = 21, 20  # Where the stick's free joint starts in qpos and qvel.
SPRING_Q, SPRING_V = 28, 26


def pogo_pool(count, stick=Stick(), profile="ground"):
    return RobotPool(count, profile, change=partial(add_pogo_stick, stick=stick), feet=(TIP, TIP), sites=(TIP, TIP))


def rotation(quaternion):
    w, x, y, z = quaternion.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def tilted(home_qpos, roll, pitch, yaw, lift):
    """Start poses with duck and stick turned together about the tip of the stick, then lifted."""
    n = len(roll)
    cy, sy, cp, sp, cr, sr = (f(a / 2) for a in (yaw, pitch, roll) for f in (np.cos, np.sin))
    turn = np.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], 1)
    turned = rotation(turn)
    qpos = np.tile(home_qpos, (n, 1))
    tip = np.array([AXIS_X, 0., 0.])
    for start in (0, STICK_Q):
        qpos[:, start:start + 3] = turned @ (home_qpos[start:start + 3] - tip)
        qpos[:, start + 3:start + 7] = turn
        qpos[:, start + 2] += lift
    return qpos


class PogoTask:
    VOLTS, GRIP = (6.8, 8.2), (.4, 1.2)  # Battery voltage and friction of the floor.
    LATE = .2                           # Share of robots whose motion sensor lags a step behind.

    def __init__(self, count, *, seed=0, tidiness=.3, push=0., tilt=3., hop=HOP, follow=0., help=0., stick=Stick()):
        self.rng, self.stick = np.random.default_rng(seed), stick
        self.pool = pool = pogo_pool(count, stick)
        self.count = n = count
        self.tidiness, self.push, self.tilt, self.hop = tidiness, push, tilt, hop
        assert pool.model.joint(FRAME).qposadr[0] == STICK_Q and pool.model.joint(JOINT).qposadr[0] == SPRING_Q
        self.action, self.before, self.joint_velocity = (np.zeros((n, 14)) for _ in range(3))
        self.gyro, self.down = np.zeros((n, 3)), np.zeros((n, 3))
        self.parameters, self.spring = np.zeros((n, 11)), np.zeros((n, 3))
        self.encoder_offset, self.crooked = np.zeros((n, 14)), np.zeros((n, 3, 3))
        self.late = np.zeros(n, bool)
        self.age, self.next_push = np.zeros(n, int), np.zeros(n, int)
        self.air, self.peak, self.hops, self.ground, self.bounce = (np.zeros(n) for _ in range(5))
        self.going = np.zeros((n, 2))  # Sideways speed, averaged over about one hop.
        self.recent, self.fall_cost = {}, 6.
        self.help, self.helped = help, np.zeros(n)  # A steadying hand, see _steady.
        self.follow = follow  # Pay for copying the bounce of search.py, while learning it.
        self.pump = Pump(pool.home) if follow else None
        self.restart(np.arange(n))
        self.age[:] = self.rng.integers(0, EPISODE, n)

    def restart(self, ids):
        rng, n, pool = self.rng, len(ids), self.pool
        if not n:
            return
        u = rng.uniform
        self.parameters[ids] = np.column_stack([
            rng.choice([3, 4, 5, 6], n, p=[.2, .25, .25, .3]), u(*self.VOLTS, n), u(.9, 1.1, n), u(*self.GRIP, n), u(.95, 1.05, n),
            u(-.006, .006, (n, 3)), u(-.005, .005, (n, 3))])
        self.spring[ids] = np.column_stack([
            self.stick.stiffness * u(.85, 1.15, n), self.stick.damping * u(.5, 2., n),
            self.stick.friction * u(.3, 2.5, n)])
        limit = math.radians(self.tilt)
        # Let go by a person: a little crooked, a little above the floor or already on it.
        qpos = tilted(pool.home_qpos, u(-limit, limit, n), u(-limit, limit, n), u(-math.pi, math.pi, n),
                      u(0, .02, n) * (u(size=n) < .5) + .001)
        qpos[:, 7:21] += u(-.02, .02, (n, 14))
        qvel = np.zeros((n, pool.model.nv))
        qvel[:, :3] = qvel[:, STICK_V:STICK_V + 3] = u(-.05, .05, (n, 3))
        pool.set_spring(ids, JOINT, *self.spring[ids].T)
        pool.reset(ids, qpos, qvel, self.parameters[ids])
        for value in (self.action, self.before, self.joint_velocity, self.age, self.air, self.peak, self.hops,
                      self.ground, self.bounce, self.going):
            value[ids] = 0
        self.encoder_offset[ids] = u(-.015, .015, (n, 14))
        self.crooked[ids] = small_rotation(rng, n, 2)
        self.late[ids] = u(size=n) < self.LATE
        self.gyro[ids], self.down[ids] = 0, world_down(qpos[:, 3:7])
        self.next_push[ids] = rng.integers(100, 300, n)
        self.helped[ids] = self.help * u(.3, 1, n)

    def observe(self):
        """Return the policy's 61 noisy values and the critic's exact ones."""
        pool, rng, n = self.pool, self.rng, self.count
        qpos, qvel, p = pool.qpos, pool.qvel, self.parameters
        gyro, down = qvel[:, 3:6], world_down(qpos[:, 3:7])
        seen_gyro = np.where(self.late[:, None], self.gyro, gyro)
        seen_down = np.where(self.late[:, None], self.down, down)
        self.gyro, self.down = gyro.copy(), down
        joints, velocity = qpos[:, 7:21] - pool.home, qvel[:, 6:20]
        noise = lambda size, width: rng.uniform(-size, size, (n, width))
        turn = lambda v: np.einsum("nij,nj->ni", self.crooked, v)
        actor = np.concatenate([
            turn(seen_gyro) + noise(.06, 3), turn(seen_down) + noise(.02, 3),
            joints + self.encoder_offset + noise(.01, 14), self.joint_velocity + noise(.25, 14),
            self.action, np.zeros((n, 13))], 1)
        self.joint_velocity = velocity.copy()  # The servos report speed one step late.
        critic = np.concatenate([
            gyro * .3, down, joints, velocity * .1, self.action, self._level(qvel[:, :3]), qvel[:, 2:3],
            self._level(qpos[:, :3]) * 3, qpos[:, 2:3] * 10 - 2, world_down(qpos[:, STICK_Q + 3:STICK_Q + 7]),
            self._level(qpos[:, STICK_Q:STICK_Q + 3] - qpos[:, :3]) * 10, qpos[:, SPRING_Q:] * 30, qvel[:, SPRING_V:],
            pool.extra[:, :1] * .05, pool.extra[:, 2:3] * 30, self.air[:, None] * 5, self.peak[:, None] * 30,
            p[:, :1] - 4.5, p[:, 1:2] - 7.5, p[:, 3:4], p[:, 5:7] * 100, self.spring[:, :1] / 300 - 2.6,
            self.spring[:, 1:], self.helped[:, None]], 1)
        return actor.astype(np.float32), critic.astype(np.float32)

    def _level(self, vector):
        """The horizontal part of a world vector, turned to the duck's heading."""
        w, x, y, z = self.pool.qpos[:, 3:7].T
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        c, s = np.cos(yaw), np.sin(yaw)
        return np.stack([c * vector[:, 0] + s * vector[:, 1], c * vector[:, 1] - s * vector[:, 0]], 1)

    def _steady(self):
        """Hold duck and stick upright, more weakly the better they do without it.

        Without this the policy learns that it stays up longest by not bouncing at all. It
        turns everything about the tip, and slows it down sideways.
        """
        qpos, qvel = self.pool.qpos, self.pool.qvel
        w, x, y, z = qpos[:, 3:7].T
        up = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x)], 1)
        turn = rotation(qpos[:, 3:7])
        spin = np.einsum("nij,nj->ni", turn, qvel[:, 3:6])[:, :2]
        change = np.zeros((self.count, 3))
        change[:, :2] = 150. * np.stack([up[:, 1], -up[:, 0]], 1) - 20. * spin
        change *= self.helped[:, None] * CONTROL_DT
        stick = rotation(qpos[:, STICK_Q + 3:STICK_Q + 7])
        tip = qpos[:, STICK_Q:STICK_Q + 3] + stick @ np.array([AXIS_X, 0., -HEIGHT])
        slow = -3. * self.helped[:, None] * CONTROL_DT * qvel[:, :2]
        for q, v, frame in ((0, 0, turn), (STICK_Q, STICK_V, stick)):
            qvel[:, v:v + 3] += np.cross(change, qpos[:, q:q + 3] - tip)
            qvel[:, v:v + 2] += slow
            qvel[:, v + 3:v + 6] += np.einsum("nji,nj->ni", frame, change)

    def _shove(self):
        """Push some duck and stick sideways, every two to six seconds."""
        due = np.flatnonzero(self.age >= self.next_push)
        if len(due) and self.push:
            shove = self.rng.uniform(-self.push, self.push, (len(due), 2))
            self.pool.qvel[due, :2] += shove
            self.pool.qvel[due, STICK_V:STICK_V + 2] += shove
            self.next_push[due] = self.age[due] + self.rng.integers(100, 300, len(due))

    def _less_help(self):
        up = self.recent.get("seconds", 0.) / 12.
        self.help = float(np.clip(self.help * (.9975 if up > .65 else 1.001 if up < .4 else 1.), 0, 1))
        if self.help < .004:
            self.help = 0.
        self.recent["help"] = self.help

    def example(self):
        """What the found bounce would do now, as offsets from the home pose, and for which robots."""
        wanted = np.clip(self.pump.act(self.age, self.down, self.gyro), *self.pool.limits.T) - self.pool.home
        return wanted, np.ones(self.count, bool)

    def step(self, action):
        pool = self.pool
        copying = np.exp(-np.square(action - self.example()[0]).sum(1) / 2.) if self.follow else 0.
        self.age += 1
        self._shove()
        if self.help:
            self._steady()
            self._less_help()
        pool.step(np.clip(pool.home + action, *pool.limits.T))
        broken = ~np.isfinite(pool.qpos).all(1) | ~np.isfinite(pool.qvel).all(1)
        down = np.nan_to_num(world_down(pool.qpos[:, 3:7]))
        away = np.linalg.norm(pool.qpos[:, :2], axis=1)
        idle = self.ground > IDLE * (1 + (self.hops == 0))  # Just standing there is not worth anything.
        fell = broken | idle | (down[:, 2] > -.75) | (pool.extra[:, 8] > TOUCH) | (away > STRAY)
        rewards = self._rewards(action, down, away)
        rewards["follow"] = self.follow * copying * np.ones(self.count)
        reward = np.nan_to_num(sum(rewards.values())) * CONTROL_DT - self.fall_cost * fell
        self.before, self.action = self.action, action.copy()
        ended = (self.age >= EPISODE) & ~fell
        for i in np.flatnonzero(ended | fell):
            seconds = self.age[i] * CONTROL_DT
            self._note("seconds", seconds)
            self._note("hops_per_second", self.hops[i] / seconds)
            self._note("strayed", away[i])
        return reward, fell, ended, dict(rewards=rewards, tracked=self.recent)

    def _note(self, name, value):
        self.recent[name] = .996 * self.recent.get(name, value) + .004 * value

    def _rewards(self, action, down, away):
        pool, extra, k = self.pool, self.pool.extra, self.tidiness
        joints = pool.qpos[:, 7:21] - pool.home
        bell = lambda x, width: np.exp(-np.square(x / width))
        touching = extra[:, 0] > TOUCH
        height = np.clip(extra[:, 2], 0, None) * ~touching  # Standing on the edge of the foot is no hop.
        landed = touching & (self.air > .03)
        jumped = landed * np.clip(self.peak / self.hop, 0, 1)
        above = landed * np.clip(self.peak / self.hop - 1.2, 0, 1)
        self.hops += landed
        self.bounce = np.where(landed, .5 * self.bounce + .5 * jumped, self.bounce)
        for i in np.flatnonzero(landed):
            self._note("hop_mm", self.peak[i] * 1000)
        self.peak = np.where(touching, 0, np.maximum(self.peak, height))
        self.air = np.where(touching, 0, self.air + CONTROL_DT)
        self.ground = np.where(touching, self.ground + CONTROL_DT, 0)
        change = np.square(action - self.before).sum(1)
        limit, target = pool.limits, pool.home + action
        beyond = np.clip(limit[:, 0] - target, 0, 6).sum(1) + np.clip(target - limit[:, 1], 0, 6).sum(1)
        stick = world_down(pool.qpos[:, STICK_Q + 3:STICK_Q + 7])
        speed = np.square(pool.qvel[:, :2]).sum(1)
        self.going += .06 * (pool.qvel[:, :2] - self.going)
        going = np.linalg.norm(self.going, axis=1)
        return dict(
            alive=.3 + 1.2 * self.bounce,
            hop=.4 * jumped / CONTROL_DT,
            height=1. * np.clip(height / self.hop, 0, 1),
            upright=(.2 + self.bounce) * (bell(np.hypot(down[:, 0], down[:, 1]), .15) + .5 * bell(np.hypot(stick[:, 0], stick[:, 1]), .15)),
            place=(.2 + self.bounce) * bell(away, .1),
            still=.8 * self.bounce * bell(going, .06) - 2. * going.clip(0, 1),
            drift=-4. * speed.clip(0, 1),
            too_high=-.15 * above / CONTROL_DT,
            spin=-.05 * np.square(pool.qvel[:, 5]).clip(0, 40),
            wobble=-.03 * np.square(pool.qvel[:, 3:5]).sum(1).clip(0, 60),
            posture=-.15 * np.square(joints).sum(1),
            smooth=-.05 * k * np.minimum(change, 40),
            limits=-.1 * k * beyond,
            power=-.02 * k * extra[:, 7],
            end_stop=-150. * np.clip(pool.qpos[:, SPRING_Q] - STROKE + .006, 0, .02),
        )
