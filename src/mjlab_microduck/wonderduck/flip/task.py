"""The front flip task: what the policy sees, what it is paid for, and how robots vary.

As on the robot, Hiwonder's standing policy holds the duck, the flip policy is in
charge for one second, and then the standing policy takes it back. The flip is only
worth something if that works out. Rotation is paid once per radian, and pays more
while nothing touches the floor.
"""

import json
import math
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import torch

from ..running.fastsim import CONTROL_DT, WALKING, RobotPool
from ..running.policy import Actor
from ..running.task import small_rotation, world_down

STANDING = WALKING.with_name("standing.onnx")
SKILL = round(1. / CONTROL_DT)  # How long the flip policy is in charge.
EPISODE = round(3. / CONTROL_DT)
TURN = 2 * math.pi
NEARLY = TURN - 1.3  # From here on, landing is paid.
LANDING = 4.7  # From here on, only the feet should touch the floor.
TOUCH = .1  # Newtons.


TAKEOFF = Path(__file__).with_name("takeoff.json")


def load_takeoff(home, limits):
    """Joint targets of the take-off that ``search.py`` found, one row per policy step."""
    found = json.loads(TAKEOFF.read_text())
    times, knots = np.array(found["times"]), np.array(found["targets"])
    steps = np.arange(round(times[-1] / CONTROL_DT)) * CONTROL_DT
    bends = np.stack([np.interp(steps, times, column) for column in knots.T], 1)
    return spread(bends, home, limits)


def spread(bends, home, limits):
    """Left hip, knee, ankle, neck and head angles as targets for all 14 joints; the right leg mirrors the left."""
    targets = np.tile(home, (len(bends), 1))
    targets[:, 2:5], targets[:, 11:14], targets[:, 5:7] = bends[:, :3], -bends[:, :3], bends[:, 3:]
    return np.clip(targets, *limits.T)


def standing_policy():
    """Hiwonder's standing policy, for many robots at once."""
    graph = onnx.load(str(STANDING)).graph
    values = {item.name: torch.from_numpy(numpy_helper.to_array(item).copy()) for item in graph.initializer}
    actor = Actor()
    actor.mean.copy_(values["obs_normalizer._mean"][0])
    actor.std.copy_(values[graph.node[1].input[1]][0])
    actor.mlp.load_state_dict({name[4:]: value for name, value in values.items() if name.startswith("mlp.")})
    return actor


def pitch_of(down):
    """How far the trunk has tipped forward, -pi to pi."""
    return np.arctan2(down[:, 0], -down[:, 2])


class FlipTask:
    change = None  # An edit to the robot model, see ``light_model``.

    def __init__(self, count, *, seed=0, midair=.4, airborne_bonus=3., tidiness=.3, floor_cost=1., follow=0.,
                 clean=0., knock=1.):
        self.rng = np.random.default_rng(seed)
        self.pool = RobotPool(count, "ground", self.change)
        self.count = n = count
        self.midair = midair  # Share of attempts that start in the air, part-way round.
        self.airborne_bonus, self.tidiness, self.floor_cost = airborne_bonus, tidiness, floor_cost
        self.follow = follow  # Pay for copying the take-off, while learning it.
        # Costs of touching the floor with anything but the feet when landing, and of a hard knock.
        self.clean, self.knock = clean, knock
        self.brushed = np.zeros(n, bool)
        self.takeoff = self.load_example()
        self.action, self.before, self.joint_velocity = (np.zeros((n, 14)) for _ in range(3))
        self.gyro, self.down = np.zeros((n, 3)), np.zeros((n, 3))
        self.standing = standing_policy()
        self.seen = None
        self.parameters = np.zeros((n, 11))
        self.encoder_offset, self.crooked = np.zeros((n, 14)), np.zeros((n, 3, 3))
        self.late, self.from_air = np.zeros(n, bool), np.zeros(n, bool)
        self.age, self.begin, self.end = (np.zeros(n, int) for _ in range(3))
        # Rotation so far, the furthest it has been, and how much of that was in the air.
        self.turned, self.furthest, self.flown, self.airtime = (np.zeros(n) for _ in range(4))
        self.tilt = np.zeros(n)
        self.recent = {}
        self.restart(np.arange(n))
        self.age[:] = self.rng.integers(0, 10, n)

    def load_example(self):
        """The motion to copy at first, as offsets from the home pose."""
        return load_takeoff(self.pool.home, self.pool.limits) - self.pool.home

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
        qvel = np.zeros((n, 20))
        air = u(size=n) < self.midair
        # In the air: a height, a climb and a spin that together bring the feet round to the
        # floor. From a full spin (hard = 1) down to nearly standing already (hard = 0).
        hard = u(0, 1, n)
        height, climb, spin = .11 + hard * u(0, .13, n), hard * u(-.8, .8, n), hard * u(0, 14, n)
        fall = (climb + np.sqrt(climb**2 + 2 * 9.81 * (height - .11))) / 9.81
        pitch = np.where(air, np.clip(TURN + (.3 + hard) * u(-.6, .3, n) - spin * fall, 2., TURN + .2),
                         u(-.04, .04, n))
        roll, yaw = u(-.04, .04, n), u(-math.pi, math.pi, n)
        cy, sy, cp, sp, cr, sr = (f(a / 2) for a in (yaw, pitch, roll) for f in (np.cos, np.sin))
        qpos[:, 3:7] = np.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                                 cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], 1)
        qpos[:, 7:] += u(-.05, .05, (n, 14))
        if air.any():
            # In the air, legs bent at random, spinning forwards.
            k = int(air.sum())
            low, high = self.pool.limits.T
            bend = (low + high) / 2 + u(-.4, .4, (k, 14)) * (high - low)
            bend = self.pool.home + hard[air, None] * (bend - self.pool.home)
            bend[:, 9:] = -bend[:, :5]  # The right leg mirrors the left.
            bend[:, [0, 1, 7, 8, 9, 10]] = self.pool.home[[0, 1, 7, 8, 9, 10]]
            qpos[air, 7:] = np.clip(bend, low, high)
            qpos[air, 2] = height[air]
            qvel[air, 2] = climb[air]
            speed = hard[air] * u(-.4, .6, k)
            qvel[air, 0], qvel[air, 1] = speed * np.cos(yaw[air]), speed * np.sin(yaw[air])
            qvel[air, 4] = spin[air]
        self.pool.reset(ids, qpos, qvel, self.parameters[ids])
        for value in (self.action, self.before, self.joint_velocity, self.age,
                      self.furthest, self.flown, self.airtime, self.brushed):
            value[ids] = 0
        self.action[ids] = self.before[ids] = np.where(air[:, None], qpos[:, 7:] - self.pool.home, 0)
        self.from_air[ids] = air
        self.turned[ids] = self.furthest[ids] = np.where(air, pitch, 0)
        self.encoder_offset[ids] = u(-.015, .015, (n, 14))
        self.crooked[ids] = small_rotation(rng, n, 4)
        self.late[ids] = u(size=n) < .5
        down = world_down(qpos[:, 3:7])
        self.gyro[ids], self.down[ids], self.tilt[ids] = qvel[:, 3:6], down, pitch_of(down)
        self.begin[ids] = np.where(air, 0, rng.integers(10, 50, n))
        self.end[ids] = np.where(air, rng.integers(15, 45, n), self.begin[ids] + SKILL)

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
        self.seen = actor
        self.joint_velocity = velocity.copy()  # The servos report speed one step late.
        extra, p = pool.extra, self.parameters
        since = np.clip(self.age - self.begin, -10, 80) * CONTROL_DT
        critic = np.concatenate([
            gyro * .2, down, joints, velocity * .1, self.action, self.in_charge()[:, None], since[:, None],
            self.turned[:, None] / 3, self.furthest[:, None] / 3, (self.furthest > NEARLY)[:, None],
            self._forward(), pool.qpos[:, 2:3] * 10, extra[:, :2] * .1, extra[:, 2:4] * 10, extra[:, 8:9] * .1,
            (EPISODE - self.age)[:, None] / EPISODE, self.airtime[:, None] * 5,
            p[:, :1] - 4.5, p[:, 1:2] - 7.5, p[:, 3:4], p[:, 5:6] * 100], 1)
        return actor, critic.astype(np.float32)

    def _forward(self):
        """Speed forwards, sideways and up, along where the duck's sides point."""
        w, x, y, z = self.pool.qpos[:, 3:7].T
        side = np.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z)], 1)
        side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-6
        vx, vy, vz = self.pool.qvel[:, :3].T
        return np.stack([side[:, 1] * vx - side[:, 0] * vy, side[:, 0] * vx + side[:, 1] * vy, vz], 1)

    def in_charge(self):
        """Which robots the flip policy moves now; the standing policy moves the others."""
        return (self.age >= self.begin) & (self.age < self.end)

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
        tilt = pitch_of(down)
        self.turned += (tilt - self.tilt + math.pi) % TURN - math.pi
        self.tilt = tilt
        extra = pool.extra
        flying = (extra[:, :2].max(1) < TOUCH) & (extra[:, 8] < TOUCH)
        started = self.age > self.begin
        gain = np.clip(np.minimum(self.turned, TURN) - self.furthest, 0, 1) * started
        self.furthest += gain
        self.flown += gain * flying
        self.airtime += CONTROL_DT * (flying & started & (self.furthest < TURN - .1))
        self.brushed |= (extra[:, 8] > TOUCH) & (self.furthest > LANDING)
        done = self.furthest > NEARLY
        late = ~done & (self.age >= self.end)
        crooked = np.abs(down[:, 1]) > .75
        toppled = done & ((down[:, 2] > -.1) & (self.furthest > TURN - .3) | (self.turned > TURN + 1.3))
        early = ~started & (down[:, 2] > -.6)
        failed = broken | late | crooked | toppled | early | (self.turned < -1.8)
        rewards = self._rewards(action, down, gain, flying, done, started)
        rewards["follow"] = self.follow * copying
        reward = np.nan_to_num(sum(rewards.values())) * CONTROL_DT - 3. * failed
        self.before, self.action = self.action, action.copy()
        ended = (self.age >= EPISODE) & ~failed
        self._remember(failed, ended, down)
        return reward, failed, ended, dict(rewards=rewards, tracked=self.recent)

    def _remember(self, failed, ended, down):
        """Keep running averages over the attempts that began from standing."""
        over = (failed | ended) & self.from_air
        if over.any():
            now, part = float(np.mean((ended & (down[:, 2] < -.9))[over])), min(1., over.sum() / 300)
            self.recent["landed_from_midair"] = (1 - part) * self.recent.get("landed_from_midair", now) + part * now
        over = (failed | ended) & ~self.from_air
        if not over.any():
            return
        good = ended & (self.furthest > TURN - .3) & (down[:, 2] < -.9)
        for name, value in dict(landed=good, clean=good & ~self.brushed, turned=np.degrees(self.furthest), flown=np.degrees(self.flown),
                                airtime=self.airtime).items():
            now, part = float(np.mean(value[over])), min(1., over.sum() / 300)
            self.recent[name] = (1 - part) * self.recent.get(name, now) + part * now

    def example(self):
        """What the found take-off would do now, and which robots it applies to."""
        since = self.age - self.begin
        wanted = self.takeoff[np.clip(since, 0, len(self.takeoff) - 1)] * (since >= 0)[:, None]
        return wanted, (since < len(self.takeoff)) & ~self.from_air

    def _rewards(self, action, down, gain, flying, done, started):
        pool, extra, k = self.pool, self.pool.extra, self.tidiness
        joints = pool.qpos[:, 7:] - pool.home
        bell = lambda x, width: np.exp(-np.square(x / width))
        change = np.square(action - self.before).sum(1)
        limit = pool.limits
        target = pool.home + action
        beyond = np.clip(limit[:, 0] - target, 0, 6).sum(1) + np.clip(target - limit[:, 1], 0, 6).sum(1)
        standing = ~started | done
        left_to_turn = np.where(done, np.minimum(np.abs(self.turned - TURN), 3), self.turned)
        upright = .7 * bell(left_to_turn, .4) + .3 * bell(left_to_turn, .9)
        planted = (extra[:, :2] > TOUCH).mean(1)
        still = bell(np.linalg.norm(pool.qvel[:, 3:6], axis=1), 3.)
        posture = bell(np.sqrt(np.square(joints).sum(1)), 1.)
        return dict(
            turn=(1.2 + self.airborne_bonus * flying) * (1 + self.furthest / 3) * gain / CONTROL_DT,
            upright=2. * upright * standing,
            planted=2. * upright * planted * standing,
            height=2. * upright * bell(pool.qpos[:, 2] - pool.home_qpos[2], .025) * standing,
            still=2. * upright * planted * still * standing,
            posture=4. * upright * planted * posture * standing,
            sideways=-3. * np.square(down[:, 1]) - .02 * np.square(pool.qvel[:, [3, 5]]).sum(1).clip(0, 100),
            legs_apart=-.5 * np.square(joints[:, [0, 1, 7, 8, 9, 10]]).sum(1),
            floor=-self.floor_cost * (.5 * (extra[:, 8] > TOUCH)
                                      + .15 * self.knock * np.clip(extra[:, 8] - 15, 0, 100)
                                      + 2. * (extra[:, 8] > TOUCH) * (self.furthest > 3.8)),
            brush=-self.clean * (extra[:, 8] > TOUCH) * (self.furthest > LANDING),
            landing=-.01 * np.clip(extra[:, :2] - 30, 0, 150).sum(1),
            smooth=-.05 * k * np.minimum(change, 40),
            limits=-.1 * k * beyond,
            power=-.02 * k * extra[:, 7],
            calm=-.004 * np.square(pool.qvel[:, 6:]).sum(1).clip(0, 300) * standing,
        )
