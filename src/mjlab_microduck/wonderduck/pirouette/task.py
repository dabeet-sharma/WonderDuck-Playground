"""The pirouette task: once round to the left on the left foot, ending the way it faced.

Built on the cartwheel task: Hiwonder's standing policy holds the duck, the pirouette
policy is in charge for 1.4 seconds, and the standing policy takes it back. Turning
earns the most while the left foot is the only thing that touches the floor. It starts
with small turns, which grow to a full one while most attempts succeed.

A duck can't feel which way it faces, and its policy remembers nothing. So a small
program counts the turn with the gyro (``Compass``) and puts how far there is to go
where the turning command normally sits, with the time next to it.
"""

import math

import numpy as np
import torch

from ..cartwheel.task import AVERAGE, CartwheelTask
from ..flip.task import TOUCH, TURN
from ..running.fastsim import CONTROL_DT
from ..running.task import world_down, yaw_of

SKILL = round(1.4 / CONTROL_DT)  # How long the pirouette policy is in charge.
EPISODE = round(2.6 / CONTROL_DT)
NEARLY = .5  # Stopping is paid from this far before the end.
LATE = round(.9 / CONTROL_DT)  # When standing starts to pay for a turn that was cut short.
CLOCK, TO_GO = 48, 50  # Where the policy sees the time and the turn that is left.


def gripping_feet(spec):
    """Let the floor resist a foot that twists on the spot, which the model normally leaves out."""
    for geom in spec.geoms:
        if geom.name in ("left_foot_collision", "right_foot_collision"):
            geom.condim = 4


def turn_since(quaternion, before, direction=1):
    """The turn since the heading was ``before``, and the heading now."""
    heading = direction * yaw_of(quaternion)
    return (heading - before + math.pi) % TURN - math.pi, heading


class Compass:
    """Counts how far the duck has turned, from its gyro and the direction of gravity at the start."""

    def __init__(self, down):
        x, y, z = -np.asarray(down, float) / np.linalg.norm(down)
        roll, pitch = math.atan2(y, z), math.atan2(-x, math.hypot(y, z))
        cr, sr, cp, sp = math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2)
        self.quaternion = np.array([cr * cp, sr * cp, cr * sp, -sr * sp])
        self.turned, self.heading = 0., yaw_of(self.quaternion[None])[0]
        self.gyro = None

    def update(self, gyro):
        """Take the next gyro reading, one control step after the last. Returns the turn so far."""
        gyro = np.asarray(gyro, float)
        rate = gyro if self.gyro is None else (gyro + self.gyro) / 2
        self.gyro = gyro
        speed = np.linalg.norm(rate) + 1e-12
        half = speed * CONTROL_DT / 2
        w, x, y, z = self.quaternion
        a, (b, c, d) = math.cos(half), math.sin(half) * rate / speed
        self.quaternion = np.array([w * a - x * b - y * c - z * d, w * b + x * a + y * d - z * c,
                                    w * c - x * d + y * a + z * b, w * d + x * c - y * b + z * a])
        turn, heading = turn_since(self.quaternion[None], self.heading)
        self.turned, self.heading = self.turned + turn[0], heading[0]
        return self.turned


def commands(since, turned, goal=TURN):
    """The clock and the turn that is left, as the policy sees them ``since`` steps after its start."""
    return since / SKILL, goal - turned


class PirouetteTask(CartwheelTask):
    """``furthest_goal`` is the largest turn it practises. It grows up to a full turn while at
    least half of the attempts succeed, and after that ``variety`` does, which is how much
    robots differ from the average one, 0 to 1.
    """

    change = staticmethod(gripping_feet)

    def __init__(self, count, *, variety=1., furthest_goal=TURN, **settings):
        self.count, self.variety = count, variety
        # Heading, turn on the left foot alone, error of the counted turn, and how far it wandered.
        self.heading, self.alone, self.gyro_scale, self.gyro_offset = (np.zeros(count) for _ in range(4))
        self.home_at = np.zeros((count, 2))
        # Seconds on one foot, and whether the other foot has come down again after that.
        self.one_foot, self.put_down = np.zeros(count), np.zeros(count, bool)
        # How far to turn, and the furthest that is asked for now.
        self.goal, self.furthest_goal = np.full(count, TURN), furthest_goal
        super().__init__(count, midair=0., airborne_bonus=0., **settings)

    def load_example(self):
        """There is no motion to copy. Every attempt starts from standing."""
        self.frames = [self.pool.home_qpos[None], np.zeros((1, 20)), np.zeros(1)]
        return np.zeros((1, 14))

    def random_robots(self, n):
        robots = AVERAGE + self.variety * (super().random_robots(n) - AVERAGE)
        robots[:, 0] = np.round(robots[:, 0])
        return robots

    def restart(self, ids):
        super().restart(ids)
        if len(ids):
            self.begin[ids] = self.rng.integers(5, 25, len(ids))
            self.end[ids] = self.begin[ids] + SKILL
            self.goal[ids] = TURN
            if self.furthest_goal < TURN:
                self.goal[ids] = self.furthest_goal * self.rng.uniform(.6, 1, len(ids))
            self.encoder_offset[ids] *= self.variety
            self.crooked[ids] = np.eye(3) + self.variety * (self.crooked[ids] - np.eye(3))
            self.heading[ids] = yaw_of(self.pool.qpos[ids, 3:7])
            self.alone[ids], self.one_foot[ids], self.put_down[ids] = 0, 0, False
            self.gyro_scale[ids] = self.rng.uniform(.98, 1.02, len(ids))
            self.gyro_offset[ids] = self.rng.uniform(-.05, .05, len(ids))
            self.home_at[ids] = self.pool.qpos[ids, :2]

    def observe(self):
        actor, critic = super().observe()
        # The standing policy, which reads ``self.seen``, gets no commands.
        self.seen = actor.copy()
        counted = self.turned * self.gyro_scale + self.gyro_offset
        clock, to_go = commands(self.age - self.begin, counted, self.goal)
        ours = self.in_charge()
        actor[:, CLOCK], actor[:, TO_GO] = clock * ours, to_go * ours
        away = self.pool.qpos[:, :2] - self.home_at
        more = np.column_stack([self.goal - self.turned, self.put_down, self.alone / 3, np.hypot(*away.T) * 10,
                                (self.age - self.begin) / SKILL])
        return actor, np.concatenate([critic, more], 1).astype(np.float32)

    def step(self, action):
        pool = self.pool
        with torch.no_grad():
            holding = self.standing(torch.from_numpy(self.seen)).numpy()
        action = np.where(self.in_charge()[:, None], action, holding)
        pool.step(np.clip(pool.home + action, *pool.limits.T))
        self.age += 1
        broken = ~np.isfinite(pool.qpos).all(1) | ~np.isfinite(pool.qvel).all(1)
        qpos = np.nan_to_num(pool.qpos)
        down = world_down(qpos[:, 3:7])
        turn, self.heading = turn_since(qpos[:, 3:7], self.heading)
        self.turned += turn
        started = self.age > self.begin
        left, right = pool.extra[:, 0] > TOUCH, pool.extra[:, 1] > TOUCH
        self.put_down |= right & (self.one_foot > .05)
        # Only one unbroken spin counts, so nothing is gained by pushing off again.
        on_one_foot = left & ~right & started & ~self.put_down
        self.one_foot += CONTROL_DT * on_one_foot
        gain = np.clip(np.minimum(self.turned, self.goal) - self.furthest, 0, 1) * started
        self.furthest += gain
        self.alone += gain * on_one_foot
        self.airtime += CONTROL_DT * (~left & ~right & started)
        reached = self.furthest > self.goal - NEARLY
        # Coming down early must not pay sooner than finishing the turn.
        done = reached | self.put_down & (self.age - self.begin > LATE)
        fell = (down[:, 2] > -.75) | (pool.extra[:, 8] > 40)
        late = ~(reached | self.put_down) & (self.age >= self.end)
        failed = broken | fell | late | (self.turned < -.8) | (self.turned > self.goal + 2)
        rewards = self._rewards(action, down, gain, on_one_foot, done, started)
        reward = np.nan_to_num(sum(rewards.values())) * CONTROL_DT - 8. * failed
        self.before, self.action = self.action, action.copy()
        ended = (self.age >= EPISODE) & ~failed
        self._remember(failed, ended, down)
        return reward, failed, ended, dict(rewards=rewards, tracked=self.recent)

    def _remember(self, failed, ended, down):
        """Keep running averages, and ask for more once most attempts succeed."""
        over = failed | ended
        if not over.any():
            return
        off = np.degrees(np.abs(self.turned - self.goal))
        # A small turn may be mostly wind-up on two feet; of a full one, 300 degrees must be on one foot.
        enough = self.alone > .84 * self.goal**2 / TURN
        good = ended & (off < 15) & enough & (down[:, 2] < -.9)
        for name, value in dict(landed=good, upright=ended, alone=np.degrees(self.alone), airtime=self.airtime).items():
            now, part = float(np.mean(value[over])), min(1., over.sum() / 300)
            self.recent[name] = (1 - part) * self.recent.get(name, now) + part * now
        if self.recent["landed"] > .5:
            if self.furthest_goal < TURN:
                self.furthest_goal = min(TURN, self.furthest_goal + .003)
            else:
                self.variety = min(1., self.variety + .0004)
        self.recent.update(variety=self.variety, furthest_goal=np.degrees(self.furthest_goal))
        if (ended & over).any():
            now = float(off[ended & over].mean())
            self.recent["degrees_off"] = .9 * self.recent.get("degrees_off", now) + .1 * now

    def _rewards(self, action, down, gain, on_one_foot, done, started):
        pool, extra, k = self.pool, self.pool.extra, self.tidiness
        joints = pool.qpos[:, 7:] - pool.home
        bell = lambda x, width: np.exp(-np.square(x / width))
        change = np.square(action - self.before).sum(1)
        limit, target = pool.limits, pool.home + action
        beyond = np.clip(limit[:, 0] - target, 0, 6).sum(1) + np.clip(target - limit[:, 1], 0, 6).sum(1)
        standing = ~started | done
        off = np.where(started, self.turned - self.goal, 0)
        # Not falling comes first, then which way it faces.
        steady = bell(np.arccos(np.clip(-down[:, 2], -1, 1)), .4)
        facing = steady * (.4 + .35 * bell(off, .15) + .25 * bell(off, .6))
        # A turn that was made on one foot is worth more for as long as the duck stands there.
        facing *= np.where(started, .2 + .8 * np.clip(self.alone / (.97 * self.goal), 0, 1)**2, 1)
        planted = (extra[:, :2] > TOUCH).mean(1)
        still = bell(np.linalg.norm(pool.qvel[:, 3:6], axis=1), 2.)
        posture = bell(np.sqrt(np.square(joints).sum(1)), 1.)
        spinning = started & (self.furthest > .15 * self.goal) & (self.furthest < .85 * self.goal)
        away = np.hypot(*(np.nan_to_num(pool.qpos[:, :2]) - self.home_at).T)
        return dict(
            # Turning only pays while upright: in full up to 14 degrees, not at all past 32.
            turn=(.1 + 1.4 * on_one_foot) * np.clip((-down[:, 2] - .85) / .12, 0, 1)
                 * (1 + self.furthest / 3) * gain / CONTROL_DT,
            # The other foot stays up, and clearly so, until the turn is nearly over.
            foot_up=2. * spinning * on_one_foot * np.clip(extra[:, 3] / .04, 0, 1),
            up=2. * steady * standing,
            facing=3. * facing * standing,
            planted=2. * facing * planted * standing,
            height=2. * facing * bell(pool.qpos[:, 2] - pool.home_qpos[2], .025) * standing,
            still=2. * facing * planted * still * standing,
            posture=4. * facing * planted * posture * standing,
            # Fast at first, but slowing down in time to stop.
            brake=-.6 * np.clip(
                pool.qvel[:, 5] - np.clip(1.5 + 5.5 * (self.goal - self.turned), 1.5, 13), 0, 10) * started,
            # Besides knees and trunk this is also the top edge of a foot, so it is only a cost.
            floor=-2. * (extra[:, 8] > TOUCH) - .08 * extra[:, 8].clip(0, 60),
            lean=-25. * (1 + down[:, 2]).clip(0, .3),
            wobble=-.01 * np.square(pool.qvel[:, 3:5]).sum(1).clip(0, 100),
            wander=-8. * np.clip(away - .03, 0, .3) * started,
            landing=-.01 * np.clip(extra[:, :2] - 30, 0, 150).sum(1),
            touching=-.3 * np.minimum(extra[:, 6], 3),
            smooth=-.05 * k * np.minimum(change, 40),
            limits=-.1 * k * beyond,
            power=-.02 * k * extra[:, 7],
            calm=-.004 * np.square(pool.qvel[:, 6:]).sum(1).clip(0, 300) * standing,
        )
