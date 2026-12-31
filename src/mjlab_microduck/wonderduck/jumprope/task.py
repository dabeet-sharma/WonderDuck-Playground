"""The jump rope task: what the policy sees, what it is paid for, and how robots and ropes vary.

As on the robot, Hiwonder's standing policy holds the duck while the rope waits behind it. The
skipping policy takes over when the rope starts to turn and gives back once it is parked again.
In training the rope touches nothing: how near it comes is measured. It starts out below the
floor and comes up while most passes are cleared.
"""

import numpy as np
import torch

from ..flip.task import standing_policy
from ..pirouette.task import gripping_feet, turn_since
from ..pogo.task import rotation
from ..running.fastsim import CONTROL_DT, RobotPool
from ..running.task import small_rotation, world_down, yaw_of
from .hop import Hop
from .rope import AXIS_HEIGHT, RADIUS, SHADOW, Turner, add_shadow

PLACE, SINE, TURNED, COSINE, SPEED = 48, 55, 56, 57, 59  # Where the policy sees its place, the rope and its turn.
PLACE_SCALE = 10.
LOOK = 4               # Policy steps between two looks of the depth sensor, which manages 15 a second.
SPEED_SCALE = .1
TURNS = (1.35, 1.65)   # Of the rope, per second.
SETTLE = 25            # Policy steps that it stays in charge after the rope has parked.
REST = 50              # Steps that the standing policy then has to hold the duck.
TOUCH, REACH = .1, .03  # Newtons, and metres up to which the rope's distance is measured.
HIT = .001             # Nearer than this counts as a touch, metres.
STRAY = .12            # An attempt ends this far from the start, metres.


def rope_inputs(angle, speed):
    """What the policy is told about the rope."""
    return np.sin(angle), np.cos(angle), speed * SPEED_SCALE


def scene(spec):
    add_shadow(spec)
    gripping_feet(spec)


class Lookout:
    """How far ahead of the rope's axis many ducks stand, as the depth sensor in the head would tell.

    A board in front of the duck, fixed to the rope's stand, gives the sensor something to measure
    against. It looks 12.5 times a second, is one to three policy steps late, and is a few
    millimetres off. The board and the sensor themselves are not simulated.
    """

    def __init__(self, count, rng):
        self.rng, self.past, self.value = rng, np.zeros((4, count)), np.zeros(count)
        self.late, self.off, self.wait = np.ones(count, int), np.zeros(count), np.zeros(count, int)

    def restart(self, ids, ahead):
        self.past[:, ids], self.value[ids] = ahead, ahead
        self.late[ids], self.off[ids] = self.rng.integers(1, 4, len(ids)), self.rng.uniform(-.006, .006, len(ids))
        self.wait[ids] = self.rng.integers(0, LOOK, len(ids))

    def look(self, ahead):
        """Take the true place, once per policy step, and return what the policy sees."""
        self.past = np.concatenate([np.asarray(ahead, float)[None], self.past[:-1]])
        now = self.wait == 0
        everyone = np.arange(len(now))
        fresh = self.past[self.late, everyone] + self.off + self.rng.normal(0, .003, len(now))
        self.value = np.where(now, fresh, self.value)
        self.wait = np.where(now, LOOK - 1, self.wait - 1)
        return np.clip(self.value * PLACE_SCALE, -1.5, 1.5)


class JumpRopeTask:
    def __init__(self, count, *, seed=0, sink=0., passes=(1, 12), tidiness=.3, follow=0., fall_cost=5., hard=.0,
                 trip=True, margin=.004, push=0., stray=1., help=0.):
        self.rng = np.random.default_rng(seed)
        self.pool = RobotPool(count, "ground", change=scene)
        self.count = n = count
        self.passes, self.tidiness, self.follow, self.fall_cost = passes, tidiness, follow, fall_cost
        self.sink, self.hard, self.trip, self.margin, self.push = sink, hard, trip, margin, push
        self.stray = stray  # Weight of staying on the spot.
        self.help, self.helped = help, np.zeros(count)  # A steadying hand, see _steady.
        self.standing, self.seen = standing_policy(), None
        self.turner, self.hop = Turner(n), Hop(self.pool.home) if follow else None
        self.action, self.before, self.joint_velocity = (np.zeros((n, 14)) for _ in range(3))
        self.gyro, self.down = np.zeros((n, 3)), np.zeros((n, 3))
        self.parameters = np.zeros((n, 11))
        self.encoder_offset, self.crooked = np.zeros((n, 14)), np.zeros((n, 3, 3))
        self.late = np.zeros(n, bool)
        self.age, self.begin, self.rest = (np.zeros(n, int) for _ in range(3))
        self.rope_x, self.rope_late, self.rope_off = np.zeros(n), np.zeros(n), np.zeros(n)
        self.closest, self.pending = np.full(n, REACH), np.zeros(n, bool)
        self.turned, self.heading, self.yaw_drift = np.zeros(n), np.zeros(n), np.zeros(n)
        self.cleared, self.tried, self.air = np.zeros(n, int), np.zeros(n, int), np.zeros(n)
        self.lookout = Lookout(n, self.rng)
        self.recent = {}
        self.restart(np.arange(n))
        self.age[:] = self.begin - self.rng.integers(0, 10, n)

    def restart(self, ids):
        rng, n = self.rng, len(ids)
        if not n:
            return
        u = rng.uniform
        self.parameters[ids] = np.column_stack([
            rng.choice([3, 4, 5, 6], n), u(6.9, 8.3, n), u(.9, 1.1, n), u(.5, 1.3, n), u(.95, 1.05, n),
            u(-.006, .006, (n, 3)), u(-.005, .005, (n, 3))])
        for column, low, high in ((1, 6.5, 6.9), (3, .35, .5)):  # Weak batteries and slippery feet.
            some = u(size=n) < self.hard
            self.parameters[ids[some], column] = u(low, high, some.sum())
        qpos = np.tile(self.pool.home_qpos, (n, 1))
        qpos[:, 2] += u(0, .003, n)
        roll, pitch, yaw = u(-.03, .03, n), u(-.03, .03, n), u(-.03, .03, n)
        qpos[:, 3:7] = np.stack([np.ones(n), roll / 2, pitch / 2, yaw / 2], 1)
        qpos[:, 3:7] /= np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
        qpos[:, 7:] += u(-.04, .04, (n, 14))
        self.pool.reset(ids, qpos, np.zeros((n, self.pool.model.nv)), self.parameters[ids])
        for value in (self.action, self.before, self.joint_velocity, self.age, self.rest, self.turned, self.cleared,
                      self.tried, self.air):
            value[ids] = 0
        self.turner.park(ids)
        self.closest[ids], self.pending[ids] = REACH, False
        self.encoder_offset[ids] = u(-.015, .015, (n, 14))
        self.crooked[ids] = small_rotation(rng, n, 3)
        self.late[ids] = u(size=n) < .4
        self.gyro[ids], self.down[ids] = 0, world_down(qpos[:, 3:7])
        self.heading[ids] = yaw_of(qpos[:, 3:7])
        self.yaw_drift[ids] = u(-.02, .02, n)     # rad/s, what the gyro adds to the counted turn.
        # The axis is not quite above the duck. The program that tells the policy the rope's angle makes up for
        # the delay of the motor's report, but not quite.
        self.rope_x[ids], self.rope_late[ids], self.rope_off[ids] = u(-.01, .01, n), u(-.007, .009, n), u(-.03, .03, n)
        self.lookout.restart(ids, -self.rope_x[ids])
        self.begin[ids] = rng.integers(15, 40, n)
        self.helped[ids] = self.help * u(.3, 1, n)

    def in_charge(self):
        """Which robots the skipping policy moves now; the standing policy moves the others."""
        return (self.age >= self.begin) & (self.rest < SETTLE)

    def observe(self):
        """Return the policy's 61 noisy values and the critic's exact ones."""
        pool, rng, n, t = self.pool, self.rng, self.count, self.turner
        gyro, down = pool.qvel[:, 3:6], world_down(pool.qpos[:, 3:7])
        seen_gyro = np.where(self.late[:, None], self.gyro, gyro)
        seen_down = np.where(self.late[:, None], self.down, down)
        self.gyro, self.down = gyro.copy(), down
        joints, velocity = pool.qpos[:, 7:] - pool.home, pool.qvel[:, 6:]
        noise = lambda size, width: rng.uniform(-size, size, (n, width))
        turn = lambda v: np.einsum("nij,nj->ni", self.crooked, v)
        mine = self.in_charge()
        commands = np.zeros((n, 13))
        seen = t.angle - self.rope_late * t.speed + self.rope_off + rng.uniform(-.02, .02, n)
        for place, value in zip((SINE, COSINE, SPEED), rope_inputs(seen, t.speed)):
            commands[:, place - 48] = value * mine
        commands[:, PLACE - 48] = self.lookout.look(pool.qpos[:, 0] - self.rope_x) * mine
        commands[:, TURNED - 48] = (self.turned + self.yaw_drift * (self.age - self.begin) * CONTROL_DT) * mine
        actor = np.concatenate([
            turn(seen_gyro) + noise(.06, 3), turn(seen_down) + noise(.02, 3),
            joints + self.encoder_offset + noise(.01, 14), self.joint_velocity + noise(.25, 14),
            self.action, commands], 1).astype(np.float32)
        self.seen = actor
        self.joint_velocity = velocity.copy()  # The servos report speed one step late.
        p, extra = self.parameters, pool.extra
        before = np.minimum(t.before_bottom(), 1.)
        critic = np.concatenate([
            gyro * .2, down, joints, velocity * .1, self.action, mine[:, None], (self.age >= self.begin)[:, None],
            np.minimum(self.rest, 80)[:, None] / 40, np.sin(t.angle)[:, None], np.cos(t.angle)[:, None],
            t.speed[:, None] * .1, before[:, None] * 2, np.minimum(t.left, 5)[:, None] / 5, pool.qvel[:, :3] * 2,
            (pool.qpos[:, :2] - np.stack([self.rope_x, 0 * self.rope_x], 1)) * 20, pool.qpos[:, 2:3] * 20 - 2,
            self.turned[:, None] * 3, self.closest[:, None] * 50, extra[:, :2] * .05, extra[:, 2:4] * 50,
            self.air[:, None] * 10, p[:, :1] - 4.5, p[:, 1:2] - 7.5, p[:, 3:4], p[:, 5:7] * 100,
            self.rope_late[:, None] * 50, self.rope_off[:, None] * 20], 1)
        return actor, critic.astype(np.float32)

    def example(self):
        """What the found skip would do now, as offsets from the home pose, and for which robots."""
        wanted = self.hop.act(self.turner.before_bottom(), self.down, self.gyro)
        return np.clip(wanted, *self.pool.limits.T) - self.pool.home, self.in_charge()

    def step(self, action):
        pool, t, n = self.pool, self.turner, self.count
        mine = self.in_charge()
        with torch.no_grad():
            holding = self.standing(torch.from_numpy(self.seen)).numpy()
        action = np.where(mine[:, None], action, holding)
        copying = mine * np.exp(-np.square(action - self.example()[0]).sum(1) / 2.) if self.follow else np.zeros(n)
        starting = np.flatnonzero(self.age == self.begin)
        if len(starting):
            t.start(starting, self.rng.uniform(*TURNS, len(starting)),
                    self.rng.integers(self.passes[0], self.passes[1] + 1, len(starting)))
        if self.push:
            some = np.flatnonzero(mine & (self.rng.uniform(size=n) < .01))
            pool.qvel[some, :2] += self.rng.uniform(-self.push, self.push, (len(some), 2))
        if self.help:
            self._steady(mine)
        rope = np.column_stack([np.ones(n), self.rope_x, np.zeros(n), np.full(n, AXIS_HEIGHT - self.sink),
                                np.full(n, RADIUS), t.angle, np.zeros(n)])
        rope[:, 6], passed = t.step(CONTROL_DT)
        pool.set_rope(np.arange(n), SHADOW, rope, REACH)
        pool.step(np.clip(pool.home + action, *pool.limits.T))
        near, _ = pool.read_rope()
        self.closest = np.minimum(self.closest, near)
        # A pass counts once the rope is behind the duck.
        self.pending |= passed
        over = self.pending & (t.angle > .7)
        self.pending &= ~over
        closest = self.closest.copy()
        clean = over & (closest > HIT)
        self.tried += over
        self.cleared += clean
        self.closest = np.where(over | (t.angle > .7) & (t.angle < 3.), REACH, self.closest)
        self.age += 1
        self.rest = np.where((self.age > self.begin + 5) & ~t.turning(), self.rest + 1, 0)
        turn, self.heading = turn_since(pool.qpos[:, 3:7], self.heading)
        self.turned += np.nan_to_num(turn)
        broken = ~np.isfinite(pool.qpos).all(1) | ~np.isfinite(pool.qvel).all(1)
        down = np.nan_to_num(world_down(pool.qpos[:, 3:7]))
        away = np.nan_to_num(np.linalg.norm(pool.qpos[:, :2], axis=1), nan=9.)
        fell = broken | (down[:, 2] > -.75) | (pool.extra[:, 8] > TOUCH) | (away > STRAY) | (np.abs(self.turned) > .8)
        tripped = over & ~clean & self.trip & ~fell
        rewards = self._rewards(action, down, over, clean, closest, mine)
        rewards["follow"] = self.follow * copying
        reward = np.nan_to_num(sum(rewards.values())) * CONTROL_DT - self.fall_cost * fell - .5 * self.fall_cost * tripped
        self.before, self.action = self.action, action.copy()
        ended = (self.rest >= SETTLE + REST) & ~fell & ~tripped
        self._judge(over, clean, closest, fell | tripped | ended, fell, ended, away)
        return reward, fell | tripped, ended, dict(rewards=rewards, tracked=self.recent)

    def _steady(self, mine):
        """Hold the duck upright and on its spot, more weakly the better it does.

        Without this it falls after the first skip or two and hardly ever gets to practise the next one.
        """
        qpos, qvel, hand = self.pool.qpos, self.pool.qvel, self.helped * mine * CONTROL_DT
        turn = rotation(qpos[:, 3:7])
        up, spin = turn[:, :, 2], np.einsum("nij,nj->ni", turn, qvel[:, 3:6])
        change = np.stack([150. * up[:, 1] - 15. * spin[:, 0], -150. * up[:, 0] - 15. * spin[:, 1],
                           -60. * self.turned - 10. * spin[:, 2]], 1) * hand[:, None]
        arm = np.zeros((self.count, 3))
        arm[:, 2] = qpos[:, 2]  # It turns about the feet.
        qvel[:, :3] += np.cross(change, arm)
        qvel[:, 3:6] += np.einsum("nji,nj->ni", turn, change)
        qvel[:, :2] -= (4. * qvel[:, :2] + 30. * qpos[:, :2]) * hand[:, None]

    def _judge(self, over, clean, closest, done, fell, ended, away):
        """Keep the score, and bring the rope up while most passes are cleared."""
        def note(name, group, value):
            if group.any():
                now, part = float(np.mean(value[group])), min(1., group.sum() / 1500)
                self.recent[name] = (1 - part) * self.recent.get(name, now) + part * now
        note("share_cleared", over, clean)
        note("gap_mm", over, closest * 1000)
        note("skips", done, self.cleared)
        note("whole", done, ended)
        note("fell", done, fell)
        note("away_cm", done, away * 100)
        note("turned_deg", done, np.degrees(np.abs(self.turned)))
        if self.sink and over.any() and self.recent["share_cleared"] > .8 and self.recent.get("whole", 0) > .5:
            self.sink = max(0., self.sink - 1.5e-7 * over.sum())
        if self.help and done.any():
            whole = self.recent["whole"]
            self.help *= 1 - 2e-4 * done.sum() if whole > .6 else 1 + 1e-5 * done.sum() if whole < .4 else 1
            self.help = min(self.help, 1.) if self.help > .01 else 0.
        self.recent["help"] = self.help
        self.recent["sink_mm"] = self.sink * 1000

    def _rewards(self, action, down, over, clean, closest, mine):
        pool, extra, t, k = self.pool, self.pool.extra, self.turner, self.tidiness
        joints = pool.qpos[:, 7:] - pool.home
        bell = lambda x, width: np.exp(-np.square(x / width))
        touching = extra[:, :2] > TOUCH
        self.air = np.where(touching.any(1), 0, self.air + CONTROL_DT)
        change = np.square(action - self.before).sum(1)
        limit, target = pool.limits, pool.home + action
        beyond = np.clip(limit[:, 0] - target, 0, 6).sum(1) + np.clip(target - limit[:, 1], 0, 6).sum(1)
        quiet = t.left == 0            # No more passes to come: stand still.
        away = pool.qpos[:, :2] - np.stack([self.rope_x, np.zeros(self.count)], 1)
        steady = bell(np.hypot(down[:, 0], down[:, 1]), .15)
        spinning, moving = np.square(pool.qvel[:, 3:6]).sum(1), np.square(pool.qvel[:, 6:]).sum(1)
        return dict(
            alive=np.full(self.count, .5),
            clear=(4. * clean + 3. * over * np.clip(closest / self.margin, -2, 1)) / CONTROL_DT,
            upright=1. * steady,
            place=self.stray * (.6 * bell(away[:, 0], .02) + .4 * bell(away[:, 1], .03)
                                - 60. * np.square(away).sum(1).clip(0, .01)),
            facing=.8 * bell(self.turned, .12) - 2. * np.abs(self.turned).clip(0, 1),
            drift=-1.5 * np.square(pool.qvel[:, :2]).sum(1).clip(0, 1),
            wobble=-.02 * spinning.clip(0, 80),
            sideways=-3. * np.square(down[:, 1]) - .5 * np.square(joints[:, [0, 1, 7, 8, 9, 10]]).sum(1),
            head=-.05 * np.square(joints[:, 5:7]).sum(1),
            landing=-.01 * k * np.clip(extra[:, :2] - 25, 0, 100).sum(1),
            smooth=-.03 * k * np.minimum(change, 40),
            limits=-.1 * k * beyond,
            power=-.015 * k * extra[:, 7],
            still=quiet * steady * (1. * touching.mean(1) + 1.5 * bell(np.sqrt(np.square(joints).sum(1)), .6)
                                    + 1. * bell(np.sqrt(spinning), 1.) - .003 * moving.clip(0, 300)),
        )
