"""The balance beam task: walk along a narrow raised beam without stepping off.

Built on the running task: same senses, same motors, same differences between robots.
The beam starts wide and gets narrower while nearly all ducks stay on it.

A duck can't feel where the beam is. So a small program outside the policy tells it
how far it is off the middle of the beam and how far it is turned away from it
(``steering``), where the sideways and turning commands normally sit. With Hiwonder's
walking policy those two numbers already steer the duck back, which is where the
training starts from.
"""

import mujoco
import numpy as np

from ..running.fastsim import CONTROL_DT, RobotPool
from ..running.task import COMMAND_FILTER, HEAD, RunningTask, world_down, yaw_of

HEIGHT = .04       # Top of the beam above the floor, metres.
WIDEST = .16       # A beam that both feet fit on with room to spare.
TOP_SPEED, SLOWEST = .2, .08
SIDE_GAIN, TURN_GAIN = 3., 2.  # From metres off the middle and radians off course to commands.
SIDE_LIMIT, TURN_LIMIT = .3, 1.
TOUCH = .5         # Newtons on the floor beside the beam that count as stepping off.
LATEST = 6         # The beam measurement may be this many control steps old.
ROUGHEST = 2.5     # And this many times as far off as a good one.
EPISODE = round(12 / CONTROL_DT)
# Left leg (hip yaw, roll and pitch, knee, ankle) that puts the foot this far from the middle, metres.
STANCES = {.025: (-.01, -.26, -.31, .14, .45), .03: (-.01, -.20, -.32, .11, .44),
           .035: (-.01, -.15, -.34, .08, .42), .0425: (-.0107, -.074, -.387, 0., .387)}


def add_beam(spec, *, width=WIDEST, length=8., start=-.5, name="beam"):
    """Put a beam along x in the scene. The duck's home position is on it."""
    return spec.worldbody.add_geom(
        name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[length / 2, width / 2, HEIGHT / 2],
        pos=[start + length / 2, 0, HEIGHT / 2], friction=[1, .005, .0001], contype=1, conaffinity=1,
        rgba=[.72, .52, .32, 1])


def steering(offset, heading):
    """What the policy is told when it is ``offset`` metres left of the middle and turned ``heading`` radians left."""
    return (np.clip(-SIDE_GAIN * np.asarray(offset), -SIDE_LIMIT, SIDE_LIMIT),
            np.clip(-TURN_GAIN * np.asarray(heading), -TURN_LIMIT, TURN_LIMIT))


def stance(home, width):
    """Joint angles for standing with the feet as far apart as a beam of this width allows."""
    apart = np.atleast_1d(np.clip(np.asarray(width, float) / 2 - .005, .025, .0425))
    leg = np.stack([np.interp(apart, list(STANCES), angles) for angles in zip(*STANCES.values())], 1)
    joints = np.tile(home, (len(apart), 1))
    joints[:, :5], joints[:, 9:] = leg, -leg
    return joints


class BeamTask(RunningTask):
    """``width`` is the narrowest beam it practises on, in metres. It shrinks to ``narrowest``
    while at least ``pass_mark`` of the attempts stay on. Every
    robot's beam is up to ``spread`` wider. ``lane`` is how far from the middle of the beam a foot may
    stand for free. It does not depend on the width, so that the duck learns to set its feet closer
    together while a wide beam still forgives mistakes.
    """

    def __init__(self, count, *, width=WIDEST, narrowest=.04, spread=.01, pass_mark=.85, shrink=6e-6,
                 lane=.03, lane_cost=30., top_speed=TOP_SPEED, **settings):
        self.width, self.narrowest, self.spread, self.pass_mark, self.shrink = width, narrowest, spread, pass_mark, shrink
        self.lane, self.lane_cost = lane, lane_cost
        self.widths = np.full(count, width)
        self.side_bias, self.turn_bias = np.zeros(count), np.zeros(count)
        self.delay, self.rough = np.zeros(count, int), np.ones(count)
        self.places = np.zeros((LATEST + 1, count, 2))  # Offset and heading, the newest first.
        self.recent, self.told = {}, np.zeros((count, 2))
        super().__init__(count, top_speed=top_speed, **settings)

    def make_pool(self, count):
        pool = RobotPool(count, change=add_beam)
        pool.watch_below("ground")
        return pool

    def restart(self, ids):
        rng, n, pool = self.rng, len(ids), self.pool
        if not n:
            return
        super().restart(ids)
        u = rng.uniform
        self.parameters[ids, 3] = u(.4, 1.4, n)  # Grip of the feet, down to a slippery beam.
        qpos = pool.qpos[ids].copy()
        qpos[:, 0], qpos[:, 1], qpos[:, 2] = 0, u(-.008, .008, n), qpos[:, 2] + HEIGHT
        yaw, roll, pitch = u(-.06, .06, n), u(-.03, .03, n), u(-.03, .03, n)
        c, s = np.cos(yaw / 2), np.sin(yaw / 2)
        qpos[:, 3:7] = np.stack([c, c * roll / 2 - s * pitch / 2, s * roll / 2 + c * pitch / 2, s], 1)
        qpos[:, 3:7] /= np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
        self.widths[ids] = self.width + u(0, self.spread, n)
        qpos[:, 7:] = stance(pool.home, self.widths[ids]) + u(-.04, .04, (n, 14))
        size = np.tile(pool.model.geom("beam").size, (n, 1))
        size[:, 1] = self.widths[ids] / 2
        pool.set_box(ids, "beam", size)
        pool.reset(ids, qpos, np.zeros((n, 20)), self.parameters[ids])
        self.down[ids] = world_down(qpos[:, 3:7])
        # Whatever measures the beam is late, and a little off, the same way for a whole attempt.
        self.delay[ids] = rng.integers(0, LATEST + 1, n)
        self.rough[ids] = u(1, ROUGHEST, n)
        self.places[:, ids] = np.stack([qpos[:, 1], yaw], 1)
        self.next_command[ids] = rng.integers(10, 75, n)  # It first stands still for a moment.
        self.told[ids] = 0
        self.side_bias[ids], self.turn_bias[ids] = u(-.003, .003, n), u(-.02, .02, n)

    def _new_commands(self, ids):
        rng, n = self.rng, len(ids)
        speed = rng.uniform(SLOWEST, self.top_speed, n)
        stop = (rng.uniform(size=n) < .25) & (self.request[ids, 0] > 0)
        self.request[ids] = np.column_stack([speed, np.zeros(n), np.zeros(n)]) * ~stop[:, None]
        self.next_command[ids] = self.age[ids] + np.where(stop, rng.integers(75, 175, n), rng.integers(120, 300, n))

    def _place(self):
        return np.nan_to_num(self.pool.qpos[:, 1]), yaw_of(np.nan_to_num(self.pool.qpos[:, 3:7]))

    def observe(self):
        actor, critic = super().observe()
        n, rng = self.count, self.rng
        offset, heading = self._place()
        self.places[1:] = self.places[:-1].copy()
        self.places[0] = np.stack([offset, heading], 1)
        seen = self.places[self.delay, np.arange(n)]
        side, turn = steering(seen[:, 0] + self.rough * (self.side_bias + rng.uniform(-.004, .004, n)),
                              seen[:, 1] + self.rough * (self.turn_bias + rng.uniform(-.03, .03, n)))
        self.told += COMMAND_FILTER * (np.column_stack([side, turn]) - self.told)
        actor[:, 49:51] = self.told
        extra = self.pool.extra
        more = np.column_stack([offset * 30, heading * 3, (self.widths - .1) * 20, extra[:, 13:15] * 20,
                                self.side_bias * 100, self.turn_bias * 10])
        return actor, np.concatenate([critic, more], 1).astype(np.float32)

    def step(self, action):
        pool = self.pool
        self.age += 1
        push = np.flatnonzero(self.age >= self.next_push)
        if len(push) and self.push:
            pool.qvel[push, :2] += self.rng.uniform(-self.push, self.push, (len(push), 2))
            self.next_push[push] = self.age[push] + self.rng.integers(100, 300, len(push))
        pool.step(np.clip(pool.home + action, *pool.limits.T))
        velocity = self._body_velocity()
        broken = ~np.isfinite(pool.qpos).all(1) | ~np.isfinite(pool.qvel).all(1)
        down = world_down(np.nan_to_num(pool.qpos[:, 3:7]))
        off = pool.extra[:, 12] > TOUCH
        fell = broken | off | (down[:, 2] > -.45) | (pool.qpos[:, 2] < HEIGHT + .06)
        rewards = self._rewards(action, velocity, down)
        reward = np.nan_to_num(sum(rewards.values())) * CONTROL_DT - 6. * fell
        self.before, self.action = self.action, action.copy()
        ended = (self.age >= EPISODE) & ~fell
        due = np.flatnonzero(self.age >= self.next_command)
        if len(due):
            self._new_commands(due)
        self.command += COMMAND_FILTER * (self.request - self.command)
        self._remember(fell, ended)
        return reward, fell, ended, dict(rewards=rewards, velocity=velocity, fell=fell, tracked=self.recent)

    def _remember(self, fell, ended):
        """Keep running averages, and make the beam narrower once nearly all attempts stay on."""
        placed = (self.pool.extra[:, :2] > .5) & (self.request[:, :1] > 0)
        if placed.any():
            now = float(np.abs(self.pool.extra[:, 13:15])[placed].mean() * 1000)
            self.recent["foot_mm"] = .99 * self.recent.get("foot_mm", now) + .01 * now
        over = fell | ended
        if not over.any():
            return
        # Attempts that had hardly begun when training started say little.
        now, part = float(ended[over].mean()), min(1., over.sum() / 400)
        self.recent["stayed_on"] = (1 - part) * self.recent.get("stayed_on", .5) + part * now
        if self.recent["stayed_on"] > self.pass_mark:
            self.width = max(self.narrowest, self.width - self.shrink * over.sum())
        self.recent["width_mm"] = self.width * 1000
        moving = self.request[:, 0] > 0
        self.recent["walked"] = float(self.forward[moving].mean()) if moving.any() else 0.
        self.recent["off_middle_mm"] = float(np.abs(self._place()[0]).mean() * 1000)

    def _rewards(self, action, velocity, down):
        pool, extra = self.pool, self.pool.extra
        want = self.command[:, 0]
        moving = self.request[:, 0] > 0
        offset, heading = self._place()
        smooth = CONTROL_DT / .3
        # Speed along the beam, not along the nose: walking off at an angle earns nothing.
        self.forward += smooth * (np.nan_to_num(pool.qvel[:, 0]) - self.forward)
        touching = extra[:, :2] > .5
        self.air = np.where(touching, 0, self.air + CONTROL_DT)
        joints = pool.qpos[:, 7:] - pool.home
        bell = lambda x, width: np.exp(-np.square(x / width))
        change = np.square(action - self.before).sum(1)
        limit, k = pool.limits, self.tidiness
        target = pool.home + action
        beyond = np.clip(limit[:, 0] - target, 0, 6).sum(1) + np.clip(target - limit[:, 1], 0, 6).sum(1)
        # Without this the feet stay as far apart as in a normal walk, and balance on their inner edges.
        beside = np.clip(np.abs(extra[:, 13:15]) - self.lane, 0, .04)
        return dict(
            alive=np.full(self.count, 1.),
            speed=2. * bell(self.forward - want, .06),
            progress=2. * np.clip(self.forward / np.maximum(want, SLOWEST), -1, 1) * moving,
            middle=1.5 * bell(offset, .012),
            course=1. * bell(heading, .12),
            upright=.75 * bell(np.hypot(down[:, 0], down[:, 1]), .25),
            lane=-self.lane_cost * (beside * touching).sum(1),
            smooth=-.03 * k * np.minimum(change, 30),
            limits=-.1 * k * beyond,
            wobble=-.02 * np.square(pool.qvel[:, 3:5]).sum(1).clip(0, 60),
            head=-.3 * k * np.square(joints[:, HEAD]).sum(1),
            slip=-.3 * (np.square(extra[:, 4:6]) * touching).sum(1).clip(0, 4),
            landing=-.01 * np.clip(extra[:, :2] - 25, 0, 100).sum(1),
            power=-.02 * k * extra[:, 7],
            touching=-.5 * np.minimum(extra[:, 6], 2),
            still=~moving * (-.5 * (~touching).sum(1) - .003 * np.square(pool.qvel[:, 6:]).sum(1).clip(0, 300)),
        )
