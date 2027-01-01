"""The long jump task: run up to a gap in the floor, leap over it and run on.

The released running policy does the running. When the gap is close, the jump policy takes
over for 1.4 seconds and then gives back. It is told how far ahead the gap starts and
how wide it is, in inputs that running leaves at zero. The floor in training is
solid. The pay is for the part of the gap that no foot touches, so the policy can
learn from near misses. The gaps grow as it gets better.
"""

import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import torch

from mjlab_microduck.tasks.symmetry import _JOINT_PERM, _JOINT_SIGN

from ..running.evaluate import POLICY as RUNNING
from ..running.fastsim import CONTROL_DT
from ..running.policy import Actor
from ..running.task import RunningTask, yaw_of

DISTANCE, WIDTH = 55, 57  # Inputs of the policy: the body commands for forwards and up,
STEP = slice(51, 53)  # and the neck and head commands.
AHEAD, BEHIND = 1.2, -.6  # The distance is cut off here, in metres. Without a gap it is AHEAD.
WIDTH_SCALE = 5.
SPEED = 1.6
STOP = 75  # Policy steps that a stop lasts.
PATIENCE = round(5 / CONTROL_DT)  # Time to get across.
NOWHERE = 1e3
BANK, BANKED = 6000, ("command", "action", "before", "joint_velocity", "parameters", "encoder_offset", "crooked",
                      "late", "gyro", "down", "forward", "turning", "air", "landed")
LEAP = Path(__file__).with_name("leap.json")
# On random robots the found leap leaves the floor alone around this place, in metres ahead of
# where the trunk is at the touchdown it starts from. Touchdowns are about 11 cm apart.
LEAP_MIDDLE, HALF_STEP = .325, .056
# The jump policy takes over this far from the middle of the gap: at first just in time for the
# found leap, later about four steps earlier, so that it can still place its feet.
LATE = LEAP_MIDDLE + HALF_STEP
TAKEOVER = .8
SKILL = 72  # Policy steps that it stays in charge.
LATE_SKILL = 50
BEST_START = .335  # The found leap, once trained, did best from a touchdown this far from the middle of the gap.


def running_actor():
    """The released running policy, read back from its ONNX file."""
    values = {item.name: torch.from_numpy(numpy_helper.to_array(item).copy())
              for item in onnx.load(str(RUNNING)).graph.initializer}
    actor = Actor()
    actor.load_state_dict(values | dict(log_std=actor.log_std.data))
    return actor


def load_leap():
    """What ``search.py`` found to add to the running policy's joint targets, from a touchdown
    of the left foot and, mirrored, of the right foot. One row per policy step."""
    found = json.loads(LEAP.read_text())
    times, knots = np.array(found["times"]), np.array(found["changes"])
    steps = np.arange(round(times[-1] / CONTROL_DT)) * CONTROL_DT
    left = np.stack([np.interp(steps, times, column) for column in knots.T], 1)
    return np.stack([left, left[:, _JOINT_PERM] * np.array(_JOINT_SIGN)])


def gap_inputs(distance, width):
    """What the policy is told about a gap that starts ``distance`` metres ahead of the trunk."""
    return np.clip(distance, BEHIND, AHEAD), np.where(np.asarray(distance) < AHEAD, width * WIDTH_SCALE, 0.)


def step_inputs(middle):
    """Where the feet should fall, told as a wave with the length of a step: at every whole step
    before the place where the leap starts best, it is at its top. Zero once that place is reached."""
    before = (middle < TAKEOVER) & (middle > BEST_START - HALF_STEP)
    angle = np.where(before, (middle - BEST_START) * np.pi / HALF_STEP, 0.)  # HALF_STEP is half a wave.
    return np.sin(angle) * before, np.cos(angle) * before


def steering(heading, sideways):
    """The turn command that keeps the duck on the line across the gap."""
    return np.clip(2. * (-np.arctan(sideways / .8) - heading), -1., 1.)


class LongJumpTask(RunningTask):
    def __init__(self, count, *, widest=.10, seed=0, push=.1, tidiness=1., follow=0., fall_cost=1.5, shortcut=.85, takeover=TAKEOVER,
                 hard=0.):
        self.widest = self.narrowest = widest  # The widest gap at the moment. Never less than at the start.
        self.leap, self.leaping_foot, self.since = load_leap(), np.zeros(count, int), np.full(count, -1)
        self.landed = np.ones((count, 2), bool)
        self.hard = hard  # The share of robots with a weaker battery or less grip than the running task has.
        self.fall_cost, self.follow = fall_cost, follow  # The latter is pay for copying the found leap, while learning it.
        self.runner, self.seen = running_actor(), None
        self.takeover, self.skill = takeover, SKILL if takeover > LATE else LATE_SKILL
        self.charge, self.taken, self.waiting = np.zeros(count, int), np.zeros(count, bool), np.zeros(count, bool)
        self.placed, self.placement = np.zeros(count, bool), np.zeros(count)
        n = count
        self.edge, self.width = np.full(n, NOWHERE), np.zeros(n)
        self.misjudged, self.fouled = np.zeros(n), np.zeros(n, bool)
        # The longest stretch that no foot touched, inside the gap and around it, and the furthest touch so far.
        self.stretch, self.around, self.furthest = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros(n)
        self.waited, self.stopped = np.zeros(n, int), np.zeros(n, int)
        self.recent = {}
        # Running robots are remembered, and most attempts start from one of them, close to the gap.
        self.shortcut, self.bank, self.remembered = shortcut, None, 0
        self.shortened, self.jumped, self.done = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, int)
        super().__init__(count, top_speed=SPEED, seed=seed, push=push, tidiness=tidiness)

    def restart(self, ids):
        super().restart(ids)
        if not len(ids):
            return
        qpos, rng, n = self.pool.qpos[ids], self.rng, len(ids)
        yaw = rng.uniform(-.15, .15, n)
        # The running task starts in any direction. Here the gap is along x.
        before = yaw_of(qpos[:, 3:7])
        c, s = np.cos((yaw - before) / 2), np.sin((yaw - before) / 2)
        w, x, y, z = qpos[:, 3:7].T
        qpos[:, 3:7] = np.stack([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w], 1)
        for column, low, high in ((1, 6.4, 6.9), (3, .35, .55)):  # Volts and the grip of the feet.
            hard = rng.uniform(size=n) < self.hard
            self.parameters[ids[hard], column] = rng.uniform(low, high, hard.sum())
        self.pool.reset(ids, qpos, self.pool.qvel[ids], self.parameters[ids])
        self.next_command[ids] = np.iinfo(int).max
        self.stopped[ids] = rng.integers(1, 30, n)
        self.since[ids], self.landed[ids], self.charge[ids] = -1, True, 0
        self._no_gap(ids)
        self.shortened[ids], self.jumped[ids], self.done[ids] = False, False, 0
        if self.remembered >= 1000:
            self._recall(ids[rng.uniform(size=n) < self.shortcut])

    def _remember_running(self):
        """Put some of the robots that are running freely in the bank."""
        ids = np.flatnonzero((self.charge == 0) & (self.width > 0) & ~self.taken & ~self.shortened & (self.age > 60)
                             & (self.forward > .8) & (self.rng.uniform(size=self.count) < .05))
        now = dict(qpos=self.pool.qpos, qvel=self.pool.qvel, **{name: getattr(self, name) for name in BANKED})
        if self.bank is None:
            self.bank = {name: np.zeros((BANK, *value.shape[1:]), value.dtype) for name, value in now.items()}
        places = (self.remembered + np.arange(len(ids))) % BANK
        for name, value in now.items():
            self.bank[name][places] = value[ids]
        self.remembered += len(ids)

    def _recall(self, ids):
        """Start robots ``ids`` in the middle of a run, one or two steps before the jump policy takes over."""
        if not len(ids):
            return
        rng = self.rng
        chosen = rng.integers(0, min(self.remembered, BANK), len(ids))
        qpos = self.bank["qpos"][chosen]
        qpos[:, 0] = 0
        for name in BANKED:
            getattr(self, name)[ids] = self.bank[name][chosen]
        targets = np.clip(self.pool.home + self.action[ids], *self.pool.limits.T)
        self.pool.reset(ids, qpos, self.bank["qvel"][chosen], self.parameters[ids], targets)
        self.request[ids, 0], self.stopped[ids], self.age[ids] = SPEED, 0, 0
        self._new_gap(ids)
        self.edge[ids] = self.takeover - self.width[ids] / 2 + rng.uniform(.1, .2, len(ids))
        self.shortened[ids] = True

    def example(self):
        """What the found leap adds to the running policy's action now, or nothing. It starts at
        the first touchdown after the takeover."""
        on = self.since >= 0
        return self.leap[self.leaping_foot, np.maximum(self.since, 0)] * on[:, None]

    def _follow_example(self):
        self.since += self.since >= 0
        self.since[self.since >= self.leap.shape[1]] = -1
        landed = self.pool.extra[:, :2] > .5
        new = landed & ~self.landed
        self.landed = landed
        middle = self.distance() + self.width / 2
        placing = new.any(1) & self.in_charge() & ~self.placed & (np.abs(middle - BEST_START) < HALF_STEP)
        self.placed |= placing
        self.placement = placing * np.exp(-np.square((middle - BEST_START) / .025))
        start = self.in_charge() & self.waiting & new.any(1)
        self.since[start], self.leaping_foot[start], self.waiting[start] = 0, new[start].argmax(1), False

    def in_charge(self):
        """Which robots the jump policy moves now; the running policy moves the others."""
        return self.charge > 0

    def _take_over(self):
        self.charge = np.maximum(self.charge - 1, 0)
        near = (self.width > 0) & ~self.taken & (self.charge == 0) & (self.distance() + self.width / 2 < self.takeover)
        self.charge[near], self.taken[near], self.waiting[near] = self.skill, True, True

    def _no_gap(self, ids):
        self.edge[ids], self.width[ids], self.waited[ids] = NOWHERE, 0, 0

    def _new_gap(self, ids):
        rng, n = self.rng, len(ids)
        self.edge[ids] = self.pool.qpos[ids, 0] + rng.uniform(1., 1.6, n)
        self.width[ids] = self.widest * np.where(rng.uniform(size=n) < .5, rng.uniform(.9, 1., n),
                                                 rng.uniform(.5, .9, n))
        self.misjudged[ids] = rng.uniform(-.015, .015, n)
        self.fouled[ids], self.waited[ids], self.taken[ids] = False, 0, False
        self.placed[ids] = False
        self.stretch[ids], self.around[ids], self.furthest[ids] = 0, 0, 1e9

    def _measure(self):
        """Return the longest untouched stretch so far, inside the gap and up to 12 cm around it, in metres."""
        first, last = self.pool.extra[:, 10], self.pool.extra[:, 11]
        touched = first < 1e8
        for stretch, margin in ((self.stretch, 0.), (self.around, .12)):
            near, far = self.edge - margin, self.edge + self.width + margin
            low, high = stretch.T.copy()
            # A foot that comes down later, further back, makes the stretch shorter.
            high = np.where(touched & (first < high), np.maximum(low, first), high)
            start, end = np.clip(self.furthest, near, far), np.clip(first, near, far)
            longer = touched & (end - start > high - low)
            stretch[:, 0], stretch[:, 1] = np.where(longer, start, low), np.where(longer, end, high)
        self.furthest = np.where(touched, np.where(self.furthest > 1e8, last, np.maximum(self.furthest, last)),
                                 self.furthest)
        return self.stretch[:, 1] - self.stretch[:, 0], self.around[:, 1] - self.around[:, 0]

    def distance(self):
        return self.edge - self.pool.qpos[:, 0]

    def observe(self):
        actor, critic = super().observe()
        distance, n = self.distance(), self.count
        seen = distance + self.misjudged + self.rng.uniform(-.01, .01, n)
        actor[:, DISTANCE], actor[:, WIDTH] = gap_inputs(seen, self.width)
        actor[:, STEP] = np.stack(step_inputs(seen + self.width / 2), 1)
        exact, width = gap_inputs(distance, self.width)
        # Also in fine steps around the gap, where every centimetre counts.
        near = np.clip(np.stack([distance, distance + self.width], 1) * 5, -2, 2)
        critic = np.column_stack([critic, exact, width, near, self.fouled, self.stopped > 0,
                                  self.waited / PATIENCE, self.pool.extra[:, 9] * 20,
                                  self.charge / self.skill, self.taken, self.since / 30, self.waiting, self.placed,
                                  self.landed,
                                  *(5 * (item - self.edge[:, None] * (item > 0)) for item in (self.stretch, self.around))])
        self.seen = actor
        return actor, critic.astype(np.float32)

    def step(self, action):
        self.stopped = np.maximum(self.stopped - 1, 0)
        going = self.stopped == 0
        self._new_gap(np.flatnonzero(going & (self.width == 0)))
        self.pool.set_gaps(np.stack([self.edge, self.edge + self.width], 1))
        self.request[:, 0] = SPEED * going
        self.request[:, 2] = steering(yaw_of(self.pool.qpos[:, 3:7]), self.pool.qpos[:, 1]) * going
        with torch.no_grad():
            running = self.runner(torch.from_numpy(self.seen)).numpy()
        example = running + self.example()
        copying = self.in_charge() * np.exp(-np.square(action - example).sum(1) / 2.)
        reward, fell, ended, info = super().step(np.where(self.in_charge()[:, None], action, running))
        # What matters is the jump, so running well counts for less than in the running task.
        reward = .2 * (reward + 6. * fell) - self.fall_cost * fell + self.follow * copying * CONTROL_DT
        self.waited += self.width > 0
        self._follow_example()
        self.fouled |= self.pool.extra[:, 9] > 0
        across = (self.width > 0) & (self.distance() + self.width < -.3) & ~fell
        clean = across & ~self.fouled
        inside, self.leapt = self._measure()
        # Paid on the far side: for the length of the leap beyond a running step, for the part of the gap
        # that was left untouched, and for all of it.
        info["rewards"]["far"] = 50. * np.maximum(self.leapt - .08, 0) * across / CONTROL_DT
        info["rewards"]["gap"] = 40. * inside * across / CONTROL_DT
        info["rewards"]["across"] = (2. + 20. * self.width) * clean / CONTROL_DT
        # Paid at the last touchdown before the leap: for a foot in the right place.
        info["rewards"]["placing"] = 5. * self.placement / CONTROL_DT
        reward += sum(info["rewards"][name] for name in ("placing", "far", "gap", "across")) * CONTROL_DT
        stuck = self.waited > PATIENCE
        reward -= self.fall_cost * (stuck & ~fell)
        self._judge(across | ((fell | stuck) & (self.width > 0)), clean)
        self._no_gap(np.flatnonzero(across))
        self._take_over()
        self._remember_running()
        # A shortened attempt is over once the running policy has had the duck back for a while.
        self.jumped |= across
        self.done += self.shortened & self.jumped & (self.charge == 0)
        ended |= (self.done > 25) & ~fell
        stop = across & (self.rng.uniform(size=self.count) < .15)
        self.stopped[stop] = STOP
        info["tracked"] = info["tracked"] | self.recent | dict(widest=self.widest)
        return reward, fell | stuck, ended & ~stuck, info

    def _judge(self, over, clean):
        """Keep the score, and widen the gaps while two of three of the widest are cleared."""
        if over.any():
            now, part = float(self.leapt[over].mean()), min(1., over.sum() / 1000)
            self.recent["length"] = (1 - part) * self.recent.get("length", now) + part * now
        for name, group in dict(cleared=over, cleared_widest=over & (self.width > .9 * self.widest)).items():
            if group.any():
                now, part = float(clean[group].mean()), min(1., group.sum() / 1000)
                self.recent[name] = (1 - part) * self.recent.get(name, now) + part * now
        widest = over & (self.width > .9 * self.widest)
        self.widest += 5e-5 * (clean & widest).sum() - 1e-4 * (~clean & widest).sum()
        self.widest = max(self.widest, self.narrowest)

    def _rewards(self, action, velocity, down):
        rewards = super()._rewards(action, velocity, down)
        # A leap is allowed to be rough.
        distance = self.distance()
        leaping = (self.width > 0) & (distance < .3) & (distance + self.width > -.15)
        for name in ("smooth", "landing", "power", "limits", "wobble", "upright", "head"):
            rewards[name] = rewards[name] * np.where(leaping, .3, 1.)
        return rewards
