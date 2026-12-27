"""Drive the kart: follow a line, slow down for corners, and change lanes to overtake.

The track has two lanes, each with its own colour of tape in the middle. The duck stays on the home lane until a slower
kart is in the way, passes it on the other lane, and looks over its shoulder. When the other kart no longer
hides the home lane next to it, it changes back.

The duck has no speedometer. It knows how it presses the pedals, how fast it turns (its gyro) and what its camera sees.
Positions are in m, in a frame that starts at the kart's first position. Numpy only, because this runs on the robot.
"""

from collections import deque
from dataclasses import dataclass, field
import math

import numpy as np

from .track import LANE_GAP, PLATE_REAR, follow_line

HALF_TRACK, REAR_AXLE = .0682, -.055


@dataclass
class DriverCfg:
    # Steady speed of a wheel against how far the foot is told to push, measured in the simulator.
    pedal: tuple = (.27, .40, .50, .60, .70, .80, .90, 1.)
    speed: tuple = (0., .10, .25, .38, .51, .60, .70, .74)
    pace: float = 1.               # fraction of full speed
    corner: float = .55            # sideways acceleration allowed, m/s^2
    settle: float = .28            # s until the kart follows a change of the pedals
    look: tuple = (.20, .28)       # look ahead this far, plus this many seconds
    spread: float = 2.5            # the faster wheel drags the slower one along, so ask for this much more difference
    turn_gain: float = .8
    turn_memory: float = 1.5
    lost: float = 1.2              # s without the line before stopping
    pass_range: float = .75        # change lanes when a slower kart is this close
    glance_every: float = 1.4      # s between looks over the shoulder while passing
    glance_time: float = .55
    glance_yaw: float = 1.2
    glance_pitch: float = .5       # and down, to see the floor right beside the kart
    room: tuple = (-.03, .30)      # the home lane beside the kart must be free from here to here,
    looks: int = 3                 # in this many looks in a row
    forget: float = 6.             # s after last seeing the other kart


@dataclass
class Command:
    left: float = 0.               # pedals, 0 to 1
    right: float = 0.
    head_yaw: float = 0.
    head_pitch: float = 0.
    mode: str = "stop"


def _turn(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, s], [-s, c]])


def outside(points, pose):
    """From the kart's frame to the fixed one."""
    return np.asarray(points) @ _turn(pose[2]) + pose[:2]


def inside(points, pose):
    return (np.asarray(points) - pose[:2]) @ _turn(pose[2]).T


class Lane:
    """What is known of one line: its points in driving order, in the fixed frame."""

    def __init__(self):
        self.path, self.seen = np.empty((0, 2)), -math.inf

    def add(self, taken, points, pose, heading):
        """Floor points of this colour, seen from `pose`. `heading` is the way the track runs, if known."""
        start, heading = None, 0. if heading is None else heading - pose[2]
        if len(points) and len(self.path) > 3 and taken - self.seen < .6:
            # Where the remembered line enters the picture.
            old = inside(self.path, pose)
            gaps = np.linalg.norm(old[:, None] - np.asarray(points)[None], axis=2).min(axis=1)
            fits = np.flatnonzero((gaps < .10) & (old[:, 0] > 0.))
            i = fits[0] if len(fits) else len(old) - 1
            start, step = old[i], old[min(i + 1, len(old) - 1)] - old[max(i - 1, 0)]
            heading = math.atan2(step[1], step[0])
        row = follow_line(points, start, (math.cos(heading), math.sin(heading)))
        if len(row) < 4:
            return
        row, old = outside(row, pose), self.path
        before = after = row[:0]
        if len(old):
            # Keep what is remembered nearer than the picture, and beyond it when something hides the line.
            first, end = np.linalg.norm(old - row[0], axis=1), np.linalg.norm(old - row[-1], axis=1)
            i, k = int(np.argmin(first)), int(np.argmin(end))
            if first[i] < .15:
                before = old[:i]
                if len(before) and np.linalg.norm(before[-1] - row[0]) < .02:
                    before = before[:-1]
            if end[k] < .15 and k >= i:
                after = old[k + 1:] + (row[-1] - old[k])
        self.path, self.seen = np.concatenate([before, row, after])[:45], taken

    def trim(self, pose):
        """Forget the line behind the rear axle."""
        if len(self.path) > 2:
            away = np.linalg.norm(inside(self.path[:20], pose) - (REAR_AXLE, 0.), axis=1)
            self.path = self.path[max(int(np.argmin(away)) - 1, 0):]

    def ready(self, now):
        return len(self.path) >= 6 and now - self.seen < .4

    def place(self, points, pose):
        """(distances along the line from the kart, distances left of the line) of points in the fixed frame."""
        step = np.gradient(self.path, axis=0)
        step /= np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-6)
        length = np.concatenate([[0.], np.cumsum(np.linalg.norm(np.diff(self.path, axis=0), axis=1))])
        here = self.path[:20] - pose[:2]
        k = int(np.argmin(np.linalg.norm(here, axis=1)))
        way = step[k]
        near = np.argmin(np.linalg.norm(np.asarray(points)[:, None] - self.path[None], axis=2), axis=1)
        away, step = points - self.path[near], step[near]
        along = length[near] - length[k] + (away * step).sum(axis=1) + float(here[k] @ way)
        return along, step[:, 0] * away[:, 1] - step[:, 1] * away[:, 0]


@dataclass
class Driver:
    cfg: DriverCfg = field(default_factory=DriverCfg)

    def __post_init__(self):
        self.pose, self.speed, self.time, self.yaw_rate = np.zeros(3), 0., None, 0.
        self.history = deque(maxlen=60)
        self.lanes, self.lane = (Lane(), Lane()), 0
        self.changed = self.lost_at = None
        # Last look over the shoulder, when each stretch of the home lane was last seen free, and free looks in a row.
        self.free = np.full(12, -math.inf)
        self.glanced, self.clear, self.judged = -math.inf, 0, True
        self.windup, self.wheels, self.heading = 0., np.zeros(2), None
        # The nearest kart ahead: how far, how fast, when it was last seen, and whether it is in this lane.
        self.gap, self.gap_speed, self.gap_seen, self.in_way = None, 0., -math.inf, False

    def feel(self, now, yaw_rate):
        """Every control step: the gyro. Moves the estimated pose on."""
        dt = 0. if self.time is None else min(now - self.time, .1)
        self.time, self.yaw_rate = now, yaw_rate
        self.speed += (.93 * self.wheels.mean() - self.speed) * dt / self.cfg.settle
        middle = self.pose[2] + yaw_rate * dt / 2
        self.pose = self.pose + np.array([self.speed * math.cos(middle), self.speed * math.sin(middle), yaw_rate]) * dt
        self.history.append((now, self.pose.copy()))
        if self.gap is not None:
            self.gap += (self.gap_speed - self.speed) * dt

    def see(self, taken, lines, karts):
        """A camera image: floor points of both lines and karts ahead, all seen from where the kart was at `taken`."""
        if not self.history:
            return
        pose = min(self.history, key=lambda item: abs(item[0] - taken))[1]
        for lane, points in zip(self.lanes, lines):
            lane.add(taken, points, pose, self.heading)
        here = self.lanes[self.lane]
        if self.lane and len(here.path) > 3 and len(lines[0]):
            along, left = here.place(outside(lines[0], pose), pose)
            seen, _ = np.histogram(along[np.abs(left - LANE_GAP) < .08], len(self.free), self.cfg.room)
            self.free[seen > 0] = taken
        if not len(karts) or len(here.path) < 4:
            return
        along, left = here.place(outside(min(karts, key=np.linalg.norm)[None], pose), self.pose)
        along, left = float(along[0]) - PLATE_REAR, float(left[0])
        self.in_way = abs(left) < .15
        if self.gap is None or taken - self.gap_seen > .6:
            self.gap, self.gap_speed = along, self.speed
        else:
            error, since = along - self.gap, np.clip(taken - self.gap_seen, .05, .5)
            self.gap += .4 * error
            self.gap_speed = float(np.clip(self.gap_speed + .2 * error / since, 0., self.cfg.speed[-1]))
        self.gap_seen = taken

    def _race(self, now):
        """Change lanes for a slower kart. Returns the speed that keeps clear of it."""
        cfg, limit = self.cfg, math.inf
        unseen = now - self.gap_seen
        if not self.judged and now - self.glanced > cfg.glance_time + .3:
            self.judged, self.clear = True, self.clear + 1 if self.free.min() > self.glanced else 0
        if unseen > cfg.forget:
            self.gap = None
        other = self.lanes[1 - self.lane]
        settled = self.changed is None or now - self.changed > 1.5
        if self.gap is not None and self.in_way and unseen < .6:
            slow = self.gap_speed < .93 * cfg.pace * cfg.speed[-1]
            if settled and slow and self.gap < cfg.pass_range and other.ready(now):
                self.lane, self.changed, self.in_way, self.clear = 1 - self.lane, now, False, 0
            elif self.gap < .45:
                limit = .85 * self.gap_speed
        elif self.lane and settled and unseen > .6 and self.clear >= cfg.looks and other.ready(now):
            self.lane, self.changed, self.gap = 0, now, None
        return limit

    def act(self, now):
        """Every control step: what to do with the feet and the head."""
        cfg = self.cfg
        for lane in self.lanes:
            lane.trim(self.pose)
        limit = self._race(now)
        lane = self.lanes[self.lane]
        lost = cfg.lost + (1.3 if self.lane else 0.)       # it doesn't see the line while it looks over its shoulder
        if now - lane.seen > lost or len(lane.path) < 3:
            alongside = self.lane and self.clear < cfg.looks
            if self.lanes[1 - self.lane].ready(now) and not alongside:
                self.lane, self.changed = 1 - self.lane, now
                lane = self.lanes[self.lane]
            else:                  # stop, forget and look around
                self.wheels[:] = 0.
                self.windup = 0.
                if now - lane.seen > lost:
                    lane.path = lane.path[:0]
                self.lost_at = now if self.lost_at is None else self.lost_at
                return Command(head_yaw=1.1 * math.sin(1.5 * (now - self.lost_at)), mode="looking for the line")
        self.lost_at = None
        path = inside(lane.path, self.pose)
        step = np.gradient(path, axis=0)
        step /= np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-6)
        self.heading = self.pose[2] + math.atan2(step[0][1], step[0][0])
        from_axle = path - (REAR_AXLE, 0.)
        reach = cfg.look[0] - REAR_AXLE + cfg.look[1] * self.speed
        if self.changed is not None and now - self.changed < 1.:
            reach += .12           # change lanes gently
        short = reach - np.linalg.norm(from_axle[-1])
        if short > 0:              # carry straight on from what is known
            way = step[-3:].mean(axis=0)
            from_axle = np.concatenate([from_axle, from_axle[-1] + np.outer(np.arange(.05, short + .1, .05), way)])
        distance = np.linalg.norm(from_axle, axis=1)
        ahead = np.flatnonzero((distance >= reach) & (from_axle[:, 0] > 0))
        x, y = from_axle[ahead[0] if len(ahead) else -1]
        kappa = float(np.clip(2 * y / max(x * x + y * y, .01), -5., 5.))
        # The sharpest part of the line in view sets the speed.
        bend = abs(kappa)
        if len(path) >= 9:
            a, b, c = path[:-8], path[4:-4], path[8:]
            area = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
            sides = np.linalg.norm(b - a, axis=1) * np.linalg.norm(c - b, axis=1) * np.linalg.norm(c - a, axis=1)
            bend = max(bend, float(np.max(np.abs(2 * area / np.maximum(sides, 1e-6)))))
        speed = min(limit, cfg.speed[-1] * cfg.pace, cfg.pace * math.sqrt(cfg.corner / max(bend, .1)),
                    .97 * cfg.speed[-1] / (1 + bend * HALF_TRACK))
        turn = max(self.speed, .1) * kappa
        error = turn - self.yaw_rate
        self.windup = float(np.clip(self.windup + error * cfg.turn_memory * .02, -1., 1.))
        half = cfg.spread * HALF_TRACK * (turn + cfg.turn_gain * error + self.windup)
        self.wheels = np.clip([speed - half, speed + half], 0., cfg.speed[-1])
        left, right = np.interp(self.wheels, cfg.speed, cfg.pedal)
        gaze = path[min(len(path) - 1, 12)]
        yaw, pitch, mode = np.clip(.8 * math.atan2(gaze[1], gaze[0] + .05), -.6, .6), 0., "following the line"
        if self.lane:
            mode = "passing"
            # Only when it should be past the other kart, and knows enough of its own lane to drive on without looking.
            due = min(now - self.changed, now - self.glanced) > cfg.glance_every and now - self.gap_seen > .6
            if due and (self.gap is None or self.gap < 0.) and lane.ready(now) and len(lane.path) >= 12:
                self.glanced, self.judged = now, False
            if now - self.glanced < cfg.glance_time:
                yaw, pitch, mode = cfg.glance_yaw, cfg.glance_pitch, "looking over its shoulder"
        return Command(float(left), float(right), float(yaw), float(pitch), mode)
