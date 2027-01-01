"""Drive the kart: follow a line, slow down for corners, and change lanes to overtake.

The track has two lanes, each with its own colour of tape in the middle. The duck stays on the home lane until a slower
kart is in the way, passes it on the other lane, and looks over its shoulder. When the other kart no longer
hides the home lane next to it, it changes back.

A drive has four phases. "waiting": both feet stay off the pedals until the kart stands still on the line with nothing
close in front. "driving": it pulls away gently. "stopping", after `finish()`: it slows down along the line and takes both
feet off, which brakes the kart. "parked": the feet stay off for good, so that a person can lift the duck out. A line
that stays lost for six seconds also ends in "parked".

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
    corner: float = .8             # sideways acceleration allowed, m/s^2
    settle: float = .28            # s until the kart follows a change of the pedals
    look: tuple = (.20, .28)       # look ahead this far, plus this many seconds
    spread: float = 2.5            # the faster wheel drags the slower one along, so ask for this much more difference
    turn_gain: float = .8
    turn_memory: float = 1.5
    lost: float = 1.2              # s without the line before stopping
    pass_range: float = .55        # change lanes when a slower kart is this close,
    judge: float = .8              # and has been in view for this many seconds
    stay: tuple = (-.5, 1.2)       # m; a kart seen on the home lane from this far behind to this far ahead keeps it passing
    trust: float = 1.              # s after its last look that it may still change back
    change_time: float = 1.5       # s that changing lanes takes,
    change_reach: float = .30      # aiming this much further ahead at first
    glance_every: float = 1.2      # s between looks at the home lane while passing
    # Before it changes back, it must see the home lane free in each of these looks, one after the other: ahead, beside
    # the kart, and twice behind it, so that a kart that is catching up shows in the second. For each: s, head (yaw,
    # pitch, roll), and the free stretch from the hips, in m. The camera can't see further back than that.
    looks: tuple = ((.45, (.75, .15, 0.), (.25, .60)), (.55, (1.2, .5, 0.), (-.03, .30)),
                    (.85, (1.9, -1.15, .25), (-.28, -.03)), (.85, (1.9, -1.15, .25), (-.28, -.03)))
    forget: float = 6.             # s after last seeing the other kart
    calm: float = 1.               # s to stand still, with everything in order, before pulling away
    still: float = .12             # rad/s; turning faster than this, someone is still handling the kart
    tightest: float = .33          # m, the tightest turn it sets off into
    clear_start: float = .60       # m free in front before pulling away; more than `pass_range`
    pull_away: float = .5          # m/s^2
    slow_down: float = .7          # m/s^2, when it stops at the end
    give_up: float = 6.            # s of looking for a lost line before it parks


@dataclass
class Command:
    left: float = 0.               # pedals, 0 to 1
    right: float = 0.
    head_yaw: float = 0.
    head_pitch: float = 0.
    head_roll: float = 0.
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
        self.path, self.seen, self.guess = np.empty((0, 2)), -math.inf, False

    def add(self, taken, points, pose, heading):
        """Floor points of this colour, seen from `pose`. `heading` is the way the track runs, if known.
        Returns whether the line was among them."""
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
            return False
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
        self.path, self.seen, self.guess = np.concatenate([before, row, after])[:45], taken, False
        return True

    def beside(self, distance):
        """The path this far to its left."""
        step = np.gradient(self.path, axis=0)
        step /= np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-6)
        return self.path + distance * np.stack([-step[:, 1], step[:, 0]], axis=1)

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
        # Last look at the home lane, when each stretch of the home lane was last seen free, and free looks in a row.
        self.free = np.full(10, -math.inf)
        self.glanced, self.clear, self.judged = -math.inf, 0, True
        self.windup, self.wheels, self.heading = 0., np.zeros(2), None
        # The nearest kart ahead: how far, how fast, when it was last seen, and whether it is in this lane.
        self.gap, self.gap_speed, self.gap_seen, self.in_way, self.gap_since = None, 0., -math.inf, False, 0.
        self.phase, self.calm_since, self.top, self.braked = "waiting", None, 0., None
        self.acted, self.gave_up, self.nearest = None, False, np.zeros(2)
        self.out = False                       # whether it has reached the passing lane
        self.both = 0                          # images that showed both lines
        self.drift, self.readings = 0., 0      # what the gyro shows when nothing turns

    def finish(self):
        """Come to a stop and stay there."""
        if self.phase == "waiting":
            self.phase = "parked"
        elif self.phase == "driving":
            self.phase, self.top = "stopping", max(self.speed, .1)

    def feel(self, now, yaw_rate):
        """Every control step: the gyro. Moves the estimated pose on."""
        dt = 0. if self.time is None else min(now - self.time, .1)
        if self.phase == "waiting":
            if abs(yaw_rate) < self.cfg.still:
                self.readings += 1
                self.drift += (yaw_rate - self.drift) / min(self.readings, 100)
            else:
                self.calm_since, self.drift, self.readings = None, 0., 0
        yaw_rate -= self.drift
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
        # Only what lies ahead tells where to drive. A look over the shoulder shows the lines behind, running the other way.
        ahead = [np.asarray(points).reshape(-1, 2) for points in lines]
        found = [lane.add(taken, points[points[:, 0] > .05], pose, self.heading) for lane, points in zip(self.lanes, ahead)]
        self.both += all(found)
        for i, lane in enumerate(self.lanes):      # the lanes run side by side, so one line tells where the other is
            other = self.lanes[1 - i]
            # Only for a line it has no fresh memory of. What it remembers of its own lane is better than this guess.
            unknown = self.lost_at is not None if i == self.lane else taken - lane.seen > 1. or len(lane.path) < 6
            if self.both >= 5 and found[1 - i] and not found[i] and len(other.path) >= 6 and (unknown or lane.guess):
                lane.path, lane.seen, lane.guess = other.beside(LANE_GAP if i == 0 else -LANE_GAP), taken, True
        here = self.lanes[self.lane]
        if self.lane and len(here.path) > 3 and len(lines[0]):
            along, left = here.place(outside(lines[0], pose), pose)
            room = self.cfg.looks[min(self.clear, len(self.cfg.looks) - 1)][2]
            seen, _ = np.histogram(along[np.abs(left - LANE_GAP) < .08], len(self.free), room)
            self.free[seen > 0] = taken
        if not len(karts) or len(here.path) < 4:
            return
        self.nearest = np.asarray(min(karts, key=np.linalg.norm), dtype=float)
        along, left = here.place(outside(self.nearest[None], pose), self.pose)
        along, left = float(along[0]) - PLATE_REAR, float(left[0])
        self.in_way = abs(left) < .15
        if self.lane and not self.in_way and self.cfg.stay[0] < along < self.cfg.stay[1]:
            self.clear, self.judged, self.glanced = 0, True, taken     # still beside it or ahead on the home lane
        if self.gap is None or taken - self.gap_seen > .6:
            self.gap, self.gap_speed, self.gap_since = along, self.speed, taken
        else:
            error, since = along - self.gap, np.clip(taken - self.gap_seen, .05, .5)
            self.gap += .4 * error
            self.gap_speed = float(np.clip(self.gap_speed + .2 * error / since, 0., self.cfg.speed[-1]))
        self.gap_seen = taken

    def _race(self, now):
        """Change lanes for a slower kart. Returns the speed that keeps clear of it."""
        cfg, limit = self.cfg, math.inf
        unseen = now - self.gap_seen
        if not self.judged and now - self.glanced > cfg.looks[self.clear][0] + .3:
            self.judged, self.clear = True, self.clear + 1 if self.free.min() > self.glanced else 0
            self.free[:] = -math.inf
        if self.clear >= len(cfg.looks) and now - self.glanced > cfg.looks[-1][0] + .3 + cfg.trust:
            self.clear = 0         # what it saw is too old to act on
        if unseen > cfg.forget:
            self.gap = None
        other = self.lanes[1 - self.lane]
        settled = self.changed is None or now - self.changed > 1.5
        if self.gap is not None and self.in_way and unseen < .6:
            # Its speed is a guess at first, so it must have been in view for a while.
            slow = self.gap_speed < .93 * cfg.pace * cfg.speed[-1] and now - self.gap_since > cfg.judge
            if settled and slow and self.gap < cfg.pass_range and other.ready(now):
                self.lane, self.changed, self.in_way, self.clear, self.out = 1 - self.lane, now, False, 0, False
            elif self.gap < .45:
                limit = .85 * self.gap_speed
        elif self.lane and settled and unseen > .6 and self.clear >= len(cfg.looks) and other.ready(now):
            self.lane, self.changed, self.gap = 0, now, None
        if self.lane and not self.out and self.gap is not None and 0. < self.gap < .45:
            limit = .85 * self.gap_speed       # not past it yet, and not out of its lane yet: don't close in
        return limit

    def _not_ready(self, now):
        """Why it can't pull away yet, or None."""
        lane = self.lanes[0]
        if not lane.ready(now):
            return "waiting to see the line"
        ahead = inside(lane.path, self.pose)
        ahead = ahead[ahead[:, 0] > .10]
        if len(ahead) < 6:
            return "waiting to see the line"
        if abs(ahead[0][1]) > .15 or abs(self._aim(ahead - (REAR_AXLE, 0.), self.cfg.look[0] - REAR_AXLE)) > 1 / self.cfg.tightest:
            return "waiting: not on the line"     # beside it, or it would have to turn more sharply than it can
        if self.gap is not None and now - self.gap_seen < 1.:
            # On its line, or straight ahead of it where the line bends away.
            x, y = self.nearest
            if (self.in_way and self.gap < self.cfg.clear_start) or (0. < x < self.cfg.clear_start and abs(y) < .20):
                return "waiting: a kart is close in front"
        return None

    @staticmethod
    def _aim(from_axle, reach):
        """The curvature of the arc from the rear axle to the point of the line that is `reach` away."""
        distance = np.linalg.norm(from_axle, axis=1)
        ahead = np.flatnonzero((distance >= reach) & (from_axle[:, 0] > 0))
        x, y = from_axle[ahead[0] if len(ahead) else -1]
        return float(np.clip(2 * y / max(x * x + y * y, .01), -5., 5.))

    @staticmethod
    def _gaze(path):
        """How far to turn the head to look along the line."""
        x, y = path[min(len(path) - 1, 12)]
        return float(np.clip(.8 * math.atan2(y, x + .05), -.6, .6))

    def _off(self, mode):
        """Both feet off the pedals."""
        self.wheels[:], self.windup = 0., 0.
        return Command(mode=mode)

    def act(self, now):
        """Every control step: what to do with the feet and the head."""
        cfg = self.cfg
        dt, self.acted = 0. if self.acted is None else min(now - self.acted, .1), now
        if self.phase == "waiting":
            reason = self._not_ready(now)
            if reason or self.calm_since is None:
                self.calm_since = None if reason else now
            elif now - self.calm_since > cfg.calm:
                self.phase = "driving"
            if self.phase == "waiting":
                # Only the head moves: along the line, or left and right until it sees one.
                command = self._off(reason or f"setting off in {math.ceil(cfg.calm - (now - self.calm_since))} s")
                path = inside(self.lanes[0].path, self.pose)
                self.lost_at = now if self.lost_at is None or len(path) > 3 else self.lost_at
                command.head_yaw = self._gaze(path) if len(path) > 3 else .8 * math.sin(1.5 * (now - self.lost_at))
                return command
        if self.phase == "driving":
            self.top = min(self.top + cfg.pull_away * dt, cfg.speed[-1])
        elif self.phase == "stopping":
            self.top -= cfg.slow_down * dt
            if self.braked is None and self.top < .08:
                self.braked = now
            if self.braked is not None:
                if now - self.braked > 1. and abs(self.yaw_rate) < cfg.still:
                    self.phase = "parked"
                return self._off("braking")
        if self.phase == "parked":
            return self._off("parked")
        for lane in self.lanes:
            lane.trim(self.pose)
        limit = min(self.top, self._race(now) if self.phase == "driving" else math.inf)
        lane = self.lanes[self.lane]
        lost = cfg.lost + (1.3 if self.lane else 0.)       # it doesn't see the line while it looks over its shoulder
        if now - lane.seen > lost or len(lane.path) < 3:
            if self.phase == "stopping":
                self.top = 0.
                return self._off("braking")
            # Stop, forget and look around. It doesn't change lanes: the other kart may be there.
            self.wheels[:], self.windup, self.top = 0., 0., 0.
            if now - lane.seen > lost:
                lane.path = lane.path[:0]
            self.lost_at = now if self.lost_at is None else self.lost_at
            if now - self.lost_at > cfg.give_up:
                self.phase, self.gave_up = "parked", True
            return Command(head_yaw=1.1 * math.sin(1.5 * (now - self.lost_at)), mode="looking for the line")
        self.lost_at = None
        path = inside(lane.path, self.pose)
        if self.lane and abs(path[int(np.argmin(np.abs(path[:20, 0])))][1]) < .10:
            self.out = True
        step = np.gradient(path, axis=0)
        step /= np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-6)
        self.heading = self.pose[2] + math.atan2(step[0][1], step[0][0])
        from_axle = path - (REAR_AXLE, 0.)
        reach = cfg.look[0] - REAR_AXLE + cfg.look[1] * self.speed
        if self.changed is not None and now - self.changed < cfg.change_time:
            reach += cfg.change_reach * (1 - (now - self.changed) / cfg.change_time)       # change lanes gently
        short = reach - np.linalg.norm(from_axle[-1])
        if short > 0:              # carry straight on from what is known
            way = step[-3:].mean(axis=0)
            from_axle = np.concatenate([from_axle, from_axle[-1] + np.outer(np.arange(.05, short + .1, .05), way)])
        kappa = self._aim(from_axle, reach)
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
        yaw, pitch, roll = self._gaze(path), 0., 0.
        mode = "following the line"
        if self.phase == "stopping":
            mode = "stopping"
        elif self.lane:
            mode = "passing"
            # Only when it should be past the other kart, and knows enough of its own lane to drive on without looking.
            due = min(now - self.changed, now - self.glanced) > cfg.glance_every and now - self.gap_seen > .6
            due = due and self.clear < len(cfg.looks) and self.judged
            if due and (self.gap is None or self.gap < 0.) and lane.ready(now) and len(lane.path) >= 12:
                self.glanced, self.judged = now, False
            if not self.judged and now - self.glanced < cfg.looks[self.clear][0]:
                (yaw, pitch, roll), mode = cfg.looks[self.clear][1], "looking over its shoulder"
        return Command(float(left), float(right), float(yaw), float(pitch), float(roll), mode)
