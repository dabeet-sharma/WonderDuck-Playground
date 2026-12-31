"""The WonderDock routine: find the dock, walk up, turn round, line up, sit into the dock, charge, leave.

It uses only policies the robot already has: walking, and sitting down and standing up. When the duck sits down, its
trunk moves about 69 mm backward and 50 mm down. The routine puts it where that movement drops the tail into the dock.

The robot object it drives (`sim_robot.SimRobot`, `wonderduck_robot.WonderDuckRobot`):
  tick()                    wait for the next control step, 20 ms
  time                      seconds
  odometry                  x, y, heading of the trunk in some fixed frame
  sightings()               new (time, Sighting, odometry when the picture was taken)
  walk(vx, vy, turn)        m/s, m/s, rad/s; 0, 0, 0 stands still
  look(yaw, pitch)          turn the head, rad; positive is left and up
  sit() / stand()           start the move; settled is True once it is over
  volts                     battery voltage
  fallen                    lying down, or switched off
  log(event, **values)
"""

from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from localize import TAG_POSITION, Localizer, rotate, wrap


STRIDE = 28            # control steps in one stride of the released walk, 0.56 s
STEPS = Path(__file__).with_name("steps.json")


@dataclass
class Settings:
    # Where to sit down, in the dock frame. These come from the simulated sit; `wonderdock.py calibrate` corrects them.
    sit_x: float = .0606
    sit_y: float = -.007
    sit_heading: float = math.radians(-8.)
    # Good enough to sit down.
    tolerance_x: float = .007
    tolerance_y: float = .007
    tolerance_heading: float = math.radians(2.5)

    turn_x: float = .22               # turn round this far out: tail, beak and feet clear the dock
    steps: int = 15                   # short bursts allowed while lining up
    look_back: float = math.radians(62.)  # heading for the look over the shoulder
    look_seconds: float = 2.
    walk_speed: float = .15
    turn_speed: float = .8
    start_volts_seconds: float = 2.
    charge_rise: float = .05          # volts; measure it on the robot
    connect_seconds: float = 8.
    attempts: int = 5
    # A miss usually comes from a camera that is a little off, which repeats. So each retry aims somewhere else:
    # deeper, less deep, left, right. In metres, added to sit_x and sit_y.
    retry_aims: tuple = ((0., 0.), (-.016, 0.), (.014, 0.), (0., .014), (0., -.014))
    search_seconds: float = 40.
    full_volts: float = 8.3
    max_charge_seconds: float = 7200.


class Failed(RuntimeError):
    pass


class Stepper:
    """Picks the burst that starts the best sequence of up to three towards a small displacement."""

    def __init__(self, path=STEPS):
        steps = json.loads(Path(path).read_text())
        self.commands = [(tuple(s["command"]), s["ticks"]) for s in steps]
        self.move = np.array([s["move"] for s in steps])
        self.spread = np.square([s["spread"] for s in steps])
        n = len(steps)
        self.first = np.concatenate([np.arange(n), np.repeat(np.arange(n), n), np.repeat(np.arange(n), n * n)])
        self.count = np.repeat([1, 2, 3], [n, n * n, n ** 3])
        self.spreads, self.moves = self._sums(self.spread), self._sums(self.move)

    @staticmethod
    def _sums(v):
        return np.concatenate([v, (v[:, None] + v[None]).reshape(-1, 3),
                               (v[:, None, None] + v[None, :, None] + v[None, None]).reshape(-1, 3)])

    def best(self, error, tolerance):
        """error: wanted move forward, left and turning left. Returns the index of a burst."""
        cost = (((self.moves - error) ** 2 + self.spreads) / tolerance ** 2).sum(1) + .3 * self.count
        return int(self.first[np.argmin(cost)])

    def learn(self, index, move):
        """Floors and servos differ, so take over part of what this burst did just now, unless it was a stumble."""
        if np.linalg.norm(move[:2] - self.move[index][:2]) < .04 and abs(move[2] - self.move[index][2]) < .2:
            self.move[index] += .4 * (move - self.move[index])
            self.moves = self._sums(self.move)


class Routine:
    def __init__(self, robot, settings=None):
        self.robot, self.settings = robot, settings or Settings()
        self.where, self.stepper, self.aim = Localizer(), Stepper(), (0., 0.)

    # -- basics
    def tick(self):
        self.robot.tick()
        for time, sighting, odometry in self.robot.sightings():
            self.where.add(time, sighting, odometry)
        if self.robot.fallen:
            raise Failed("the duck fell over")

    def wait(self, seconds):
        end = self.robot.time + seconds
        while self.robot.time < end:
            self.tick()

    @property
    def pose(self):
        return self.where.pose(self.robot.odometry)

    def seen(self, within=.6):
        return self.where.last_seen is not None and self.robot.time - self.where.last_seen < within

    def halt(self, seconds=.6):
        self.robot.walk(0., 0., 0.)
        self.wait(seconds)

    # -- moves
    def go(self, x, y, heading, *, tolerance=(.02, .02, math.radians(5.)), speed=None, seconds=15., look=False):
        """Walk to a pose in any direction, without a detour. Returns whether it got there."""
        speed = speed or self.settings.walk_speed
        end, stride = self.robot.time + seconds, deque(maxlen=STRIDE)
        while self.robot.time < end:
            pose = self.pose
            # The trunk sways 10 to 30 mm with every step, so steer by its average over one stride.
            stride.append(pose)
            xy = np.mean([p[:2] for p in stride], 0)
            error = rotate(-pose[2], np.array([x, y]) - xy)
            turn = wrap(heading - pose[2])
            if len(stride) == STRIDE:
                if (np.abs([error[0], error[1], turn]) < tolerance).all():
                    return True
            size = np.linalg.norm(error)
            # The walk hardly answers commands below about 0.05 m/s, so go at least that fast until it is there.
            velocity = error / max(size, 1e-6) * np.clip(1.6 * size, .05, speed)
            velocity[np.abs(error) < .4 * np.array(tolerance[:2])] = 0.
            wz = float(np.clip(4. * turn, -self.settings.turn_speed, self.settings.turn_speed))
            if look:
                self.face_tag(pose)
            self.robot.walk(float(velocity[0]), float(velocity[1]), wz)
            self.tick()
        return False

    def standing_pose(self, ticks=10):
        poses = []
        for _ in range(ticks):
            self.tick()
            poses.append(self.pose)
        return np.append(np.mean([p[:2] for p in poses], 0), poses[-1][2])

    def turn_to(self, heading, direction=0):
        """Turn on the spot. direction: 1 left, -1 right, 0 the shorter way."""
        s = self.settings
        end = self.robot.time + 15.
        while self.robot.time < end:
            left = wrap(heading - self.pose[2])
            if abs(left) < math.radians(4.):
                break
            if direction and left * direction < 0 and abs(left) > math.radians(30.):
                left += 2 * math.pi * direction
            rate = float(np.clip(1.8 * left, -s.turn_speed, s.turn_speed))
            self.robot.walk(0., 0., math.copysign(max(abs(rate), .4), rate))
            self.tick()
        self.halt()

    def face_tag(self, pose):
        """Point the head at the tag, as far as the neck allows."""
        to_tag = TAG_POSITION[:2] - pose[:2]
        yaw = wrap(math.atan2(to_tag[1], to_tag[0]) - pose[2])
        # The camera sits about 60 mm above the tag's centre.
        pitch = math.atan2(TAG_POSITION[2] - .24, max(np.linalg.norm(to_tag), .1))
        self.robot.look(float(np.clip(yaw, -1.9, 1.9)), float(np.clip(pitch, -.25, .1)))

    # -- steps
    def find_dock(self):
        """Turn in steps until the tag is in view."""
        s, end = self.settings, self.robot.time + self.settings.search_seconds
        self.robot.look(0., 0.)
        self.halt(1.)
        while not self.seen():
            if self.robot.time > end:
                raise Failed("the dock's tag was not found")
            self.robot.walk(0., 0., s.turn_speed)
            self.wait(.8)
            self.halt(.7)
        self.robot.log("found", pose=self.pose)

    def approach(self):
        """Walk to the dock's axis, then in along it, watching the tag."""
        s = self.settings
        pose = self.pose
        if pose[0] < s.turn_x + .08 or abs(pose[1]) > .05:
            # Off to one side: first out to a point on the axis, facing the dock.
            out = max(s.turn_x + .15, min(pose[0], .6))
            self.go(out, 0., math.pi, tolerance=(.04, .03, math.radians(8.)), look=True, seconds=20.)
        self.go(s.turn_x, 0., math.pi, look=True)
        self.halt()
        self.robot.log("at_turn", pose=self.pose)

    def look_over_shoulder(self):
        """With the dock behind it to one side, the duck looks back at the tag. This fixes its place after the turn."""
        s = self.settings
        side = 1. if wrap(self.pose[2]) >= 0 else -1.     # stay on the side it comes from
        self.turn_to(side * s.look_back)
        before = self.pose
        self.face_tag(before)
        self.wait(.8)                                      # the head arrives and the picture catches up
        old = self.where
        self.where = Localizer()
        end = self.robot.time + 2 * s.look_seconds
        while len(self.where.sightings) < 12 and self.robot.time < end:
            if self.where.sightings:
                self.face_tag(self.pose)
            self.tick()
        if len(self.where.sightings) < 4:
            self.where = old
            self.robot.log("look_back_missed", pose=before)
            return False
        self.robot.log("look_back", pose=self.pose, moved=self.pose - before)
        return True

    def line_up(self):
        """Back up to where sitting down drops the tail into the dock."""
        s = self.settings
        target = (s.sit_x + self.aim[0], s.sit_y + self.aim[1], s.sit_heading)
        fine = (s.tolerance_x, s.tolerance_y, s.tolerance_heading)
        self.robot.look(0., 0.)
        self.go(target[0] + .03, target[1], s.sit_heading, speed=.1)
        # The last centimetres: short bursts of walking whose results were measured beforehand, checked after each.
        for self.steps in range(s.steps + 1):
            before = self.standing_pose()
            error = np.array(target) - before
            error[2] = wrap(error[2])
            if (np.abs(error) < fine).all() or self.steps == s.steps:
                break
            if np.linalg.norm(error[:2]) > .08 or abs(error[2]) > .5:
                self.go(*target, speed=.1)                 # it has wandered off
                self.halt(.8)
                continue
            choice = self.stepper.best(np.append(rotate(-before[2], error[:2]), error[2]), np.array(fine))
            command, ticks = self.stepper.commands[choice]
            self.robot.walk(*command)
            for _ in range(ticks):
                self.tick()
            self.halt(.8)
            after = self.standing_pose()
            self.stepper.learn(choice, np.append(rotate(-before[2], after[:2] - before[:2]), wrap(after[2] - before[2])))
        self.robot.log("lined_up", pose=self.pose, steps=self.steps)

    def median_volts(self, seconds):
        readings, end = [], self.robot.time + seconds
        while self.robot.time < end:
            self.tick()
            readings.append(self.robot.volts)
        return float(np.median(readings))

    def sit_in(self):
        """Sit down into the dock. Returns whether the battery's voltage shows that it charges."""
        s = self.settings
        self.robot.sit()
        self.wait_settled()
        recent, end = deque(maxlen=50), self.robot.time + s.connect_seconds
        while self.robot.time < end:
            self.tick()
            recent.append(self.robot.volts)
            if len(recent) == 50 and np.median(recent) > self.volts_before + s.charge_rise:
                return True
        return False

    def wait_settled(self, seconds=6.):
        end = self.robot.time + seconds
        self.wait(1.5)
        while not self.robot.settled and self.robot.time < end:
            self.tick()

    def step_out(self):
        """Stand up, which lifts the tail out, and walk clear of the dock."""
        self.robot.stand()
        self.wait_settled()
        self.robot.walk(.12, 0., 0.)
        self.wait(1.6)
        self.halt()

    # -- the whole thing
    def dock(self):
        """Returns the number of the attempt that connected, or raises Failed."""
        s = self.settings
        self.find_dock()
        for attempt in range(1, s.attempts + 1):
            self.aim = s.retry_aims[(attempt - 1) % len(s.retry_aims)]
            if attempt == 1 or not self.near_axis():
                if attempt > 1:
                    self.turn_to(math.pi)
                    self.robot.look(0., 0.)
                    self.find_dock()
                self.approach()
            if not self.look_over_shoulder() and attempt == 1:
                self.robot.log("odometry_only")
            self.line_up()
            # Seated idling draws less than walking, so compare with the voltage standing still just before.
            self.volts_before = self.median_volts(s.start_volts_seconds)
            if self.sit_in():
                self.robot.log("charging", attempt=attempt, pose=self.pose, aim=list(self.aim))
                return attempt
            self.robot.log("no_charge", attempt=attempt, pose=self.pose)
            self.step_out()
        raise Failed("no charging after the last attempt")

    def near_axis(self):
        pose = self.pose
        return .1 < pose[0] < .35 and abs(pose[1]) < .12

    def charge(self):
        """Stay seated until the battery is full or the time is up. The dock's own cutoff works independently."""
        s, start = self.settings, self.robot.time
        recent = deque(maxlen=500)
        while self.robot.time - start < s.max_charge_seconds:
            self.tick()
            recent.append(self.robot.volts)
            if len(recent) == 500 and np.median(recent) >= s.full_volts:
                break

    def leave(self):
        self.step_out()
        self.robot.walk(.15, 0., 0.)
        self.wait(2.)
        self.halt()
