"""Soccer steering: ball and goal positions in, walking command out.

This file depends on numpy only, so the same code can run against the simulator
or on the robot, where its output is an ordinary walking command. Positions are
in metres. "Robot frame" means x forward and y left, with the origin under the
trunk. "Odometry frame" is wherever the robot was when tracking started.
"""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

CONTROL_DT = .02


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def rotate(vector, angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c * vector[0] - s * vector[1], s * vector[0] + c * vector[1]])


def to_robot(point, pose):
    """Odometry-frame point to robot frame. ``pose`` is (x, y, yaw)."""
    return rotate(np.asarray(point, dtype=float) - pose[:2], -pose[2])


def to_odometry(point, pose):
    return rotate(point, pose[2]) + pose[:2]


@dataclass
class PlannerCfg:
    standoff: float = .17          # Distance behind the ball at which to line up.
    orbit_radius: float = .26      # Clearance kept while walking around the ball.
    orbit_step: float = math.radians(50)
    align_lateral: float = .025    # Start dribbling inside these errors...
    align_heading: float = math.radians(12)
    align_range: float = .24
    lose_lateral: float = .065     # ...and line up again outside these.
    lose_heading: float = math.radians(35)
    lose_range: float = .45
    face_ball_range: float = .55   # Farther than this, walk facing the waypoint.
    dribble_speed: float = .25
    limits: tuple = (.3, .2, 1.)   # Forward, lateral, yaw. Inside the trained range.
    position_gain: float = 2.5
    lateral_gain: float = 4.
    heading_gain: float = 2.5
    search_yaw_rate: float = .7
    search_back_seconds: float = 2.  # A ball lost at the feet is found by stepping back.
    search_back_speed: float = .12
    foot_offset: float = 0.        # Sideways aim point: 0 dribbles between the feet.


class SoccerPlanner:
    """Three behaviours: search for the ball, line up behind it, dribble it."""

    def __init__(self, cfg=None):
        self.cfg = cfg or PlannerCfg()
        self.reset()

    def reset(self):
        self.mode = "search"
        self.turn = 1.
        self.side = 1.
        self.lateral = self.heading = 0.
        self.lost_close = 0
        self.near = False

    def command(self, ball, goal):
        """Return (vx, vy, yaw_rate). ``ball`` is None while it is not located."""
        cfg = self.cfg
        if ball is None:
            if self.mode != "search":
                self.lost_close = round(cfg.search_back_seconds / CONTROL_DT) if self.near else 0
            self.mode = "search"
            if self.lost_close > 0:
                self.lost_close -= 1
                return np.array([-cfg.search_back_speed, 0., 0.])
            return np.array([0., 0., self.turn * cfg.search_yaw_rate])
        ball, goal = np.asarray(ball, dtype=float), np.asarray(goal, dtype=float)
        self.turn = 1. if ball[1] >= 0. else -1.
        self.near = np.linalg.norm(ball) < .35
        to_goal = goal - ball
        heading = math.atan2(to_goal[1], to_goal[0])  # Shot direction seen by the robot.
        shot = np.array([math.cos(heading), math.sin(heading)])
        behind = float(ball @ shot)                   # Positive when behind the ball.
        lateral = float(shot[0] * ball[1] - shot[1] * ball[0])
        if self.mode != "dribble":
            self.side = 1. if lateral >= 0. else -1.
        lateral -= self.side * cfg.foot_offset
        self.lateral, self.heading = lateral, heading
        if self.mode == "dribble":
            if (abs(lateral) > cfg.lose_lateral or abs(heading) > cfg.lose_heading
                    or behind < 0. or behind > cfg.lose_range):
                self.mode = "align"
        elif (abs(lateral) < cfg.align_lateral and abs(heading) < cfg.align_heading
                and 0. < behind < cfg.align_range):
            self.mode = "dribble"
        else:
            self.mode = "align"

        if self.mode == "dribble":
            velocity = np.array([cfg.dribble_speed, cfg.lateral_gain * lateral])
            yaw_rate = cfg.heading_gain * heading
        else:
            waypoint = self._approach(ball, shot)
            velocity = cfg.position_gain * waypoint
            facing = heading
            if np.linalg.norm(waypoint) > cfg.face_ball_range:
                facing = math.atan2(waypoint[1], waypoint[0])
            yaw_rate = cfg.heading_gain * wrap(facing)
            # Cap forward speed on its own first, which favours sideways steps.
            velocity[0] = min(velocity[0], cfg.limits[0])
        return self._limit(velocity, yaw_rate)

    def ball_inputs(self, ball):
        """Extra inputs of a learned soccer policy; see tasks/soccer_commands.py."""
        if ball is None:
            return np.zeros(6)
        x, y = np.clip(ball, -1., 1.)
        return np.array([x, y, 1., math.sin(self.heading), math.cos(self.heading),
                         np.clip(self.lateral, -1., 1.)])

    def _approach(self, ball, shot):
        """Next point on the way to the standoff, walking around the ball."""
        cfg = self.cfg
        back = -shot
        away = -ball  # Ball to robot.
        around = wrap(math.atan2(away[1], away[0]) - math.atan2(back[1], back[0]))
        if abs(around) < math.radians(25):
            left = np.array([-shot[1], shot[0]])
            return ball + back * cfg.standoff - left * self.side * cfg.foot_offset
        distance = max(np.linalg.norm(away), 1e-6)
        if distance < cfg.orbit_radius * .8:
            return away / distance * cfg.orbit_radius + ball  # Step back first.
        remaining = math.copysign(max(abs(around) - cfg.orbit_step, 0.), around)
        return ball + rotate(back, remaining) * cfg.orbit_radius

    def _limit(self, velocity, yaw_rate):
        """Scale translation as one vector, so the limits keep its direction."""
        vx, vy, wz = self.cfg.limits
        scale = max(abs(velocity[0]) / vx, abs(velocity[1]) / vy, 1.)
        return np.array([*(velocity / scale), np.clip(yaw_rate, -wz, wz)])


class BallTracker:
    """Turn delayed, noisy sightings into a current odometry-frame position.

    Each sighting is placed using the robot pose at the time of its image, not
    the pose when the detector finished.
    """

    def __init__(self, timeout=1.5, position_gain=.6, velocity_gain=.25, drag_time=.6):
        self.timeout, self.drag_time = timeout, drag_time
        self.position_gain, self.velocity_gain = position_gain, velocity_gain
        self.poses = deque(maxlen=100)
        self.reset()

    def reset(self):
        self.position = None
        self.velocity = np.zeros(2)
        self.stamp = -math.inf
        self.poses.clear()

    def add_pose(self, time, pose):
        self.poses.append((time, np.asarray(pose, dtype=float).copy()))

    def pose_at(self, time):
        return min(self.poses, key=lambda item: abs(item[0] - time))[1]

    def add_sighting(self, image_time, ball_robot):
        seen = to_odometry(np.asarray(ball_robot, dtype=float), self.pose_at(image_time))
        elapsed = image_time - self.stamp
        if self.position is None or elapsed > self.timeout:
            self.position, self.velocity = seen, np.zeros(2)
        elif elapsed > 0.:
            error = seen - self._predict(elapsed)
            self.position = self._predict(elapsed) + self.position_gain * error
            self.velocity = (self.velocity * math.exp(-elapsed / self.drag_time)
                             + self.velocity_gain * error / elapsed)
        self.stamp = image_time

    def _predict(self, elapsed):
        return self.position + self.velocity * self.drag_time * (1. - math.exp(-elapsed / self.drag_time))

    def estimate(self, time):
        if self.position is None or time - self.stamp > self.timeout:
            return None
        return self._predict(time - self.stamp)


@dataclass
class GazeCfg:
    camera_height: float = .24
    camera_forward: float = .06
    ball_radius: float = .035
    nominal: float = .05           # Keeps the ball slightly above the image centre.
    pitch_limits: tuple = (0., .95)
    yaw_limit: float = 1.
    scan_pitch: tuple = (.35, .95)  # The two together cover the floor from feet to horizon.
    scan_period: float = 2.4


def gaze(ball_robot, time, cfg=GazeCfg()):
    """Head (pitch, yaw) offsets in radians that look at the ball, or scan for it."""
    if ball_robot is None:
        low, high = cfg.scan_pitch
        return (low + high) / 2 + (high - low) / 2 * math.sin(2 * math.pi * time / cfg.scan_period), 0.
    reach = max(float(np.linalg.norm(ball_robot)) - cfg.camera_forward, .02)
    pitch = math.atan2(cfg.camera_height - cfg.ball_radius, reach) + cfg.nominal
    yaw = math.atan2(ball_robot[1], ball_robot[0])
    return (float(np.clip(pitch, *cfg.pitch_limits)),
            float(np.clip(yaw, -cfg.yaw_limit, cfg.yaw_limit)))
