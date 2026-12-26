"""Everything between the senses and the walking command, for simulator and robot.

Feed in where the robot is, where the ball was seen and where goal posts were
seen, each with its own time. Out come a walking command and a head direction.
Like planner.py, this file depends on numpy only.
"""

from dataclasses import dataclass
import math

import numpy as np

from .planner import BallTracker, GazeCfg, SoccerPlanner, gaze, to_odometry, to_robot


@dataclass
class GoalCfg:
    width: float = .5              # Between the posts.
    width_tolerance: float = .3    # Accepted error of the measured width, as a fraction.
    merge_distance: float = .15    # Sightings closer than this are the same post.
    match_distance: float = .35    # A known post can be corrected from this far away.
    sightings_needed: int = 3      # Of each post, before the goal counts as found.
    gain: float = .3               # Share of each new sighting in the correction.


class GoalTracker:
    """Find the goal from its two posts, then keep correcting it as odometry drifts."""

    def __init__(self, cfg=None):
        self.cfg = cfg or GoalCfg()
        self.reset()

    def reset(self):
        self.posts = None
        self.stamp = -math.inf
        self.candidates = []  # [position, number of sightings]

    def place(self, posts):
        self.posts = np.array(posts, dtype=float)

    def add_sighting(self, time, posts):
        """``posts`` are the odometry-frame feet of the posts seen in one image."""
        for post in np.asarray(posts, dtype=float).reshape(-1, 2):
            if self.posts is None:
                self._collect(time, post)
            else:
                self._correct(time, post)

    def _collect(self, time, post):
        cfg = self.cfg
        for candidate in self.candidates:
            if np.linalg.norm(candidate[0] - post) < cfg.merge_distance:
                candidate[1] += 1
                candidate[0] = candidate[0] + (post - candidate[0]) / candidate[1]
                break
        else:
            self.candidates.append([post, 1])
        sure = [position for position, count in self.candidates if count >= cfg.sightings_needed]
        pairs = [(abs(np.linalg.norm(a - b) / cfg.width - 1.), i, j)
                 for i, a in enumerate(sure) for j, b in enumerate(sure[:i])]
        if pairs and min(pairs)[0] < cfg.width_tolerance:
            _, i, j = min(pairs)
            self.posts, self.stamp = np.array([sure[i], sure[j]]), time

    def _correct(self, time, post):
        distance = np.linalg.norm(self.posts - post, axis=1)
        near = int(np.argmin(distance))
        if distance[near] > self.cfg.match_distance:
            return
        # Move the seen post, then bring the other one along at the known width.
        moved = self.posts[near] + self.cfg.gain * (post - self.posts[near])
        across = self.posts[1 - near] + self.cfg.gain * (post - self.posts[near]) - moved
        self.posts[near] = moved
        self.posts[1 - near] = moved + across / np.linalg.norm(across) * self.cfg.width
        self.stamp = time

    @property
    def centre(self):
        return None if self.posts is None else self.posts.mean(axis=0)


@dataclass
class PlayerCfg:
    aim_past: float = .08          # Steer for a point this far behind the goal line.
    look_for_goal: bool = True     # False: trust the goal position that was given.
    goal_turn_rate: float = .6
    # Head pitch while turning, changed after each full turn. The first sees the far
    # posts, the second the foot of a post right next to the duck.
    goal_head_pitch: tuple = (.25, .65)
    glance_every: float = 5.       # Look up at the goal when it was not seen for this long...
    glance_seconds: float = .6     # ...for at most this long. The ball is remembered for longer.
    ball_radius: float = .035
    end_sightings: int = 3         # Ball seen over the line this often: the attempt is over.


@dataclass
class Action:
    velocity: np.ndarray           # Forward, left, turn. m/s and rad/s.
    head_pitch: float
    head_yaw: float
    mode: str


class SoccerPlayer:
    def __init__(self, planner=None, tracker=None, goal=None, cfg=None):
        self.planner = planner or SoccerPlanner()
        self.ball = tracker or BallTracker()
        self.goal = goal or GoalTracker()
        self.cfg = cfg or PlayerCfg()
        self.reset()

    def reset(self):
        self.planner.reset()
        self.ball.reset()
        self.goal.reset()
        self.pose = np.zeros(3)
        self.normal = None         # Shooting direction through the goal, set by the ball's side.
        self.glance_start = -math.inf
        self.goal_search_start = math.inf
        self.over_line = []
        self.result = None         # "goal" or "wide" once the ball has crossed the line.

    def add_pose(self, time, pose):
        """``pose`` is (x, y, yaw) in the odometry frame."""
        self.pose = np.asarray(pose, dtype=float).copy()
        self.ball.add_pose(time, pose)

    def add_ball(self, time, ball_robot):
        """A ball seen at ``time``, relative to where the robot was at that moment."""
        self.ball.add_sighting(time, ball_robot)
        self._watch_line(to_odometry(np.asarray(ball_robot, dtype=float), self.ball.pose_at(time)))

    def add_posts(self, time, posts_robot):
        pose = self.ball.pose_at(time)
        self.goal.add_sighting(time, [to_odometry(np.asarray(post, dtype=float), pose)
                                      for post in posts_robot])

    def _across(self):
        across = self.goal.posts[1] - self.goal.posts[0]
        return across / np.linalg.norm(across)

    def _shooting_direction(self, ball):
        across = self._across()
        normal = np.array([-across[1], across[0]])
        # The side the ball was first seen on; afterwards only follow small corrections.
        reference = self.goal.centre - ball if self.normal is None else self.normal
        if normal @ reference < 0:
            normal = -normal
        self.normal = normal
        return normal

    def _watch_line(self, ball):
        if self.goal.posts is None:
            return
        normal = self._shooting_direction(ball)
        offset = ball - self.goal.centre
        if offset @ normal < self.cfg.ball_radius:
            self.over_line.clear()
            return
        self.over_line.append(abs(offset @ self._across()))
        if len(self.over_line) >= self.cfg.end_sightings and self.result is None:
            inside = np.median(self.over_line) < self.goal.cfg.width / 2
            self.result = "goal" if inside else "wide"

    def act(self, time):
        cfg = self.cfg
        if self.goal.posts is None:
            self.goal_search_start = min(self.goal_search_start, time)
            turns = int((time - self.goal_search_start) * cfg.goal_turn_rate / (2 * math.pi))
            pitch = cfg.goal_head_pitch[turns % len(cfg.goal_head_pitch)]
            return Action(np.array([0., 0., cfg.goal_turn_rate]), pitch, 0., "find goal")
        seen = self.ball.estimate(time)
        centre = self.goal.centre
        if seen is None:
            ball, aim = None, centre
        else:
            ball = to_robot(seen, self.pose)
            aim = centre + cfg.aim_past * self._shooting_direction(seen)
        velocity = self.planner.command(ball, to_robot(aim, self.pose))
        pitch, yaw = gaze(ball, time)
        if cfg.look_for_goal and ball is not None and self._glancing(time):
            pitch, yaw = self._look_at_goal()
        return Action(velocity, pitch, yaw, self.planner.mode)

    def _glancing(self, time):
        cfg = self.cfg
        if time - self.glance_start < cfg.glance_seconds:
            return self.goal.stamp < self.glance_start  # Until a post seen since then arrives.
        due = time - max(self.goal.stamp, self.glance_start) > cfg.glance_every
        ahead = to_robot(self.goal.centre, self.pose)
        if (due and self.planner.mode == "align"
                and abs(math.atan2(ahead[1], ahead[0])) < GazeCfg.yaw_limit):
            self.glance_start = time
            return True
        return False

    def _look_at_goal(self):
        ahead = to_robot(self.goal.centre, self.pose)
        cfg = GazeCfg()
        pitch = math.atan2(cfg.camera_height, max(np.linalg.norm(ahead) - cfg.camera_forward, .1))
        return (float(np.clip(pitch, *cfg.pitch_limits)),
                float(np.clip(math.atan2(ahead[1], ahead[0]), -cfg.yaw_limit, cfg.yaw_limit)))
