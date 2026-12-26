"""Batched soccer steering for training: the CPU planner's rules in torch.

The policy sees this steering in its usual command slots, so a walking policy
placed in this task already plays soccer. The six body-pose slots, which the
walking policy never needed, carry what the camera knows about the ball.
"""

from dataclasses import dataclass, field
import math

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from mjlab_microduck.wonderduck.soccer.arena import GOAL_X, ArenaCfg
from mjlab_microduck.wonderduck.soccer.planner import CONTROL_DT, GazeCfg, PlannerCfg

SEARCH, ALIGN, DRIBBLE = 0, 1, 2
COMMAND_ALPHA = .2  # Command smoothing used by the walking policy's deployment.
BALL_SLOTS = 6


def rotate(vector, angle):
    c, s = angle.cos(), angle.sin()
    return torch.stack((c * vector[:, 0] - s * vector[:, 1],
                        s * vector[:, 0] + c * vector[:, 1]), dim=1)


def wrap(angle):
    return torch.atan2(angle.sin(), angle.cos())


class BatchedPlanner:
    """Same decisions as SoccerPlanner, for every environment at once."""

    def __init__(self, count, device, cfg=None):
        self.cfg = cfg or PlannerCfg()
        self.mode = torch.zeros(count, dtype=torch.long, device=device)
        self.turn = torch.ones(count, device=device)
        self.side = torch.ones(count, device=device)
        self.lost_close = torch.zeros(count, dtype=torch.long, device=device)
        self.near = torch.zeros(count, dtype=torch.bool, device=device)
        self.lateral = torch.zeros(count, device=device)
        self.heading = torch.zeros(count, device=device)

    def reset(self, ids):
        self.mode[ids] = SEARCH
        self.turn[ids] = self.side[ids] = 1.
        self.lost_close[ids] = 0
        self.near[ids] = False

    def command(self, ball, goal, seen):
        cfg = self.cfg
        newly_lost = ~seen & (self.mode != SEARCH)
        back_steps = round(cfg.search_back_seconds / CONTROL_DT)
        self.lost_close = torch.where(newly_lost, self.near.long() * back_steps, self.lost_close)
        backing = ~seen & (self.lost_close > 0)
        self.lost_close = self.lost_close - backing.long()
        self.turn = torch.where(seen, torch.where(ball[:, 1] >= 0., 1., -1.), self.turn)
        distance = ball.norm(dim=1)
        self.near = torch.where(seen, distance < .35, self.near)

        heading = torch.atan2(goal[:, 1] - ball[:, 1], goal[:, 0] - ball[:, 0])
        shot = torch.stack((heading.cos(), heading.sin()), dim=1)
        left = torch.stack((-shot[:, 1], shot[:, 0]), dim=1)
        behind = (ball * shot).sum(1)
        lateral = (ball * left).sum(1)
        was_dribbling = self.mode == DRIBBLE
        self.side = torch.where(seen & ~was_dribbling, torch.where(lateral >= 0., 1., -1.), self.side)
        lateral = lateral - self.side * cfg.foot_offset
        keep = ((lateral.abs() <= cfg.lose_lateral) & (heading.abs() <= cfg.lose_heading)
                & (behind >= 0.) & (behind <= cfg.lose_range))
        begin = ((lateral.abs() < cfg.align_lateral) & (heading.abs() < cfg.align_heading)
                 & (behind > 0.) & (behind < cfg.align_range))
        dribble = seen & torch.where(was_dribbling, keep, begin)
        self.mode = torch.where(seen, torch.where(dribble, DRIBBLE, ALIGN), SEARCH)
        self.lateral = torch.where(seen, lateral, 0.)
        self.heading = torch.where(seen, heading, 0.)

        waypoint = self._approach(ball, shot, left, distance)
        far = waypoint.norm(dim=1) > cfg.face_ball_range
        facing = torch.where(far, torch.atan2(waypoint[:, 1], waypoint[:, 0]), heading)
        forward = (cfg.position_gain * waypoint[:, 0]).clamp_max(cfg.limits[0])
        align = torch.stack((forward, cfg.position_gain * waypoint[:, 1],
                             cfg.heading_gain * facing), dim=1)
        drive = torch.stack((torch.full_like(lateral, cfg.dribble_speed), cfg.lateral_gain * lateral,
                             cfg.heading_gain * heading), dim=1)
        result = self._limit(torch.where(dribble[:, None], drive, align))
        search = torch.zeros_like(result)
        search[:, 0] = torch.where(backing, -cfg.search_back_speed, 0.)
        search[:, 2] = torch.where(backing, 0., self.turn * cfg.search_yaw_rate)
        return torch.where(seen[:, None], result, search)

    def _approach(self, ball, shot, left, distance):
        cfg = self.cfg
        around = wrap(torch.atan2(-ball[:, 1], -ball[:, 0]) - torch.atan2(-shot[:, 1], -shot[:, 0]))
        standoff = ball - shot * cfg.standoff - left * (self.side * cfg.foot_offset)[:, None]
        step_back = ball - ball / distance.clamp_min(1e-6)[:, None] * cfg.orbit_radius
        remaining = (around.abs() - cfg.orbit_step).clamp_min(0.) * around.sign()
        orbit = ball + rotate(-shot, remaining) * cfg.orbit_radius
        close = (distance < cfg.orbit_radius * .8)[:, None]
        aligned = (around.abs() < math.radians(25))[:, None]
        return torch.where(aligned, standoff, torch.where(close, step_back, orbit))

    def _limit(self, command):
        vx, vy, wz = self.cfg.limits
        scale = torch.maximum(command[:, 0].abs() / vx, command[:, 1].abs() / vy).clamp_min(1.)
        return torch.cat((command[:, :2] / scale[:, None], command[:, 2:].clamp(-wz, wz)), dim=1)


def ball_slots(ball, seen, heading, lateral):
    """Six inputs whose signs mirror like the body pose they replace.

    Order: ball x, ball y, seen flag, sine and cosine of the shot direction,
    and sideways error. A left-right mirror flips the second, fourth and sixth,
    exactly as it flips y, roll and yaw, so the walking symmetry table still holds.
    """
    flag = seen.float()
    return torch.stack((ball[:, 0].clamp(-1., 1.) * flag, ball[:, 1].clamp(-1., 1.) * flag, flag,
                        heading.sin() * flag, heading.cos() * flag,
                        lateral.clamp(-1., 1.) * flag), dim=1)


@dataclass(kw_only=True)
class SoccerCommandCfg(CommandTermCfg):
    resampling_time_range: tuple = (1.e6, 1.e6)
    planner: PlannerCfg = field(default_factory=PlannerCfg)
    gaze: GazeCfg = field(default_factory=GazeCfg)
    vision: ArenaCfg = field(default_factory=ArenaCfg)
    goal_error: float = .05  # Metres. Stands in for odometry drift over an episode.
    seen_timeout: float = 1.5
    position_gain: float = .6
    velocity_gain: float = .25
    drag_time: float = .6

    def build(self, env):
        return SoccerCommand(self, env)


class SoccerCommand(CommandTerm):
    """Simulate the ball camera, then steer. Holds walking, gaze and ball inputs."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n, device = self.num_envs, self.device
        self.robot, self.ball = env.scene["robot"], env.scene["ball"]
        self.camera = self.robot.find_bodies("camera")[0][0]
        self.planner = BatchedPlanner(n, device, cfg.planner)
        self.period = round(cfg.vision.vision_period / CONTROL_DT)
        self.latency = round(cfg.vision.vision_latency / CONTROL_DT)
        self.steering = torch.zeros(n, 3, device=device)
        self.head = torch.zeros(n, 4, device=device)
        self.ball_inputs = torch.zeros(n, BALL_SLOTS, device=device)
        self.estimate = torch.zeros(n, 2, device=device)
        self.estimate_velocity = torch.zeros(n, 2, device=device)
        self.age = torch.full((n,), math.inf, device=device)  # Of the newest used image.
        self.images = torch.zeros(self.latency + 1, n, 2, device=device)
        self.images_valid = torch.zeros(self.latency + 1, n, dtype=torch.bool, device=device)
        self.goal_offset = torch.zeros(n, 2, device=device)
        self.phase = torch.zeros(n, dtype=torch.long, device=device)
        self.metrics["ball_seen"] = torch.zeros(n, device=device)
        self.metrics["dribbling"] = torch.zeros(n, device=device)

    @property
    def command(self):
        return self.steering

    def _update_metrics(self):
        steps = max(self._env.max_episode_length, 1)
        self.metrics["ball_seen"] += (self.age <= self.cfg.seen_timeout).float() / steps
        self.metrics["dribbling"] += (self.planner.mode == DRIBBLE).float() / steps

    def _resample_command(self, env_ids):
        self.planner.reset(env_ids)
        self.steering[env_ids] = 0.
        self.head[env_ids] = 0.
        self.ball_inputs[env_ids] = 0.
        self.age[env_ids] = math.inf
        self.images_valid[:, env_ids] = False
        noise = torch.rand(len(env_ids), 2, device=self.device) * 2. - 1.
        self.goal_offset[env_ids] = noise * self.cfg.goal_error
        self.phase[env_ids] = torch.randint(0, 1000, (len(env_ids),), device=self.device)

    def ball_visible(self):
        data = self.robot.data
        relative = self.ball.data.root_link_pos_w - data.body_link_pos_w[:, self.camera]
        x, y, z = quat_apply_inverse(data.body_link_quat_w[:, self.camera], relative).unbind(1)
        horizontal, vertical = self.cfg.vision.half_fov
        return ((x > 0.) & (torch.atan2(y, x).abs() < horizontal)
                & (torch.atan2(z, x).abs() < vertical))

    def _see(self, robot_xy, ball_xy):
        """Delay, noise and dropout, then the same filter as BallTracker."""
        cfg, vision = self.cfg, self.cfg.vision
        distance = (ball_xy - robot_xy).norm(dim=1, keepdim=True)
        sigma = vision.vision_noise[0] + vision.vision_noise[1] * distance
        taken = ((self.phase % self.period == 0) & self.ball_visible()
                 & (torch.rand_like(distance[:, 0]) > vision.vision_dropout))
        self.images = self.images.roll(1, 0)
        self.images_valid = self.images_valid.roll(1, 0)
        self.images[0] = ball_xy + torch.randn_like(ball_xy) * sigma
        self.images_valid[0] = taken
        arrived, image = self.images_valid[-1], self.images[-1]
        self.age = self.age + CONTROL_DT
        # An image arriving now was taken ``latency`` steps ago.
        elapsed = self.age - self.latency * CONTROL_DT
        fresh = arrived & (elapsed > cfg.seen_timeout)
        update = arrived & ~fresh
        gap = elapsed.clamp(CONTROL_DT, cfg.seen_timeout)[:, None]
        decay = torch.exp(-gap / cfg.drag_time)
        predicted = self.estimate + self.estimate_velocity * cfg.drag_time * (1. - decay)
        error = image - predicted
        self.estimate = torch.where(fresh[:, None], image, torch.where(
            update[:, None], predicted + cfg.position_gain * error, self.estimate))
        self.estimate_velocity = torch.where(fresh[:, None], 0., torch.where(
            update[:, None], self.estimate_velocity * decay + cfg.velocity_gain * error / gap,
            self.estimate_velocity))
        self.age = torch.where(arrived, self.latency * CONTROL_DT, self.age)
        seen = self.age <= cfg.seen_timeout
        ahead = self.age.clamp_max(cfg.seen_timeout)[:, None]
        now = self.estimate + self.estimate_velocity * cfg.drag_time * (
            1. - torch.exp(-ahead / cfg.drag_time))
        return now, seen

    def _update_command(self):
        self.phase += 1
        origins = self._env.scene.env_origins[:, :2]
        robot_xy = self.robot.data.root_link_pos_w[:, :2]
        yaw = self.robot.data.heading_w
        ball_xy, seen = self._see(robot_xy, self.ball.data.root_link_pos_w[:, :2])
        goal = origins + self.goal_offset
        goal = goal + goal.new_tensor((GOAL_X + .08, 0.))
        ball = rotate(ball_xy - robot_xy, -yaw)
        target = self.planner.command(ball, rotate(goal - robot_xy, -yaw), seen)
        self.steering = self.steering + COMMAND_ALPHA * (target - self.steering)
        self._look(ball, seen)
        self.ball_inputs = ball_slots(ball, seen, self.planner.heading, self.planner.lateral)

    def _look(self, ball, seen):
        gaze = self.cfg.gaze
        reach = (ball.norm(dim=1) - gaze.camera_forward).clamp_min(.02)
        pitch = torch.atan2(torch.full_like(reach, gaze.camera_height - gaze.ball_radius), reach)
        pitch = (pitch + gaze.nominal).clamp(*gaze.pitch_limits)
        yaw = torch.atan2(ball[:, 1], ball[:, 0]).clamp(-gaze.yaw_limit, gaze.yaw_limit)
        low, high = gaze.scan_pitch
        scan = (low + high) / 2 + (high - low) / 2 * torch.sin(
            2 * math.pi * self.phase * CONTROL_DT / gaze.scan_period)
        self.head[:, 1] = torch.where(seen, pitch, scan)
        self.head[:, 2] = torch.where(seen, yaw, 0.)


@dataclass(kw_only=True)
class SoccerViewCfg(CommandTermCfg):
    """Expose another tensor of the soccer command under its own command name."""

    resampling_time_range: tuple = (1.e6, 1.e6)
    attribute: str

    def build(self, env):
        return SoccerView(self, env)


class SoccerView(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.width = {"head": 4, "ball_inputs": BALL_SLOTS}[cfg.attribute]

    @property
    def command(self):
        # The manager builds terms in order, so look the source up on use.
        return getattr(self._env.command_manager.get_term("twist"), self.cfg.attribute)

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids):
        pass

    def _update_command(self):
        pass
