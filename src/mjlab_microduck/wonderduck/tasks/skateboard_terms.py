"""MDP terms for skateboarding: push off, ride, brake and hold still.

Speeds are along the board and positive towards the robot's left, so a command
reads the same as walking to the left. Riding the other way round is the mirror
image, which lets training use the shared left-right symmetry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz, quat_mul

from mjlab_microduck.wonderduck.skateboard import session
from mjlab_microduck.wonderduck.skateboard.board import DECK, DECK_TOP, WHEEL_RADIUS, add_skateboard

# From the board's frame origin, the middle of the deck, to its top and to the floor.
TOP = DECK[2] / 2
FLOOR = TOP - DECK_TOP
MOMENTS = Path(__file__).resolve().parents[4] / "experiments/skateboard/pushing.npz"
HALF_SOLE = (.019, .023)  # Half a sole along the board and across it.


def skateboard_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.modelname = "skateboard"
    spec.compiler.degree = False
    add_skateboard(spec)
    return spec


def _finite(value: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(value, nan=0., posinf=0., neginf=0.)


def _in_board_frame(env, points: torch.Tensor) -> torch.Tensor:
    board = env.scene["board"].data
    offset = points - board.root_link_pos_w.unsqueeze(1)
    quat = board.root_link_quat_w.unsqueeze(1).expand(-1, points.shape[1], -1)
    return _finite(quat_apply_inverse(quat, offset))


def trunk_offset(env) -> torch.Tensor:
    return _in_board_frame(env, env.scene["robot"].data.root_link_pos_w.unsqueeze(1))[:, 0]


def ride_speed(env) -> torch.Tensor:
    return _finite(quat_apply_inverse(env.scene["board"].data.root_link_quat_w,
                                      env.scene["board"].data.root_link_lin_vel_w))[:, 0]


def feet_in_board_frame(env, asset_cfg) -> torch.Tensor:
    return _in_board_frame(env, env.scene["robot"].data.site_pos_w[:, asset_cfg.site_ids])


def board_up(env) -> torch.Tensor:
    """The board's own upward direction in the world."""
    quat = env.scene["board"].data.root_link_quat_w
    return _finite(quat_apply(quat, quat.new_tensor((0., 0., 1.)).expand(len(quat), 3)))


def board_state(env, asset_cfg) -> torch.Tensor:
    """What only the critic sees: trunk, feet, speed, turning and heading against the board, and the time."""
    board, plan = env.scene["board"].data, env.command_manager.get_term("twist")
    speed = quat_apply_inverse(board.root_link_quat_w, board.root_link_lin_vel_w)
    turning = quat_apply_inverse(board.root_link_quat_w, board.root_link_ang_vel_w)
    forward = quat_apply_inverse(board.root_link_quat_w, _forward(env.scene["robot"].data.root_link_quat_w))
    return torch.cat((
        5. * trunk_offset(env), 5. * feet_in_board_frame(env, asset_cfg).flatten(1), _finite(speed),
        .2 * _finite(turning), _finite(forward[:, :2]), .2 * plan.time_left.unsqueeze(-1)), dim=-1).clamp(-10., 10.)


def _forward(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(-1)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), dim=-1)


# --- the command ------------------------------------------------------------


class RideCommand(CommandTerm):
    """Speeds to ride at, with 0 now and then. Velocity slots are ``command``, the other ten ``extra``."""

    cfg: "RideCommandCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.wanted = torch.zeros(self.num_envs, 2, device=self.device)  # Speed and turn rate.
        self.since_go = torch.zeros(self.num_envs, device=self.device)
        self.since_change = torch.zeros(self.num_envs, device=self.device)
        self.inputs = torch.zeros(self.num_envs, 13, device=self.device)
        self.keep = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.speed_share = 0.  # Of the speed asked for, lately and over all robots.
        for name in ("speed_share", "left_over_speed"):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)
        self.left_over = 0.

    @property
    def command(self) -> torch.Tensor:
        return self.inputs[:, :3]

    @property
    def extra(self) -> torch.Tensor:
        return self.inputs[:, 3:]

    def begin(self, env_ids, since_go: torch.Tensor, pushing: torch.Tensor) -> None:
        """Called by the reset. Robots that start in the middle of a push go on to the left."""
        self.wanted[env_ids] = 0.
        self._draw(env_ids)
        # A duck that falls over at once gives few examples, so more tries begin with standing.
        standing = torch.rand(len(env_ids), device=self.device) < self.cfg.stand_first
        self.wanted[env_ids] *= ~standing[:, None]
        speed = self.wanted[env_ids, 0]
        low = session.LEAST_SPEED + (session.TOP_SPEED - session.LEAST_SPEED) * torch.rand_like(speed)
        self.wanted[env_ids, 0] = torch.where(pushing, low, speed)
        self.wanted[env_ids, 1] *= ~pushing
        self.since_go[env_ids] = since_go
        self.since_change[env_ids] = 0.
        self.keep[env_ids] = True  # The manager resamples after the reset: leave this one alone.
        self._refresh()

    def _draw(self, env_ids) -> None:
        count = len(env_ids)
        rand = lambda: torch.rand(count, device=self.device)
        before = self.wanted[env_ids, 0]
        # It brakes before it goes the other way.
        sign = torch.where(before == 0., torch.where(rand() < .5, -1., 1.), before.sign())
        speed = sign * (session.LEAST_SPEED + (session.TOP_SPEED - session.LEAST_SPEED) * rand())
        speed = speed * (rand() > self.cfg.stand_still)
        turn = session.MAX_CURVATURE * speed * (2 * rand() - 1) * (rand() > .3)
        self.since_go[env_ids] = torch.where(before == 0., 0., self.since_go[env_ids])
        self.wanted[env_ids] = torch.stack((speed, turn), dim=-1)
        self.since_change[env_ids] = 0.

    def _refresh(self) -> None:
        """The same numbers as ``session.command``, for all robots at once."""
        go = (self.wanted[:, 0] != 0.).float()
        beat = 2 * math.pi * self.since_go / session.BEAT
        self.inputs[:, 1:3] = self.wanted * go[:, None]
        self.inputs[:, 3], self.inputs[:, 4] = beat.sin() * go, beat.cos() * go

    def _update_metrics(self) -> None:
        speed, wanted = ride_speed(self._env), self.wanted[:, 0]
        settled = (wanted != 0.) & (self.since_change > 3.)
        if settled.any():
            share = (speed[settled] / wanted[settled]).clamp(-1., 2.).mean().item()
            self.speed_share += .01 * (share - self.speed_share)
        braked = (wanted == 0.) & (self.since_change > 2.5)
        if braked.any():
            self.left_over += .01 * (speed[braked].abs().mean().item() - self.left_over)
        self.metrics["speed_share"][:] = self.speed_share
        self.metrics["left_over_speed"][:] = self.left_over

    def _resample_command(self, env_ids) -> None:
        fresh = self.keep[env_ids]
        self.keep[env_ids] = False
        if (~fresh).any():
            self._draw(env_ids[~fresh])

    def _update_command(self) -> None:
        self.since_go += self._env.step_dt
        self.since_change += self._env.step_dt
        self._refresh()


@dataclass(kw_only=True)
class RideCommandCfg(CommandTermCfg):
    stand_still: float = .3
    stand_first: float = .4
    resampling_time_range: tuple[float, float] = field(default=(4., 7.))

    def build(self, env) -> RideCommand:
        return RideCommand(self, env)


def ride_inputs(env, first: int, size: int) -> torch.Tensor:
    return _plan(env).extra[:, first:first + size]


def _plan(env):
    return env.command_manager.get_term("twist")


# --- rewards ----------------------------------------------------------------


def track_ride_speed(env, std: float) -> torch.Tensor:
    """Right speed along the board. Part of it grows evenly, so that a first push already pays."""
    wanted, speed = env.command_manager.get_command("twist")[:, 1], ride_speed(env)
    progress = (speed * wanted.sign() / wanted.abs().clamp(min=.05)).clamp(-1., 1.) * (wanted != 0.)
    close = torch.exp(-((speed - wanted) / std).square())
    return close + progress


def track_ride_turn(env, std: float) -> torch.Tensor:
    turning = _finite(env.scene["board"].data.root_link_ang_vel_w[:, 2])
    wanted = env.command_manager.get_command("twist")[:, 2]
    return torch.exp(-((turning - wanted) / std).square())


def _near(distance: torch.Tensor, std: float) -> torch.Tensor:
    """Sharp at the goal, but still felt from beside the board."""
    return .5 * torch.exp(-(distance / std).square()) + .5 * torch.exp(-distance / (2.5 * std))


def over_board(env, std: float) -> torch.Tensor:
    near = _near(trunk_offset(env)[:, :2].norm(dim=-1), std)
    return near


def push_time(env) -> torch.Tensor:
    """1 while the rear foot should push: in its part of the beat, and only if the board is too slow."""
    plan = _plan(env)
    wanted = plan.command[:, 1]
    slow = ride_speed(env) * wanted.sign() < wanted.abs() - .04
    beat = torch.remainder(torch.atan2(plan.extra[:, 0], plan.extra[:, 1]) / (2 * math.pi), 1.)
    return ((wanted != 0.) & slow & (beat < session.PUSHING)).float()


def _rear(env) -> torch.Tensor:
    """Weight of the left and right foot as the rear one: rolling left, that is the right foot."""
    left = env.command_manager.get_command("twist")[:, 1] < 0.
    return torch.stack((left, ~left), dim=-1).float()


def feet_on_deck(env, asset_cfg, stance: float, std: float) -> torch.Tensor:
    """1 with both soles on their spots. A foot that should push is left out."""
    feet = feet_in_board_frame(env, asset_cfg)
    spots = feet.new_tensor(((stance, 0., TOP), (-stance, 0., TOP)))
    placed = _near((feet - spots).norm(dim=-1), std)
    pushing = push_time(env)[:, None] * _rear(env)
    return (placed * (1. - pushing)).mean(-1)


def beside_deck(feet: torch.Tensor) -> torch.Tensor:
    """From 0 for a sole on the middle line of the deck to 1 for one that clears its edge."""
    outside = torch.maximum(feet[..., 0].abs() - DECK[0] / 2 - HALF_SOLE[0],
                            feet[..., 1].abs() - DECK[1] / 2 - HALF_SOLE[1])
    return (1. + outside / (DECK[1] / 2 + HALF_SOLE[1])).clamp(0., 1.)


def push_with_rear_foot(env, asset_cfg, speed: float) -> torch.Tensor:
    """The rear foot leaves the deck, reaches the floor and goes backwards against the board.

    Each of these pays a little by itself, so that the push can be found bit by bit. A foot
    that only rests on the floor must not pay, or the duck parks.
    """
    feet = feet_in_board_frame(env, asset_cfg)
    down = (1. - (feet[..., 2] - FLOOR) / DECK_TOP).clamp(0., 1.)
    robot, board = env.scene["robot"].data, env.scene["board"].data
    moving = robot.site_lin_vel_w[:, asset_cfg.site_ids] - board.root_link_lin_vel_w.unsqueeze(1)
    along = quat_apply_inverse(board.root_link_quat_w.unsqueeze(1).expand(-1, 2, -1), moving)[..., 0]
    backwards = -_finite(along) * env.command_manager.get_command("twist")[:, 1:2].sign()
    touching = down.square().square()
    stroke = beside_deck(feet) * (.05 + .05 * down + .9 * touching * (backwards / speed).clamp(0., 1.))
    return push_time(env) * (stroke * _rear(env)).sum(-1)


def _braking(env) -> torch.Tensor:
    """Asked to stop and still rolling. Not for long, or the duck rolls on to put off standing up."""
    plan = _plan(env)
    return (plan.wanted[:, 0] == 0.) & (ride_speed(env).abs() > .05) & (plan.since_change < 2.5)


def resting_foot(env, asset_cfg, height: float) -> torch.Tensor:
    """How many feet are down on the floor without need. Only the rear one may be, to push or to brake."""
    soles = env.scene["robot"].data.site_pos_w[:, asset_cfg.site_ids, 2] - env.scene.env_origins[:, 2:3]
    braking = _braking(env)
    needed = torch.maximum(push_time(env)[:, None] * _rear(env), braking.float()[:, None])
    return ((_finite(soles) < height) * (1. - needed)).sum(-1)


def crouching(env, head_cfg, trunk_height: float, head_height: float) -> torch.Tensor:
    """From 0 with trunk and head high enough to 2 with both down by the floor."""
    robot, floor = env.scene["robot"].data, env.scene.env_origins[:, 2]
    trunk = _finite(robot.root_link_pos_w[:, 2]) - floor
    head = _finite(robot.body_link_pos_w[:, head_cfg.body_ids, 2].amin(-1)) - floor
    return ((trunk_height - trunk) / .035).clamp(0., 1.) + ((head_height - head) / .1).clamp(0., 1.)


def slouching(env, asset_cfg, head_cfg, height: float, trunk_height: float, head_height: float) -> torch.Tensor:
    """Holding still any other way than upright with both feet on the board."""
    parked = (_plan(env).wanted[:, 0] == 0.) & ~_braking(env)
    return parked * (resting_foot(env, asset_cfg, height) + crouching(env, head_cfg, trunk_height, head_height))


def off_the_board(env, asset_cfg) -> torch.Tensor:
    """1 with both soles flat on the floor and clear of the deck."""
    feet = feet_in_board_frame(env, asset_cfg)
    height = (env.scene["robot"].data.site_pos_w[:, asset_cfg.site_ids, 2] - env.scene.env_origins[:, 2:3]).clamp(min=0.)
    return (beside_deck(feet) * torch.exp(-((_finite(height) - .004).clamp(min=0.) / .015).square())).amin(-1)


def restless(env) -> torch.Tensor:
    """Moving about when asked to hold still, once there was time to brake."""
    robot, plan = env.scene["robot"].data, _plan(env)
    speed = _finite(robot.root_link_lin_vel_w[:, :2]).norm(dim=-1) + .1 * _finite(robot.root_link_ang_vel_w).norm(dim=-1)
    return ((plan.wanted[:, 0] == 0.) & (plan.since_change > 2.5)) * speed.clamp(max=1.)


def look_ahead(env, asset_cfg, angle: float, std: float) -> torch.Tensor:
    """Turn the head to where the board is going, as skaters do."""
    yaw = env.scene["robot"].data.joint_pos[:, asset_cfg.joint_ids].squeeze(-1)
    goal = angle * torch.tanh(env.command_manager.get_command("twist")[:, 1] / .1)
    return torch.exp(-((yaw - goal) / std).square())


# --- termination ------------------------------------------------------------


def fell(env, asset_cfg, head_cfg, max_tilt_deg: float, min_height: float, min_head_height: float) -> torch.Tensor:
    """Tipped over, sat down, put its head down, flipped the board, or came off it.

    Without the rule for the head, the policy learns to prop itself up with it.
    """
    robot = env.scene["robot"].data
    height = _finite(robot.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2])
    head = robot.body_link_pos_w[:, head_cfg.body_ids, 2].amin(-1) - env.scene.env_origins[:, 2]
    offset = trunk_offset(env).abs()
    return ((-_finite(robot.projected_gravity_b)[:, 2] < math.cos(math.radians(max_tilt_deg)))
            | (height < min_height) | (_finite(head) < min_head_height) | (offset[:, 0] > session.MAX_ALONG) | (offset[:, 1] > session.MAX_ACROSS)
            | (board_up(env)[:, 2] < math.cos(math.radians(session.FLIPPED)))
            | (off_the_board(env, asset_cfg) > .5))


# --- reset ------------------------------------------------------------------


@lru_cache(maxsize=2)
def moments(device: str, path: Path = MOMENTS) -> dict[str, torch.Tensor]:
    """States of a duck in the middle of a push to its left, seen from the board's own heading."""
    with np.load(path) as saved:
        return {name: torch.from_numpy(saved[name].astype(np.float32)).to(device) for name in saved.files}


def _put(env, env_ids, chosen, moment, heading) -> None:
    """Put robots ``env_ids[chosen]`` into the moments ``moment`` of the library."""
    library, ids = moments(str(env.device)), env_ids[chosen]
    pick = moment[chosen]
    zero = torch.zeros(len(ids), device=env.device)
    turn = quat_from_euler_xyz(zero, zero, heading[chosen])
    for name in ("robot", "board"):
        entity, pose, speed = env.scene[name], library[f"{name}_pose"][pick], library[f"{name}_velocity"][pick]
        place = quat_apply(turn, pose[:, :3]) + env.scene.env_origins[ids]
        quat = quat_mul(turn, pose[:, 3:])
        entity.write_root_link_pose_to_sim(torch.cat((place, quat / quat.norm(dim=-1, keepdim=True)), -1), env_ids=ids)
        entity.write_root_link_velocity_to_sim(
            torch.cat((quat_apply(turn, speed[:, :3]), quat_apply(turn, speed[:, 3:])), -1), env_ids=ids)
        entity.write_joint_state_to_sim(library[f"{name}_joints"][pick], library[f"{name}_joint_velocity"][pick], env_ids=ids)
    action = library["action"][pick]
    manager = getattr(env, "action_manager", None)
    if manager is not None:  # What the policy remembers asking for.
        for name in ("_action", "_prev_action", "_prev_prev_action"):
            getattr(manager, name)[ids] = action


def reset_on_board(env, env_ids, pushing: float, root_height: float, foot_forward: float, xy_noise: float,
                   yaw_noise: float, tilt_noise_deg: float, joint_noise: float) -> None:
    """Stand on the board, at rest or rolling, or for a share ``pushing`` be in the middle of a push.

    Those let the end of a push be practised before its beginning works.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    count, device = len(env_ids), env.device

    def noise(*shape):
        return 2. * torch.rand(*shape, device=device) - 1.

    robot, board = env.scene["robot"], env.scene["board"]
    plan = _plan(env)
    half_way = torch.rand(count, device=device) < pushing
    since_go, moment = torch.zeros(count, device=device), None
    if pushing > 0.:
        clock = moments(str(device))["clock"]
        moment = torch.randint(len(clock), (count,), device=device)
        since_go = torch.where(half_way, clock[moment], since_go)
    plan.begin(env_ids, since_go, half_way)

    origin = env.scene.env_origins[env_ids]
    heading = math.pi * noise(count)
    level = torch.zeros_like(heading)
    along = torch.stack((heading.cos(), heading.sin(), level), dim=-1)
    # Half of them roll already. When asked to stand still they have something to brake.
    wanted = plan.wanted[env_ids, 0]
    speed = torch.where(wanted == 0., session.TOP_SPEED * noise(count), 1.2 * wanted * torch.rand(count, device=device))
    speed = speed * (torch.rand(count, device=device) < .5)
    velocity = torch.cat((speed[:, None] * along, torch.zeros(count, 3, device=device)), dim=-1)

    position = origin + origin.new_tensor((0., 0., DECK_TOP - TOP + .0005))
    board.write_root_link_pose_to_sim(torch.cat((position, quat_from_euler_xyz(level, level, heading)), -1), env_ids=env_ids)
    board.write_root_link_velocity_to_sim(velocity, env_ids=env_ids)
    joints = torch.zeros(count, board.num_joints, device=device)
    spin = joints.clone()
    for index, name in enumerate(board.joint_names):
        if name.endswith("_wheel"):
            spin[:, index] = speed / WHEEL_RADIUS
    board.write_joint_state_to_sim(joints, spin, env_ids=env_ids)

    yaw = heading - math.pi / 2 + yaw_noise * noise(count)
    facing = torch.stack((yaw.cos(), yaw.sin(), level), dim=-1)
    place = origin - foot_forward * facing + origin.new_tensor((0., 0., DECK_TOP + root_height + .002))
    place[:, :2] += xy_noise * noise(count, 2)
    tilt = math.radians(tilt_noise_deg) * noise(count, 2)
    quat = quat_from_euler_xyz(tilt[:, 0], tilt[:, 1], yaw)
    robot.write_root_link_pose_to_sim(torch.cat((place, quat), -1), env_ids=env_ids)
    robot.write_root_link_velocity_to_sim(velocity, env_ids=env_ids)
    joints = robot.data.default_joint_pos[env_ids].clone()
    joints += joint_noise * noise(*joints.shape)
    limits = robot.data.soft_joint_pos_limits[env_ids]
    joints = joints.clamp(limits[..., 0], limits[..., 1])
    robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=env_ids)
    if half_way.any():
        _put(env, env_ids, half_way, moment, heading)
