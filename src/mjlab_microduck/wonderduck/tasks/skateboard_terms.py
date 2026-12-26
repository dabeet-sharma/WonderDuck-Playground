"""MDP terms for riding a skateboard sideways.

Speeds are along the board and positive towards the robot's left, so a command
reads the same as walking to the left. Riding the other way round is the mirror
image, which lets training use the shared left-right symmetry.
"""

from __future__ import annotations

import math

import mujoco
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_from_euler_xyz

from mjlab_microduck.wonderduck.skateboard.board import DECK, DECK_TOP, WHEEL_RADIUS, add_skateboard

# From the board's frame origin, the middle of the deck, to its top.
TOP = DECK[2] / 2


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


def board_state(env) -> torch.Tensor:
    """What only the critic sees: trunk offset (3), speed (3) and turning (3) in the board's frame."""
    board = env.scene["board"].data
    speed = quat_apply_inverse(board.root_link_quat_w, board.root_link_lin_vel_w)
    turning = quat_apply_inverse(board.root_link_quat_w, board.root_link_ang_vel_w)
    return torch.cat((5. * trunk_offset(env), _finite(speed), .2 * _finite(turning)), dim=-1)


def zero_pad(env, size: int) -> torch.Tensor:
    """Keep the shared 61-value observation layout for unused command slots."""
    return torch.zeros(env.num_envs, size, device=env.device)


# --- rewards ----------------------------------------------------------------


def track_ride_speed(env, std: float) -> torch.Tensor:
    error = ride_speed(env) - env.command_manager.get_command("twist")[:, 1]
    return torch.exp(-(error / std).square())


def track_ride_turn(env, std: float) -> torch.Tensor:
    turning = _finite(env.scene["board"].data.root_link_ang_vel_w[:, 2])
    return torch.exp(-((turning - env.command_manager.get_command("twist")[:, 2]) / std).square())


def over_board(env, std: float) -> torch.Tensor:
    return torch.exp(-trunk_offset(env)[:, :2].square().sum(-1) / std**2)


def feet_on_deck(env, asset_cfg, stance: float, std: float) -> torch.Tensor:
    """1 with both soles on their spots. One foot off, to push, still keeps half."""
    feet = _in_board_frame(env, env.scene["robot"].data.site_pos_w[:, asset_cfg.site_ids])
    spots = feet.new_tensor(((stance, 0., TOP), (-stance, 0., TOP)))
    return torch.exp(-(feet - spots).square().sum(-1) / std**2).mean(-1)


def look_ahead(env, asset_cfg, angle: float, std: float) -> torch.Tensor:
    """Turn the head to where the board is going, as skaters do."""
    yaw = env.scene["robot"].data.joint_pos[:, asset_cfg.joint_ids].squeeze(-1)
    goal = angle * torch.tanh(env.command_manager.get_command("twist")[:, 1] / .1)
    return torch.exp(-((yaw - goal) / std).square())


# --- termination ------------------------------------------------------------


def fell_off(env, max_tilt_deg: float, max_offset: float, min_height: float) -> torch.Tensor:
    gravity = _finite(env.scene["robot"].data.projected_gravity_b)
    offset = trunk_offset(env)
    return ((-gravity[:, 2] < math.cos(math.radians(max_tilt_deg)))
            | (offset[:, :2].norm(dim=-1) > max_offset) | (offset[:, 2] < min_height))


# --- reset ------------------------------------------------------------------


def reset_on_board(env, env_ids, root_height: float, foot_forward: float, max_speed: float,
                   xy_noise: float, yaw_noise: float, tilt_noise_deg: float, joint_noise: float) -> None:
    """Stand the robot sideways on the deck, with the board at rest or already rolling."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    count, device = len(env_ids), env.device

    def noise(*shape):
        return 2. * torch.rand(*shape, device=device) - 1.

    robot, board = env.scene["robot"], env.scene["board"]
    origin = env.scene.env_origins[env_ids]
    heading = math.pi * noise(count)
    level = torch.zeros_like(heading)
    along = torch.stack((heading.cos(), heading.sin(), level), dim=-1)
    # About a third start at rest, and the rest in either direction.
    speed = max_speed * noise(count) * (torch.rand(count, device=device) > .3)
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
