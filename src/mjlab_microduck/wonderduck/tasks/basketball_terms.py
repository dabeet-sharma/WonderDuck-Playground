"""Ball model and MDP terms for balancing the WonderDuck on a basketball.

The reward terms, fall test and fading ball/robot assist follow the basketball
experiment of Microduck Playground (Copyright 2026 Hannes von Essen / Vottivott,
Apache-2.0, https://github.com/Vottivott/microduck-playground). Changes here:
the ball has the inertia of a hollow shell, its friction can be randomized, and
spawn height and foot distance use the WonderDuck's own geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np
import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz

BALL_RADIUS = 0.12  # Size 7 basketball.
BALL_MASS = 0.62
BALL_FRICTION = (1.0, 0.01, 0.001)


# --- ball -------------------------------------------------------------------


def _basketball_texture(size: int = 256) -> np.ndarray:
    """Paint the panel seams on a cube map, so the sphere needs no mesh file."""
    axis = (np.arange(size) + 0.5) / size * 2.0 - 1.0
    u, v = np.meshgrid(axis, axis)
    one = np.ones_like(u)
    faces = [(one, -v, -u), (-one, -v, u), (u, one, v), (u, -one, -v), (u, -v, one), (-u, -v, -one)]
    image = np.empty((6 * size, size, 3), dtype=np.uint8)
    for index, face in enumerate(faces):
        x, y, z = np.stack(face) / np.linalg.norm(np.stack(face), axis=0)
        # Two great circles, and one curve on each side of the ball.
        distance = np.minimum.reduce([np.abs(x), np.abs(y), np.abs(np.abs(x) - 0.55 - 0.45 * z * z)])
        image[index * size:(index + 1) * size] = np.where(
            (distance < 0.025)[..., None], (30, 24, 20), (214, 103, 38))
    return image


def basketball_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.modelname = "ball"
    image = _basketball_texture()
    texture = spec.add_texture(name="basketball", type=mujoco.mjtTexture.mjTEXTURE_CUBE)
    texture.height, texture.width, texture.nchannel = image.shape
    texture.data = image.tobytes()
    material = spec.add_material(name="basketball", specular=0.15, shininess=0.15)
    layers = list(material.textures)
    layers[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = "basketball"
    material.textures = layers

    body = spec.worldbody.add_body(name="ball", pos=[0.0, 0.0, BALL_RADIUS])
    body.add_freejoint()
    geom = body.add_geom(name="ball_sphere", type=mujoco.mjtGeom.mjGEOM_SPHERE)
    geom.size = [BALL_RADIUS, 0.0, 0.0]
    geom.mass = BALL_MASS
    # An inflated ball is a shell: 2/3 m r^2 instead of 2/5 m r^2.
    geom.typeinertia = mujoco.mjtGeomInertia.mjINERTIA_SHELL
    geom.material = "basketball"
    geom.friction = list(BALL_FRICTION)
    geom.priority = 2  # The feet use 1, so the ball's friction decides both contacts.
    geom.condim = 4
    geom.contype = geom.conaffinity = 1
    return spec


# --- shared state -----------------------------------------------------------


@dataclass
class BasketballState:
    hold: torch.Tensor  # 1: ball and robot fully assisted. 0: no assist.
    level: torch.Tensor
    anchor: torch.Tensor


def _state(env) -> BasketballState:
    state = getattr(env, "_wonderduck_basketball", None)
    if state is None:
        state = env._wonderduck_basketball = BasketballState(
            hold=torch.zeros(env.num_envs, device=env.device),
            level=torch.zeros(env.num_envs, dtype=torch.long, device=env.device),
            anchor=torch.zeros(env.num_envs, 3, device=env.device))
    return state


def _finite(value: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)


def _root_from_ball(env) -> torch.Tensor:
    return _finite(env.scene["robot"].data.root_link_pos_w - env.scene["ball"].data.root_link_pos_w)


def trunk_tilt(env) -> torch.Tensor:
    gravity = _finite(env.scene["robot"].data.projected_gravity_b)
    return torch.acos((-gravity[:, 2]).clamp(-1.0, 1.0))


# --- observations -----------------------------------------------------------


def zero_pad(env, size: int) -> torch.Tensor:
    """Keep the shared 61-value observation layout for unused command slots."""
    return torch.zeros(env.num_envs, size, device=env.device)


def ball_state(env) -> torch.Tensor:
    """Ball position (3), horizontal velocity (2) and roll rate (1), body frame."""
    ball = env.scene["ball"].data
    quat = env.scene["robot"].data.root_link_quat_w
    position = quat_apply_inverse(quat, -_root_from_ball(env))
    velocity = quat_apply_inverse(quat, _finite(ball.root_link_lin_vel_w))
    spin = quat_apply_inverse(quat, _finite(ball.root_link_ang_vel_w))
    return _finite(torch.cat((3.0 * position, velocity[:, :2], 0.2 * spin[:, 1:2]), dim=-1))


# --- rewards ----------------------------------------------------------------


def upright(env, std: float) -> torch.Tensor:
    gravity = _finite(env.scene["robot"].data.projected_gravity_b)
    return torch.exp(-gravity[:, :2].square().sum(-1) / std**2)


def centered(env, std: float) -> torch.Tensor:
    return torch.exp(-_root_from_ball(env)[:, :2].square().sum(-1) / std**2)


def feet_on_ball(env, asset_cfg, sole_gap: float, std: float) -> torch.Tensor:
    """Mean over the feet: 1 when a sole rests on the ball, near 0 when lifted."""
    feet = env.scene[asset_cfg.name].data.site_pos_w[:, asset_cfg.site_ids]
    center = env.scene["ball"].data.root_link_pos_w[:, None]
    gap = _finite(torch.linalg.norm(feet - center, dim=-1)) - BALL_RADIUS - sole_gap
    return torch.exp(-gap.square() / std**2).mean(-1)


def standing_height(env, root_height: float, std: float) -> torch.Tensor:
    error = _root_from_ball(env)[:, 2] - BALL_RADIUS - root_height
    return torch.exp(-error.square() / std**2)


def ball_speed_l2(env) -> torch.Tensor:
    return _finite(env.scene["ball"].data.root_link_lin_vel_w[:, :2]).square().sum(-1).clamp(max=10.0)


def turn_error_l2(env, command_name: str, limit: float) -> torch.Tensor:
    """Squared error of the turning speed.

    The exponential tracking reward is flat far from its target, so on its own
    it cannot tell a policy that wobbles at 1.5 rad/s which way to improve.
    """
    command = env.command_manager.get_command(command_name)
    actual = _finite(env.scene["robot"].data.root_link_ang_vel_b[:, 2])
    return (command[:, 2] - actual).square().clamp(max=limit**2)


def speed_error_l2(env, command_name: str, limit: float) -> torch.Tensor:
    """Squared error of the forward and sideways speed, for the same reason."""
    command = env.command_manager.get_command(command_name)
    actual = _finite(env.scene["robot"].data.root_link_lin_vel_b[:, :2])
    return (command[:, :2] - actual).square().sum(-1).clamp(max=limit**2)


# --- termination ------------------------------------------------------------


def fell_off(env, max_tilt_deg: float, min_height: float, max_offset: float) -> torch.Tensor:
    offset = _root_from_ball(env)
    return ((offset[:, 2] < BALL_RADIUS + min_height)
            | (torch.linalg.norm(offset[:, :2], dim=-1) > max_offset)
            | (trunk_tilt(env) > math.radians(max_tilt_deg)))


# --- reset ------------------------------------------------------------------


def reset_on_ball(env, env_ids, root_height: float, xy_noise: float,
                  tilt_noise_deg: float, joint_noise: float) -> None:
    """Rest the ball on the floor and stand the robot on top, facing anywhere."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    count, device = len(env_ids), env.device

    def noise(*shape):
        return 2.0 * torch.rand(*shape, device=device) - 1.0

    robot, ball = env.scene["robot"], env.scene["ball"]
    origin = env.scene.env_origins[env_ids]
    still = torch.zeros(count, 6, device=device)
    anchor = origin + origin.new_tensor((0.0, 0.0, BALL_RADIUS))
    identity = origin.new_tensor((1.0, 0.0, 0.0, 0.0)).expand(count, 4)
    ball.write_root_link_pose_to_sim(torch.cat((anchor, identity), -1), env_ids=env_ids)
    ball.write_root_link_velocity_to_sim(still, env_ids=env_ids)
    _state(env).anchor[env_ids] = anchor

    tilt = math.radians(tilt_noise_deg) * noise(count, 2)
    quat = quat_from_euler_xyz(tilt[:, 0], tilt[:, 1], math.pi * noise(count))
    position = origin + origin.new_tensor((0.0, 0.0, 2.0 * BALL_RADIUS + root_height + 0.001))
    position[:, :2] += xy_noise * noise(count, 2)
    robot.write_root_link_pose_to_sim(torch.cat((position, quat), -1), env_ids=env_ids)
    robot.write_root_link_velocity_to_sim(still, env_ids=env_ids)
    joints = robot.data.default_joint_pos[env_ids].clone()
    joints += joint_noise * noise(*joints.shape)
    limits = robot.data.soft_joint_pos_limits[env_ids]
    joints = joints.clamp(limits[..., 0], limits[..., 1])
    robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=env_ids)


# --- fading assist ----------------------------------------------------------


@dataclass(kw_only=True)
class BallAssistCfg(ActionTermCfg):
    """Zero-width action that steadies ball and trunk while balance is learned.

    At level 1 the ball is nearly pinned and springs hold the trunk upright over
    it. All forces scale with the level and are absent at 0, the evaluated case.
    """

    entity_name: str = "ball"
    levels: tuple[float, ...] = (0.0,)
    ball_stiffness: float = 400.0
    ball_damping: float = 20.0
    ball_spin_damping: float = 0.2
    trunk_stiffness: float = 40.0
    trunk_damping: float = 4.0
    trunk_tilt_stiffness: float = 3.0
    trunk_tilt_damping: float = 0.08

    def build(self, env):
        return BallAssist(self, env)


class BallAssist(ActionTerm):
    cfg: BallAssistCfg

    def __init__(self, cfg: BallAssistCfg, env):
        super().__init__(cfg, env)
        self._raw = torch.zeros(self.num_envs, 0, device=self.device)
        self._up = torch.tensor((0.0, 0.0, 1.0), device=self.device).expand(self.num_envs, 3)
        self._enabled = any(level != 0.0 for level in cfg.levels)
        self._wrenches = None
        _state(env).hold[:] = cfg.levels[0]

    @property
    def action_dim(self) -> int:
        return 0

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw

    def process_actions(self, actions: torch.Tensor) -> None:
        del actions
        if not self._enabled:
            return
        cfg, state = self.cfg, _state(self._env)
        ball, robot = self._env.scene["ball"], self._env.scene["robot"]
        hold = state.hold[:, None]
        ball_pos = _finite(ball.data.root_link_pos_w)
        spring = -cfg.ball_stiffness * (ball_pos - state.anchor)
        spring[:, 2] = 0.0  # The floor carries the ball.
        ball_force = hold * (spring - cfg.ball_damping * _finite(ball.data.root_link_lin_vel_w))
        ball_torque = -hold * cfg.ball_spin_damping * _finite(ball.data.root_link_ang_vel_w)
        trunk_up = quat_apply(robot.data.root_link_quat_w, self._up)
        trunk_force = -hold * (cfg.trunk_stiffness * _root_from_ball(self._env)
                               + cfg.trunk_damping * _finite(robot.data.root_link_lin_vel_w))
        trunk_force[:, 2] = 0.0
        trunk_torque = hold * (cfg.trunk_tilt_stiffness * torch.cross(_finite(trunk_up), self._up, dim=-1)
                               - cfg.trunk_tilt_damping * _finite(robot.data.root_link_ang_vel_w))
        self._wrenches = ((ball, ball_force, ball_torque), (robot, trunk_force, trunk_torque))

    def apply_actions(self) -> None:
        for entity, force, torque in self._wrenches or ():
            entity.write_external_wrench_to_sim(force[:, None], torque[:, None], body_ids=[0])


def assist_curriculum(env, env_ids, levels, promote_s: float, demote_s: float) -> torch.Tensor:
    """Lower the assist after a long episode and raise it after a quick fall."""
    state = _state(env)
    duration = env.episode_length_buf[env_ids].float() * env.step_dt
    # The first reset has no episode behind it and must not count as a fall.
    step = (duration >= promote_s).long() - ((duration > 0.0) & (duration < demote_s)).long()
    state.level[env_ids] = (state.level[env_ids] + step).clamp(0, len(levels) - 1)
    state.hold[env_ids] = torch.tensor(levels, device=env.device)[state.level[env_ids]]
    return state.level.float().mean()
