"""Phase command, resets, rewards and symmetry for the WonderDuck headstand.

The phase command reproduces ``RollPhase::headstand()`` from the robot runtime
(``duck-control/src/roll_phase.rs`` in Hiwonder/wonderduck). The robot feeds the
policy exactly these three numbers, so any change here breaks deployment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math

import mujoco
import torch
import warp as wp
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from tensordict import TensorDict

from mjlab_microduck.tasks.symmetry import microduck_vel_symmetry

from ..headstand_pose import MOTION_FILE
from .stand_ground_reset import GroundedReset

HEAD_SENSOR = "head_ground_contact"
OTHER_SENSOR = "other_ground_contact"

COMPLETION_ANGLE = math.radians(170.0)
COMPLETION_ALIGNMENT = math.cos(math.radians(30.0))
SAGITTAL_LIMIT = 0.5

# Joint targets the runtime writes into the action history when the skill
# starts (``Controller::start_skill`` in robotd/src/control.rs).
RUNTIME_SETTLED_TARGETS = {
    "left_hip_yaw": -0.019880, "left_hip_roll": -0.084759, "left_hip_pitch": -0.389621,
    "left_knee": -0.041503, "left_ankle": 0.356091,
    "neck_pitch": 0.285178, "head_pitch": 0.428532, "head_yaw": -0.008422, "head_roll": 0.001141,
    "right_hip_yaw": 0.031818, "right_hip_roll": 0.087306, "right_hip_pitch": 0.393430,
    "right_knee": 0.010875, "right_ankle": -0.382988,
}

# Observation index of the completion flag inside the 61-D actor observation.
_COMPLETED_OBS = 49


def gravity_from_quaternion(quaternion: torch.Tensor) -> torch.Tensor:
    """World down expressed in the body frame, for (w, x, y, z) quaternions."""
    w, x, y, z = quaternion.unbind(-1)
    return torch.stack([
        -2.0 * (x * z - w * y),
        -2.0 * (y * z + w * x),
        -(1.0 - 2.0 * (x * x + y * y)),
    ], dim=-1)


def body_pitch(gravity: torch.Tensor) -> torch.Tensor:
    """0 when standing, +pi/2 face down, pi when inverted."""
    return torch.atan2(gravity[..., 0], -gravity[..., 2])


@dataclass
class HeadstandPhase:
    """Batched port of the runtime's inverted-goal ``RollPhase``."""

    angle: torch.Tensor
    previous_pitch: torch.Tensor
    inverted: torch.Tensor
    completed: torch.Tensor

    @classmethod
    def create(cls, count: int, device) -> "HeadstandPhase":
        zero = torch.zeros(count, device=device)
        return cls(zero.clone(), torch.full_like(zero, float("nan")),
                   zero.bool(), zero.bool())

    def reset(self, ids, angle: torch.Tensor | float = 0.0) -> None:
        self.angle[ids] = angle
        self.previous_pitch[ids] = float("nan")
        self.inverted[ids] = False
        self.completed[ids] = False

    def update(self, gravity: torch.Tensor) -> None:
        pitch = body_pitch(gravity)
        delta = torch.remainder(pitch - self.previous_pitch + math.pi, 2.0 * math.pi) - math.pi
        delta = torch.nan_to_num(delta, nan=0.0)
        self.previous_pitch.copy_(pitch)
        sagittal = gravity[:, 1].abs() <= SAGITTAL_LIMIT
        running = ~self.completed
        self.angle += delta * (running & ((delta <= 0.0) | sagittal))
        self.inverted |= running & sagittal & (gravity[:, 2] > 0.5)
        self.completed |= (running & self.inverted & sagittal
                           & (self.angle >= COMPLETION_ANGLE)
                           & (gravity[:, 2] >= COMPLETION_ALIGNMENT))

    def command(self) -> torch.Tensor:
        progress = (self.angle / (2.0 * math.pi)).clamp(0.0, 1.0)
        return torch.stack([progress, self.completed.float(), torch.zeros_like(progress)], dim=-1)


class HeadstandPhaseCommand(CommandTerm):
    """Feed the runtime phase to the policy and track paid progress."""

    cfg: "HeadstandPhaseCommandCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.phase = HeadstandPhase.create(self.num_envs, self.device)
        self.frontier = torch.zeros(self.num_envs, device=self.device)
        self.progress = torch.zeros(self.num_envs, device=self.device)
        self.held_s = torch.zeros(self.num_envs, device=self.device)
        self.longest_s = torch.zeros(self.num_envs, device=self.device)
        self.metrics["longest_hold_s"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["completed"] = torch.zeros(self.num_envs, device=self.device)
        self._settled = torch.tensor(
            [RUNTIME_SETTLED_TARGETS[name] for name in self.robot.joint_names],
            device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.phase.command()

    def _update_metrics(self) -> None:
        held = headstand_support(self._env) & (
            self.robot.data.projected_gravity_b[:, 2] >= COMPLETION_ALIGNMENT)
        self.held_s = torch.where(held, self.held_s + self._env.step_dt, 0.0)
        self.longest_s = torch.maximum(self.longest_s, self.held_s)
        self.metrics["longest_hold_s"][:] = self.longest_s
        self.metrics["completed"][:] = self.phase.completed.float()

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        # Derived quantities are stale during a reset, so read qpos directly.
        address = self.robot.indexing.free_joint_q_adr
        quaternion = self._env.sim.data.qpos[env_ids][:, address][:, 3:7]
        pitch = torch.remainder(body_pitch(gravity_from_quaternion(quaternion)), 2.0 * math.pi)
        # A standing start leaning slightly backwards is still at zero.
        pitch = torch.where(pitch > 1.5 * math.pi, 0.0, pitch)
        started = pitch > math.radians(20.0)
        self.phase.reset(env_ids, torch.where(started, pitch, 0.0))
        self.frontier[env_ids] = self.phase.angle[env_ids]
        self.progress[env_ids] = 0.0
        self.held_s[env_ids] = 0.0
        self.longest_s[env_ids] = 0.0
        # Match the runtime's action history on the first policy step.
        manager = getattr(self._env, "action_manager", None)
        if manager is not None:
            home = self.robot.data.default_joint_pos[env_ids]
            measured = self._env.sim.data.qpos[env_ids][:, self.robot.indexing.joint_q_adr]
            seed = torch.where(started[:, None], measured, self._settled) - home
            manager._action[env_ids] = seed
            manager._prev_action[env_ids] = seed
            manager._prev_prev_action[env_ids] = seed

    def _update_command(self) -> None:
        gravity = torch.nan_to_num(self.robot.data.projected_gravity_b, nan=0.0)
        self.phase.update(gravity)
        goal = self.cfg.goal_angle
        reached = torch.maximum(self.frontier, self.phase.angle.clamp(max=goal))
        gain = (reached - self.frontier).clamp(max=self.cfg.max_paid_rate * self._env.step_dt)
        self.frontier = reached
        self.progress = gain / (self._env.step_dt * goal)


@dataclass(kw_only=True)
class HeadstandPhaseCommandCfg(CommandTermCfg):
    goal_angle: float = COMPLETION_ANGLE
    max_paid_rate: float = 4.0
    resampling_time_range: tuple[float, float] = field(default=(1.0e9, 1.0e9))

    def build(self, env) -> HeadstandPhaseCommand:
        return HeadstandPhaseCommand(self, env)


class HeadstandReset(GroundedReset):
    """Start standing, part-way over, along a found tip-over, or on the head.

    Later starts teach the balance first; the standing start is the one the
    robot really uses. Every start is placed on the floor before stepping.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        motion = json.loads(MOTION_FILE.read_text())
        frames = torch.tensor(motion["frames"], device=env.device)
        order = [motion["joints"].index(name) for name in env.scene["robot"].joint_names]
        self._motion_height, self._motion_quat = frames[:, 0], frames[:, 1:5]
        self._motion_joints = frames[:, 5:19][:, order]
        self._motion_root_vel = frames[:, 19:25]
        self._motion_joint_vel = frames[:, 25:39][:, order]

    def __call__(self, env, env_ids, *, standing_prob, tipping_prob, motion_prob, goal_pose, goal_pitch,
                 tipping_pitch_range=(math.radians(50.0), math.radians(165.0)),
                 tipping_rate_range=(0.0, 2.0), standing_tilt=math.radians(4.0),
                 inverted_tilt=math.radians(4.0), joint_noise=0.05, rate_noise=0.2):
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        elif isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        if len(env_ids) == 0:
            return
        env_ids = env_ids.to(device=env.device, dtype=torch.long)
        count, device = len(env_ids), env.device
        robot = env.scene["robot"]

        def uniform(low, high, *shape):
            return torch.rand(count, *shape, device=device) * (high - low) + low

        draw = torch.rand(count, device=device)
        standing = draw < standing_prob
        tipping = ~standing & (draw < standing_prob + tipping_prob)
        moving = ~standing & ~tipping & (draw < standing_prob + tipping_prob + motion_prob)
        frame = torch.randint(len(self._motion_height), (count,), device=device)

        pitch = goal_pitch + uniform(-inverted_tilt, inverted_tilt)
        pitch = torch.where(tipping, uniform(*tipping_pitch_range), pitch)
        pitch = torch.where(standing, uniform(-standing_tilt, standing_tilt), pitch)
        roll = uniform(-1.0, 1.0) * torch.where(standing, standing_tilt, inverted_tilt)
        yaw = uniform(-math.pi, math.pi)
        cr, sr = torch.cos(roll / 2), torch.sin(roll / 2)
        cp, sp = torch.cos(pitch / 2), torch.sin(pitch / 2)
        cy, sy = torch.cos(yaw / 2), torch.sin(yaw / 2)
        quaternion = torch.stack([
            cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], dim=-1)
        w, x, y, z = self._motion_quat[frame].unbind(-1)
        turned = torch.stack([cy * w - sy * z, cy * x - sy * y, cy * y + sy * x, cy * z + sy * w], dim=-1)
        quaternion = torch.where(moving[:, None], turned, quaternion)

        # Tipping starts blend from HOME to the goal pose with progress.
        home = robot.data.default_joint_pos[env_ids]
        goal = torch.tensor([goal_pose[name] for name in robot.joint_names], device=device)
        blend = torch.where(tipping, (pitch / goal_pitch).clamp(0.0, 1.0), 1.0)
        blend = torch.where(standing, 0.0, blend)[:, None]
        joints = home + blend * (goal - home)
        joints = torch.where(moving[:, None], self._motion_joints[frame], joints)
        joints += torch.randn_like(joints) * joint_noise * (~standing)[:, None]
        limits = robot.data.joint_pos_limits[env_ids]
        joints = joints.clamp(limits[..., 0], limits[..., 1])

        free_q, free_v = robot.indexing.free_joint_q_adr, robot.indexing.free_joint_v_adr
        qpos, qvel = env.sim.data.qpos, env.sim.data.qvel
        rows = env_ids[:, None]
        # Begin below the floor: the projection lifts to exact first contact.
        # HOME starts use the measured standing height instead.
        height = torch.where(standing, robot.data.default_root_state[env_ids, 2], -0.3)
        height = torch.where(moving, self._motion_height[frame], height)
        qpos[env_ids, free_q[2]] = height + env.scene.env_origins[env_ids, 2]
        qpos[rows, free_q[3:7]] = quaternion
        qpos[rows, robot.indexing.joint_q_adr] = joints
        velocity = torch.zeros(count, 6, device=device)
        velocity[:, 3:6] = torch.randn(count, 3, device=device) * rate_noise * (~standing)[:, None]
        velocity[:, 4] += torch.where(tipping, uniform(*tipping_rate_range), 0.0)
        # Free-joint linear velocity is in the world frame, angular in the body's.
        pushed = self._motion_root_vel[frame].clone()
        vx, vy = pushed[:, 0].clone(), pushed[:, 1].clone()
        pushed[:, 0], pushed[:, 1] = yaw.cos() * vx - yaw.sin() * vy, yaw.sin() * vx + yaw.cos() * vy
        qvel[rows, free_v] = velocity + torch.where(moving[:, None], pushed, 0.0)
        qvel[rows, robot.indexing.joint_v_adr] = torch.where(
            moving[:, None], self._motion_joint_vel[frame], 0.0)

        with wp.ScopedDevice(env.device):
            self._project(env, wp.from_torch(env_ids, dtype=wp.int64), len(env_ids))


def _touching(env, sensor_name: str) -> torch.Tensor:
    found = env.scene[sensor_name].data.found
    return (found.view(found.shape[0], -1) > 0).any(dim=-1)


def headstand_support(env) -> torch.Tensor:
    """The head carries the robot and nothing else touches the floor."""
    return _touching(env, HEAD_SENSOR) & ~_touching(env, OTHER_SENSOR)


def _robot(env):
    return env.scene["robot"].data


def headstand_progress(env, command_name="twist") -> torch.Tensor:
    """Newly reached body rotation, paid once and capped in speed."""
    return env.command_manager.get_term(command_name).progress


def headstand_inverted(env) -> torch.Tensor:
    """Linear inversion on the head alone, a broad gradient into the hold."""
    return _robot(env).projected_gravity_b[:, 2].clamp(min=0.0) * headstand_support(env)


def _alignment(env, goal_pitch, pitch_std, roll_std) -> torch.Tensor:
    gravity = _robot(env).projected_gravity_b
    error = torch.remainder(body_pitch(gravity) - goal_pitch + math.pi, 2.0 * math.pi) - math.pi
    return torch.exp(-(error / pitch_std).square() - (gravity[:, 1] / roll_std).square())


def headstand_hold(env, goal_pitch, pitch_std=0.3, roll_std=0.2) -> torch.Tensor:
    """Aligned over the head with nothing else on the floor."""
    return _alignment(env, goal_pitch, pitch_std, roll_std) * headstand_support(env)


def _pose_error(env, goal_pose) -> torch.Tensor:
    robot = env.scene["robot"]
    goal = torch.tensor([goal_pose[name] for name in robot.joint_names], device=env.device)
    return (robot.data.joint_pos - goal).square().mean(dim=-1)


def headstand_pose(env, goal_pose, goal_pitch, std=0.35) -> torch.Tensor:
    """Legs-up shape, paid only while the hold is good."""
    return torch.exp(-_pose_error(env, goal_pose) / std**2) * headstand_hold(env, goal_pitch)


def headstand_still(env, goal_pitch, rate_std=1.0) -> torch.Tensor:
    """Quiet balance, paid only while the hold is good."""
    rate = _robot(env).root_link_ang_vel_b.square().sum(dim=-1)
    return torch.exp(-rate / rate_std**2) * headstand_hold(env, goal_pitch)


def not_inverted(env) -> torch.Tensor:
    """Constant cost until the robot is up on its head."""
    return 1.0 - headstand_inverted(env)


def lateral_tilt(env) -> torch.Tensor:
    """Falling over a shoulder instead of straight over the head."""
    return _robot(env).projected_gravity_b[:, 1].square()


def head_force_excess(env, limit_body_weights=3.0) -> torch.Tensor:
    """Squared head load above a multiple of body weight, to protect the shell."""
    force = env.scene[HEAD_SENSOR].data.force
    total = force.view(env.num_envs, -1, 3).sum(dim=1).norm(dim=-1)
    model = env.sim.mj_model
    trunk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot/trunk_base")
    weight = float(model.body_subtreemass[trunk]) * abs(float(model.opt.gravity[2]))
    return (total / weight - limit_body_weights).clamp(0.0, 10.0).square()


def fell_from_headstand(env, command_name="twist", min_alignment=0.5) -> torch.Tensor:
    """The headstand was completed and then lost."""
    completed = env.command_manager.get_term(command_name).phase.completed
    return completed & (_robot(env).projected_gravity_b[:, 2] < min_alignment)


def headstand_symmetry(env, obs, actions):
    """Shared left-right mirror, keeping the completion flag's sign.

    The shared table negates the second twist slot because walking uses it for
    sideways speed. Here it is the completion flag, which has no left or right.
    """
    mirrored, mirrored_actions = microduck_vel_symmetry(env, obs, actions)
    if mirrored is not None:
        actor = mirrored["actor"].clone()
        half = actor.shape[0] // 2
        actor[half:, _COMPLETED_OBS] = actor[:half, _COMPLETED_OBS]
        mirrored = TensorDict({"actor": actor, "critic": mirrored["critic"]},
                              batch_size=mirrored.batch_size, device=actor.device)
    return mirrored, mirrored_actions
