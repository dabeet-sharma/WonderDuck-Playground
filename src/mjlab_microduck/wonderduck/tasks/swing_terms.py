"""Observations, rewards and randomization for pumping a swing.

The goals follow the swing experiment of Microduck Playground (Copyright 2026
Hannes von Essen / Vottivott, Apache-2.0,
https://github.com/Vottivott/microduck-playground): pay for height and for new
peaks on both sides, and only while the swing moves the way a real one could.
The code is rewritten and shortened, with the WonderDuck's own seat and cords.
"""

import math

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from mjlab_microduck.wonderduck.swing.model import CORD_LENGTH, CORDS

SITES = ("swing_anchor_left", "swing_anchor_right", *(f"{cord}_tie" for cord in CORDS))


def _finite(value):
    return torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)


def swing_state(env):
    """Angle, rate, sideways offset, twist and slack, worked out once per step."""
    step = int(env.common_step_counter)
    cached = getattr(env, "_swing_state", None)
    # Resets move robots after the rewards of the same step were computed.
    if cached is not None and cached["step"] == step and torch.equal(cached["age"], env.episode_length_buf):
        return cached
    robot = env.scene["robot"]
    ids = getattr(env, "_swing_ids", None)
    if ids is None:
        ids = env._swing_ids = (robot.find_sites(SITES, preserve_order=True)[0],
                                robot.find_tendons(tuple(CORDS), preserve_order=True)[0])
    points = _finite(robot.data.site_pos_w[:, ids[0]])
    speeds = _finite(robot.data.site_lin_vel_w[:, ids[0]])
    rope = points[:, 2:].mean(1) - points[:, :2].mean(1)
    velocity = speeds[:, 2:].mean(1)
    radius = (rope[:, 0].square() + rope[:, 2].square()).clamp_min(1e-6)
    span = (points[:, 2] + points[:, 4] - points[:, 3] - points[:, 5]) / 2  # Left minus right.
    length = _finite(robot.data.tendon_len[:, ids[1]])
    env._swing_state = dict(
        step=step, age=env.episode_length_buf.clone(),
        angle=torch.atan2(rope[:, 0], -rope[:, 2]),
        rate=(rope[:, 0] * velocity[:, 2] - rope[:, 2] * velocity[:, 0]) / radius,
        sideways=rope[:, 1], sideways_speed=velocity[:, 1],
        # 0 when the seat faces forward, 1 when turned or tipped by 90 degrees.
        twist=1.0 - span[:, 1] / span.norm(dim=1).clamp_min(1e-6),
        slack=(CORD_LENGTH - length.amin(1)).clamp_min(0.0))
    return env._swing_state


def realistic(env):
    """1 for a clean swing, falling to 0 when it goes sideways, twists or drops."""
    state = swing_state(env)
    excess = (((state["sideways"].abs() - 0.012) / 0.006).clamp_min(0).square()
              + ((state["twist"] - 0.03) / 0.01).clamp_min(0).square()
              + ((state["slack"] - 0.008) / 0.004).clamp_min(0).square())
    return torch.exp(-excess.clamp_max(20.0))


# --- observations -----------------------------------------------------------


def zero_pad(env, size):
    return torch.zeros(env.num_envs, size, device=env.device)


def heading_cue(env):
    """How far the duck has turned or tipped sideways since it sat down.

    Uses only the orientation from the robot's IMU. It fills the three speed
    command slots, so the policy keeps the robot's usual 61 inputs.
    """
    sideways_axis = matrix_from_quat(_finite(env.scene["robot"].data.root_link_quat_w))[:, :, 1]
    return torch.stack((torch.zeros(env.num_envs, device=env.device),
                        sideways_axis[:, 0], sideways_axis[:, 2]), dim=1)


def critic_swing_state(env):
    state = swing_state(env)
    return torch.stack((state["angle"] / math.pi, state["rate"] / 8.0, state["sideways"] / 0.02,
                        state["sideways_speed"] / 0.2, state["twist"] / 0.05, state["slack"] / 0.01), dim=1)


def critic_peaks(env):
    """Best angle on each side, which decides how much new height still pays."""
    peaks = _peaks(env)
    return torch.cat((peaks / math.pi, (env.episode_length_buf / env.max_episode_length)[:, None]), dim=1)


# --- rewards ----------------------------------------------------------------


def _peaks(env):
    peaks = getattr(env, "_swing_peaks", None)
    if peaks is None:
        peaks = env._swing_peaks = torch.zeros(env.num_envs, 2, device=env.device)
    peaks[env.episode_length_buf <= 1] = 0.0
    return peaks


def height(env):
    return (1.0 - torch.cos(swing_state(env)["angle"])) * realistic(env)


def energy(env):
    """Height plus the height that the present speed would still reach."""
    state = swing_state(env)
    total = 1.0 - torch.cos(state["angle"]) + 0.5 * CORD_LENGTH / 9.81 * state["rate"].square()
    return total.clamp_max(2.0) * realistic(env)


def new_peak(env):
    """Pay once for each new best angle, forward and backward apart. Larger
    angles pay more, and repeating an old one pays nothing."""
    angle = swing_state(env)["angle"]
    peaks = _peaks(env)
    best = torch.maximum(peaks, torch.stack((angle, -angle), dim=1))
    paid = (best.square() - peaks.square()).sum(1) / (2 * math.pi**2 * env.step_dt)
    env._swing_peaks = best
    return paid.clamp_max(2.0) * realistic(env)


def sideways(env):
    state = swing_state(env)
    return ((state["sideways"] / 0.02).square() + (state["sideways_speed"] / 0.2).square()).clamp_max(25.0)


def twist(env):
    return (swing_state(env)["twist"] / 0.03).clamp_max(25.0)


def slack(env):
    return (swing_state(env)["slack"] / 0.01).square().clamp_max(25.0)


# --- randomization ----------------------------------------------------------


def randomize_swing_losses(env, env_ids, damping_range):
    """Vary the energy lost in the cords, knots and air. Runs after the startup
    event that gives every robot its own damping values."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    dofs = env.scene["robot"].indexing.free_joint_v_adr[:3]
    low, high = damping_range
    values = low + (high - low) * torch.rand(len(env_ids), 1, device=env.device)
    env.sim.model.dof_damping[env_ids[:, None], dofs] = values
