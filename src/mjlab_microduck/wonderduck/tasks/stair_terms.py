"""Rewards, resets and curriculum of the stair-climbing task."""

import torch
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_from_euler_xyz, quat_mul, yaw_quat

from .stair_terrain import FIRST_RISER_X, NUM_STEPS, PATCH_SIZE, SPAWN_X

SOLE_CONTACT_TOLERANCE = .012  # site height above a tread that still counts as standing on it


class StairMap:
    """Per-environment staircase dimensions, read from the terrain assignment."""

    def __init__(self, env):
        generator = env.scene.terrain.cfg.terrain_generator
        columns = list(generator.sub_terrains.values())
        self._heights = torch.tensor([cfg.step_heights for cfg in columns], device=env.device)
        self._depths = torch.tensor([cfg.tread_depth for cfg in columns], device=env.device)
        self._terrain = env.scene.terrain
        self._env = env

    @property
    def step_height(self):
        return self._heights[self._terrain.terrain_types, self._terrain.terrain_levels]

    @property
    def tread_depth(self):
        return self._depths[self._terrain.terrain_types]

    def local(self, position_w):
        """World positions [B, ..., 3] relative to each spawn origin."""
        origins = self._env.scene.env_origins
        return position_w - origins.view(-1, *([1] * (position_w.ndim - 2)), 3)

    def tread_index(self, local_x):
        """0 on the approach, NUM_STEPS on the landing. local_x is [B] or [B, F]."""
        depth = self.tread_depth.view(-1, *([1] * (local_x.ndim - 1)))
        return (torch.floor((local_x - FIRST_RISER_X) / depth) + 1.).clamp(0., NUM_STEPS)


def stair_map(env):
    if not hasattr(env, "wonderduck_stair_map"):
        env.wonderduck_stair_map = StairMap(env)
    return env.wonderduck_stair_map


def _feet(env, asset_cfg):
    """Foot positions in the stair frame, their tread, and height above it."""
    stairs = stair_map(env)
    feet = stairs.local(env.scene[asset_cfg.name].data.site_pos_w[:, asset_cfg.site_ids])
    index = stairs.tread_index(feet[..., 0])
    above = feet[..., 2] - index * stairs.step_height[:, None]
    return feet, index, above


# --- resets ---------------------------------------------------------------

def reset_on_stairs(env, env_ids, asset_cfg, approach_prob, base_height):
    """Start on the approach, or standing on a random tread partway up.

    Partway starts give every step of the flight on-policy data; from the
    bottom alone, the upper treads are only visited once the lower are solved.
    """
    stairs, robot = stair_map(env), env.scene[asset_cfg.name]
    count, device = len(env_ids), env.device

    def uniform(low, high):
        return torch.empty(count, device=device).uniform_(low, high)

    approach = uniform(0., 1.) < approach_prob
    tread = torch.randint(1, NUM_STEPS - 1, (count,), device=device).float()
    depth, height = stairs.tread_depth[env_ids], stairs.step_height[env_ids]
    x = torch.where(approach, uniform(-.25, .40),
                    FIRST_RISER_X + (tread - .5) * depth + uniform(-.008, .008))
    z = torch.where(approach, 0., tread * height) + base_height + uniform(0., .005)
    y = uniform(-.3, .3)
    yaw = torch.where(approach, uniform(-.4, .4), uniform(-.12, .12))
    state = robot.data.default_root_state[env_ids].clone()
    state[:, :3] = torch.stack((x, y, z), dim=1) + env.scene.env_origins[env_ids]
    zero = torch.zeros_like(yaw)
    state[:, 3:7] = quat_mul(state[:, 3:7], quat_from_euler_xyz(zero, zero, yaw))
    state[:, 7:] = 0.
    robot.write_root_state_to_sim(state, env_ids=env_ids)


# --- rewards --------------------------------------------------------------

def track_forward_velocity(env, std, command_name, asset_cfg):
    """Track planar velocity in the heading frame; climbing speed is free.

    The stock term also charges vertical velocity in the tilted trunk frame,
    which taxes exactly the motion that lifts the robot onto a step.
    """
    data = env.scene[asset_cfg.name].data
    velocity = quat_apply_inverse(yaw_quat(data.root_link_quat_w), data.root_link_lin_vel_w)
    command = env.command_manager.get_command(command_name)
    return torch.exp(-(command[:, :2] - velocity[:, :2]).square().sum(1) / std**2)


class TreadGain(ManagerTermBase):
    """Pay once for each new tread a foot stands on; standing still pays zero."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self._best = torch.zeros(env.num_envs, 2, device=env.device)
        self.start = torch.zeros(env.num_envs, device=env.device)
        self._fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        env.wonderduck_tread_gain = self

    @property
    def reached(self):
        """Highest tread that both feet have stood on."""
        return self._best.amin(1)

    def reset(self, env_ids=None):
        self._fresh[slice(None) if env_ids is None else env_ids] = True

    def __call__(self, env, sensor_name, asset_cfg):
        _, index, above = _feet(env, asset_cfg)
        self._best = torch.where(self._fresh[:, None], index, self._best)
        self.start = torch.where(self._fresh, index.amin(1), self.start)
        self._fresh[:] = False
        standing = (env.scene[sensor_name].data.found > 0) & (above.abs() < SOLE_CONTACT_TOLERANCE)
        gain = torch.where(standing, (index - self._best).clamp_min(0.), 0.)
        self._best += gain
        # One tread per foot and step at most, so skipping treads never pays more.
        # RewardManager multiplies by step_dt; undo it for a one-off event.
        return gain.clamp_max(1.).sum(1) / (2. * env.step_dt)


class SwingClearance(ManagerTermBase):
    """At landing, charge a swing whose peak stayed below riser plus margin.

    Peak height is measured from the tread the foot left. Only too-low swings
    cost, so the robot may lift higher whenever it cannot tell what is ahead.
    """

    def __init__(self, cfg, env):
        super().__init__(env)
        self._peak = torch.zeros(env.num_envs, 2, device=env.device)
        self._ground = torch.zeros_like(self._peak)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._peak[ids] = 0.
        self._ground[ids] = 0.

    def __call__(self, env, sensor_name, asset_cfg, command_name, margin):
        feet, _, _ = _feet(env, asset_cfg)
        height = feet[..., 2]
        sensor = env.scene[sensor_name]
        landed = sensor.compute_first_contact(dt=env.step_dt)
        contact = sensor.data.found > 0
        target = stair_map(env).step_height[:, None] + margin
        peak = self._peak - self._ground
        moving = env.command_manager.get_command(command_name).norm(dim=1) > .02
        cost = ((1. - peak / target).clamp(0., 1.).square() * landed).sum(1) * moving
        env.extras["log"]["Metrics/swing_peak_m"] = (peak * landed).sum() / landed.sum().clamp_min(1)
        # In contact both follow the foot; in the air only the peak can rise.
        self._ground = torch.where(contact, height, self._ground)
        self._peak = torch.where(contact, height, torch.maximum(self._peak, height))
        return cost / env.step_dt


def riser_stumble(env, sensor_name, ratio, min_force):
    """Count feet pushed sideways harder than they are supported."""
    force = env.scene[sensor_name].data.force
    lateral = force[..., :2].norm(dim=-1)
    return ((lateral > min_force) & (lateral > ratio * force[..., 2].abs())).float().sum(1)


def body_contact(env, sensor_name):
    """Count robot parts other than the feet that touch the staircase."""
    return (env.scene[sensor_name].data.found > 0).float().sum(1)


# --- privileged observations, terminations, curriculum ----------------------

def stair_context(env, asset_cfg):
    """Critic only: step size and where each foot is on the staircase."""
    stairs = stair_map(env)
    feet, index, above = _feet(env, asset_cfg)
    depth = stairs.tread_depth[:, None]
    to_riser = (FIRST_RISER_X + index * depth - feet[..., 0]).clamp(-.2, .3) / .1
    root = stairs.local(env.scene[asset_cfg.name].data.root_link_pos_w)
    return torch.nan_to_num(torch.cat((
        stairs.step_height[:, None] / .02, depth / .1, to_riser, above.clamp(-.1, .1) / .02,
        index / NUM_STEPS, root[:, 1:2]), dim=1), nan=0., posinf=0., neginf=0.)


def left_the_stairs(env, asset_cfg, half_width=.85, end_margin=.35):
    """End the episode beside the flight, behind the start or past the landing."""
    root = stair_map(env).local(env.scene[asset_cfg.name].data.root_link_pos_w)
    return ((root[:, 1].abs() > half_width) | (root[:, 0] < -SPAWN_X + .1)
            | (root[:, 0] > PATCH_SIZE[0] - SPAWN_X - end_margin))


def stair_levels(env, env_ids, min_gain_fraction):
    """Raise the step height after reaching the landing; lower it when stuck."""
    terrain, tracker = env.scene.terrain, env.wonderduck_tread_gain
    # The first reset happens before any step, so there is nothing to grade.
    graded = (env.episode_length_buf[env_ids] > 1) & ~tracker._fresh[env_ids]
    reached, start = tracker.reached[env_ids], tracker.start[env_ids]
    success = graded & (reached >= NUM_STEPS) & ~env.termination_manager.terminated[env_ids]
    stuck = graded & ~success & (reached - start < min_gain_fraction * (NUM_STEPS - start))
    if env.common_step_counter > 0:
        terrain.update_env_origins(env_ids, success, stuck)
    names = list(terrain.cfg.terrain_generator.sub_terrains)
    levels = terrain.terrain_levels.float()
    log = {"mean": levels.mean()}
    for column, name in enumerate(names):
        members = terrain.terrain_types == column
        if members.any() and name != "flat":
            heights = stair_map(env).step_height[members] * 1000.
            log[f"{name}/mean_step_mm"] = heights.mean()
    if graded.any():
        env.wonderduck_stair_success = success.float().sum() / graded.sum()
    log["success"] = getattr(env, "wonderduck_stair_success", levels.new_zeros(()))
    return log
