"""Dance task: Hiwonder's walking task with the velocity terms swapped for pose tracking against a dance's
reference table. The twist command becomes the phase clock (cos, sin, 0) and the head and body commands stay zero,
so the policy keeps the walking policy's 61 inputs.

Adapted from viam-devrel/viam-wonderduck (https://github.com/viam-devrel/viam-wonderduck),
copyright 2026 Viam, Inc., Apache License 2.0. Changes: imports, and one task per
file in ../dance/dances/, built by make_dance_config(), instead of a task registered at training time.
"""

from __future__ import annotations

import dataclasses

import torch
from mjlab.managers import CurriculumTermCfg, RewardTermCfg
from mjlab_microduck.tasks import mdp as microduck_mdp

from ..dance import rewards as dance_rewards
from ..dance.choreography import joint_weights, reference
from .wonderduck_velocity_env_cfg import make_velocity_config

REMOVED_REWARDS = ("track_linear_velocity", "track_angular_velocity", "speed_progress", "air_time", "foot_clearance",
                   "foot_swing_height", "feet_heading", "straight_yaw_bias", "pose", "head_pose_tracking",
                   "head_pose_bias", "body_pose_tracking")
REMOVED_CURRICULA = ("action_rate_weight", "standing_envs", "head_pose_range", "body_pose_range",
                     "head_pose_bias_weight", "feet_heading_weight", "straight_yaw_bias_weight")
EPISODE_S = 20.0
REL_FROZEN = 0.2
# 2000-iteration dance runs never reached Hiwonder's iteration-6000 fade-in, so they trained with plain L2 action rate.
DANCE_REFINEMENT_ITERS = (600, 1400)
DANCE_STEP_RAD = 0.12
DANCE_STEP_ACCEPT_RAD = 0.2
KICK_LIFT_WEIGHT = 2.0  # run 4 swept the kicking foot along the floor; nothing paid for actually leaving it


class DancePhaseCommand(microduck_mdp.GroundPickPhaseCommand):
    """GroundPickPhaseCommand with a fraction of envs frozen at phase 0 (STAND hold)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._frozen = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._rel_frozen = float(cfg.rel_frozen_envs)
        self._target = torch.zeros(self.num_envs, 3, device=self.device)
        self._target[:, 0] = 1.0

    @property
    def target_command(self):
        """The walk's retained terms read the requested velocity; a constant "moving forward" is never a stop request."""
        return self._target

    def reset(self, env_ids):
        out = super().reset(env_ids)
        if env_ids is not None and len(env_ids) > 0:
            self._frozen[env_ids] = torch.rand(len(env_ids), device=self.device) < self._rel_frozen
            self._gp_phase[env_ids] = torch.where(self._frozen[env_ids], torch.zeros_like(self._gp_phase[env_ids]),
                                                  self._gp_phase[env_ids])
        return out

    def compute(self, dt):
        super().compute(dt)
        self._gp_phase[self._frozen] = 0.0
        self.vel_command_b[self._frozen, 0] = 1.0
        self.vel_command_b[self._frozen, 1] = 0.0


@dataclasses.dataclass(kw_only=True)
class DancePhaseCommandCfg(microduck_mdp.GroundPickPhaseCommandCfg):
    class_type: type = DancePhaseCommand
    rel_frozen_envs: float = REL_FROZEN

    def build(self, env):
        return DancePhaseCommand(self, env)


def make_dance_env_cfg(table, support, period_s: float, play: bool = False):
    cfg, _ = make_velocity_config(play=play)
    twist = cfg.commands["twist"]
    fields = {f.name for f in dataclasses.fields(DancePhaseCommandCfg)}
    cfg.commands["twist"] = DancePhaseCommandCfg(**{**{k: v for k, v in vars(twist).items() if k in fields},
                                                    "class_type": DancePhaseCommand, "period": float(period_s),
                                                    "randomize_phase": True})
    for name in ("head_pose", "body_pose"):
        ranges = cfg.commands[name].ranges
        cfg.commands[name].ranges = tuple((0.0, 0.0) for _ in ranges)
    for name in REMOVED_REWARDS:
        cfg.rewards.pop(name, None)
    for name in REMOVED_CURRICULA:
        cfg.curriculum.pop(name, None)
    table = [list(map(float, row)) for row in table]  # plain lists: the cfg deep-copies and serializes
    weights = joint_weights(support).tolist()
    cfg.rewards["dance_pose"] = RewardTermCfg(func=dance_rewards.dance_pose, weight=4.0, params={
        "table": table, "weights": weights, "alpha": 1.0, "std": 0.15})
    cfg.rewards["dance_pose_l1"] = RewardTermCfg(func=dance_rewards.dance_pose_l1, weight=1.0, params={
        "table": table, "weights": weights, "alpha": 1.0})
    cfg.rewards["contact_schedule"] = RewardTermCfg(func=dance_rewards.contact_schedule, weight=1.0, params={
        "support": list(support)})
    cfg.rewards["kick_lift"] = RewardTermCfg(func=dance_rewards.kick_lift, weight=KICK_LIFT_WEIGHT, params={"table": table})
    # The kept walk terms also read the twist's sin as lateral speed: no lateral damping gain, no wider foot gap.
    cfg.rewards["body_ang_vel"].params["lateral_gain"] = 1.0
    gap = cfg.metrics["standing_self_collision_samples"].params
    gap["lateral_minimum_gap"] = gap["minimum_gap"]
    cfg.rewards["action_rate_l2"].weight = -1.0  # the removed action_rate_weight curriculum's final value
    cfg.rewards["action_rate_l2"].params.update(
        refinement_start_step=DANCE_REFINEMENT_ITERS[0] * 24, refinement_end_step=DANCE_REFINEMENT_ITERS[1] * 24,
        training_step_rad=DANCE_STEP_RAD, maximum_step_rad=DANCE_STEP_ACCEPT_RAD)
    cfg.curriculum["amplitude_ramp"] = CurriculumTermCfg(func=dance_rewards.amplitude_ramp, params={})
    cfg.episode_length_s = EPISODE_S
    return cfg


def task_name(dance: dict) -> str:
    """squat-kick -> Mjlab-Dance-SquatKick-Flat-Wonderduck"""
    return f"Mjlab-Dance-{dance['name'].title().replace('-', '')}-Flat-Wonderduck"


def make_dance_config(dance: dict, play: bool = False):
    table, support = reference(dance)
    _, agent = make_velocity_config(play=play)
    agent.algorithm.symmetry_cfg = None  # the walk's mirror symmetry does not hold for a one-legged dance
    agent.experiment_name = "wonderduck_dance"
    agent.run_name = dance["name"]
    agent.max_iterations = 2000
    agent.save_interval = 250
    return make_dance_env_cfg(table, support, float(dance["period_s"]), play=play), agent
