"""Learned roller skating: follow a forward speed and a turn rate on inline skates.

The commands mean the same as in walking, so the race program in
``wonderduck.skating`` can steer the trained policy as it steers the scripted
gait. The policy starts from scratch: walking on wheels does not transfer.
"""

from copy import deepcopy
from dataclasses import dataclass, fields, replace
import math

import torch
from mjlab.envs.mdp import dr
from mjlab.managers import CurriculumTermCfg, EventTermCfg, ObservationTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from mjlab_microduck.tasks.mdp import randomize_bam_friction, reward_weight
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg
from mjlab_microduck.tasks.symmetry import SYMMETRY_CFG
from mjlab_microduck.wonderduck.actuator.fitted_bam import configure_calibration
from mjlab_microduck.wonderduck.robot.resources import require_current_calibration
from mjlab_microduck.wonderduck.robot.wonderduck_constants import (
    WONDERDUCK_HOME_BASE_HEIGHT, WONDERDUCK_WALK_ROBOT_CFG, get_wonderduck_contact_spec)
from mjlab_microduck.wonderduck.skating.rink import WHEEL_DRAG
from mjlab_microduck.wonderduck.skating.skates import SkateCfg, add_skates
from .geometry import HEAD_BODY_NAMES
from .wonderduck_velocity_env_cfg import VelocityPpoCfg

FORWARD_SPEED = (0., .8)      # m/s. 0 asks it to roll to a stop.
TURN_RATE = (-1.2, 1.2)       # rad/s. The race program asks for at most this.
STEPS_PER_ITERATION = 24
WHEELS = r"^passive_.*_wheel$"
SERVOS = r"^(?!passive_).*"
LEGS = r"^(?!passive_|.*neck.*|.*head.*).*"
WALKING_ONLY = ("air_time", "foot_clearance", "foot_swing_height", "foot_slip",
                "head_pose_tracking", "head_pose_bias", "body_pose_tracking")


def get_skating_spec():
    return add_skates(get_wonderduck_contact_spec())


@dataclass(kw_only=True)
class SkatingCommandCfg(UniformVelocityCommandCfg):
    """Speed and turn rate, where fast turning is only asked for at a safe speed."""

    max_sideways: float = .7  # Speed times turn rate, in m/s^2, before the duck has to lean hard.

    def build(self, env):
        return SkatingCommand(self, env)


class SkatingCommand(mdp.UniformVelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        command = self.vel_command_b[env_ids]
        limit = self.cfg.max_sideways / command[:, 0].clamp(min=.05)
        self.vel_command_b[env_ids, 2] = command[:, 2].clamp(-limit, limit)


def forward_progress(env, command_name):
    """Share of the commanded speed that is reached: a slope to climb from standstill."""
    wanted = env.command_manager.get_command(command_name)[:, 0]
    speed = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    return (speed / wanted.clamp(min=.1)).clamp(-1., 1.) * (wanted > .1)


def head_away_from_home(env, asset_cfg):
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    return (data.joint_pos[:, ids] - data.default_joint_pos[:, ids]).square().sum(dim=1)


def zeros(env, size):
    """Keep the shared 61-value observation layout for unused command slots."""
    return torch.zeros(env.num_envs, size, device=env.device)


def make_skating_config(*, play=False):
    cfg = deepcopy(make_microduck_velocity_env_cfg(play=play))
    skates = SkateCfg()

    # Robot on skates, with the measured servos.
    actuator, = deepcopy(cfg.scene.entities["robot"].articulation.actuators)
    parameters = require_current_calibration()
    actuator = replace(actuator, motor_name=None, model=None, json_path=str(parameters))
    robot = deepcopy(WONDERDUCK_WALK_ROBOT_CFG)
    robot.spec_fn = get_skating_spec
    robot.init_state = replace(robot.init_state, joint_pos={**robot.init_state.joint_pos, WHEELS: 0.})
    robot.articulation = replace(robot.articulation, actuators=(actuator,))
    cfg.scene.entities = {"robot": robot}
    configure_calibration(cfg, parameters, "official")
    height = WONDERDUCK_HOME_BASE_HEIGHT + skates.sole_height
    cfg.events["reset_base"].params["pose_range"]["z"] = (height, height + .005)
    for sensor in cfg.scene.sensors:
        if sensor.name == "feet_ground_contact":
            sensor.primary = ContactMatch(
                mode="subtree", pattern=r"^(left_skate|right_skate)$", entity="robot")

    # Commands. The head stays free to balance.
    twist = cfg.commands["twist"]
    twist = SkatingCommandCfg(**{item.name: getattr(twist, item.name)
                                 for item in fields(UniformVelocityCommandCfg)})
    twist.ranges.lin_vel_x, twist.ranges.lin_vel_y = FORWARD_SPEED, (0., 0.)
    twist.ranges.ang_vel_z, twist.ranges.heading = TURN_RATE, None
    twist.heading_command = False
    twist.rel_heading_envs = twist.rel_world_envs = twist.rel_forward_envs = 0.
    twist.rel_standing_envs = 0. if play else .1
    twist.resampling_time_range = (3., 8.)
    cfg.commands = {"twist": twist}

    # Observations: 14 servos, no wheels, which the real skates cannot measure.
    for group in ("actor", "critic"):
        terms = cfg.observations[group].terms
        for name in ("joint_pos", "joint_vel"):
            terms[name] = deepcopy(terms[name])
            terms[name].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(SERVOS,))
        for name, size in (("head_command", 4), ("body_command", 6)):
            terms[name] = ObservationTermCfg(func=zeros, params={"size": size})
    for name, amplitude in (("base_ang_vel", .06), ("projected_gravity", .03), ("joint_pos", .01)):
        term = cfg.observations["actor"].terms[name]
        term.noise = replace(term.noise, n_min=-amplitude, n_max=amplitude)
    cfg.observations["critic"].terms["wheel_speeds"] = ObservationTermCfg(
        func=mdp.joint_vel_rel, scale=.02,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(WHEELS,))})

    # Rewards. Legs need room for wide strokes; everything else is about staying up.
    rewards = cfg.rewards
    for name in WALKING_ONLY:
        rewards.pop(name, None)
    rewards["track_linear_velocity"].weight = 2.
    rewards["track_linear_velocity"].params["std"] = .25
    rewards["track_angular_velocity"].weight = 1.5
    rewards["forward_progress"] = RewardTermCfg(
        func=forward_progress, weight=1.5, params={"command_name": "twist"})
    loose = {r".*hip_yaw.*": .5, r".*hip_roll.*": .5, r".*hip_pitch.*": .6, r".*knee.*": .6,
             r".*ankle.*": .5}
    rewards["pose"].params["std_walking"] = rewards["pose"].params["std_running"] = loose
    rewards["pose"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(LEGS,))
    rewards["pose"].weight = .5
    rewards["upright"].weight = 1.
    rewards["action_rate_l2"].weight = -.05
    if "dof_pos_limits" in rewards:
        rewards["dof_pos_limits"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(SERVOS,))
    rewards["head_still"] = RewardTermCfg(
        func=head_away_from_home, weight=-.3, params={"asset_cfg": SceneEntityCfg(
            "robot", joint_names=(r"^(neck|head)_.*",))})

    # Randomization.
    events = cfg.events
    events["foot_friction"].params["asset_cfg"].geom_names = (r".*_wheel_collision",)
    events["foot_friction"].params["ranges"] = (.6, 1.1)
    events["wheel_drag"] = EventTermCfg(func=dr.dof_frictionloss, mode="reset", params=dict(
        asset_cfg=SceneEntityCfg("robot", joint_names=(WHEELS,)), operation="abs", ranges=WHEEL_DRAG))
    events["randomize_head_com"].params["asset_cfg"].body_names = HEAD_BODY_NAMES
    events["randomize_joint_friction"].func = randomize_bam_friction
    for name in ("randomize_armature", "reset_robot_joints"):
        if name in events:
            events[name].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(SERVOS,))
    if play:
        events.pop("push_robot", None)
    else:
        # Most episodes begin already rolling, so gliding is learned with pushing.
        events["reset_base"].params["velocity_range"] = {"x": (-.1, .5), "y": (-.1, .1), "yaw": (-.3, .3)}
        # Bumps, as from another duck in a race.
        events["push_robot"].params["velocity_range"] = {
            "x": (-.2, .2), "y": (-.2, .2), "yaw": (-.5, .5)}
    cfg.terminations["fell_over"].params["limit_angle"] = math.radians(50.)

    cfg.metrics = {}
    cfg.curriculum = {name: term for name, term in cfg.curriculum.items()
                      if name in ("com_range", "head_com_range")}
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(func=reward_weight, params=dict(
        reward_name="action_rate_l2", weight_stages=[
            dict(step=iteration * STEPS_PER_ITERATION, weight=weight)
            for iteration, weight in ((0, -.05), (1000, -.15), (2500, -.3))]))

    cfg.scene.num_envs = cfg.scene.terrain.num_envs = 1 if play else 4096
    cfg.seed = 42

    agent = deepcopy(MicroduckRlCfg)
    agent.algorithm = VelocityPpoCfg(**{
        item.name: getattr(agent.algorithm, item.name) for item in fields(agent.algorithm)})
    agent.algorithm.entropy_coef = .01
    agent.algorithm.symmetry_cfg = deepcopy(SYMMETRY_CFG)
    agent.seed = 42
    agent.max_iterations = 6000
    agent.save_interval = 250
    agent.resume = False
    agent.load_run = agent.load_checkpoint = ""
    agent.logger = "tensorboard"
    agent.upload_model = False
    agent.experiment_name = "wonderduck_skating"
    agent.run_name = "skating"
    return cfg, agent
