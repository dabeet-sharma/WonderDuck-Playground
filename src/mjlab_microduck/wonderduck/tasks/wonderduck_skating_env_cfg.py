"""Learned roller skating: follow a forward speed and a turn rate on inline skates.

The commands mean the same as in walking, so the race program in
``wonderduck.skating`` can steer the trained policy as it steers the scripted
gait. Start it from a policy that already skates, see scripts/prepare_skating_start.py:
from scratch it would have to discover the stroke by chance. The rewards are those of
``skating/task.py``, with which that first policy practised.
"""

from copy import deepcopy
from dataclasses import dataclass, fields, replace
import math

import torch
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from mjlab_microduck.tasks.mdp import randomize_bam_friction
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg
from mjlab_microduck.tasks.symmetry import SYMMETRY_CFG
from mjlab_microduck.wonderduck.actuator.fitted_bam import configure_calibration
from mjlab_microduck.wonderduck.robot.resources import require_current_calibration
from mjlab_microduck.wonderduck.robot.wonderduck_constants import (
    WONDERDUCK_HOME_BASE_HEIGHT, WONDERDUCK_WALK_ROBOT_CFG, get_wonderduck_contact_spec)
from mjlab_microduck.wonderduck.skating.gait import JOINTS
from mjlab_microduck.wonderduck.skating.policy import TOP_SPEED, TOP_TURN
from mjlab_microduck.wonderduck.skating.rink import WHEEL_DRAG
from mjlab_microduck.wonderduck.skating.skates import SkateCfg, add_skates
from .geometry import HEAD_BODY_NAMES
from .wonderduck_velocity_env_cfg import VelocityPpoCfg

FORWARD_SPEED = (0., TOP_SPEED)      # m/s. 0 asks it to roll to a stop.
TURN_RATE = (-TOP_TURN, TOP_TURN)    # rad/s. The race program asks for at most this.
FLAT_OUT = .25                       # Share of commands at top speed, as in a race.
WHEELS = r"^passive_.*_wheel$"
SERVOS = r"^(?!passive_).*"
FALL_COST = 6.
WALKING_ONLY = ("track_linear_velocity", "track_angular_velocity", "pose", "body_ang_vel", "angular_momentum",
                "air_time", "foot_clearance", "foot_swing_height", "foot_slip",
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
        flat_out = torch.rand(len(env_ids), device=self.device) < FLAT_OUT
        self.vel_command_b[env_ids[flat_out], 0] = FORWARD_SPEED[1]
        command = self.vel_command_b[env_ids]
        limit = self.cfg.max_sideways / command[:, 0].clamp(min=.05)
        self.vel_command_b[env_ids, 2] = command[:, 2].clamp(-limit, limit)


class Skating:
    """Pay for the commanded speed and turn rate, averaged over about one stroke.

    A stroke takes a third of a second and the speed swings with it, so judging every
    moment by itself would pay for holding still.
    """

    def __init__(self, cfg, env):
        self.forward = torch.zeros(env.num_envs, device=env.device)
        self.turning = torch.zeros(env.num_envs, device=env.device)
        self.robot = env.scene["robot"]

    def reset(self, env_ids=None):
        env_ids = slice(None) if env_ids is None else env_ids
        self.forward[env_ids] = self.turning[env_ids] = 0.

    def __call__(self, env, command_name, smoothing=.4):
        command = env.command_manager.get_command(command_name)
        wanted, turn = command[:, 0], command[:, 2]
        velocity = self.robot.data.root_link_lin_vel_b
        share = env.step_dt / smoothing
        self.forward += share * (velocity[:, 0] - self.forward)
        self.turning += share * (self.robot.data.root_link_ang_vel_b[:, 2] - self.turning)
        off, off_course = (self.forward - wanted).abs(), (self.turning - turn).abs()
        progress = (self.forward / wanted.clamp(min=.3)).clamp(-1., 1.) * (wanted > 0)
        return (2. * torch.exp(-(off / (.12 + .2 * wanted)).square()) + 2. * progress - 1.5 * off.clamp(max=1.5)
                + 1.5 * torch.exp(-(off_course / .35).square()) - 1.5 * off_course.clamp(max=1.5)
                - velocity[:, 1].abs().clamp(max=1.))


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

    # Rewards: the ones of skating/task.py.
    rewards = cfg.rewards
    for name in WALKING_ONLY:
        rewards.pop(name, None)
    rewards["skating"] = RewardTermCfg(func=Skating, weight=1., params={"command_name": "twist"})
    rewards["alive"] = RewardTermCfg(func=mdp.is_alive, weight=1.)
    rewards["fallen"] = RewardTermCfg(func=mdp.is_terminated, weight=-FALL_COST / cfg.sim.mujoco.timestep / cfg.decimation)
    rewards["upright"].weight = .75
    rewards["action_rate_l2"].weight = -.03
    if "dof_pos_limits" in rewards:
        rewards["dof_pos_limits"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(SERVOS,))
    rewards["head_still"] = RewardTermCfg(
        func=head_away_from_home, weight=-.3, params={"asset_cfg": SceneEntityCfg(
            "robot", joint_names=(r"^(neck|head)_.*",))})

    # The robot's own program stops every joint target at the joint's limits.
    model = get_skating_spec().compile()
    cfg.actions["joint_pos"].clip = {
        f"^{name}$": tuple(float(limit) for limit in model.joint(name).range) for name in JOINTS}
    # GPU memory grows with these limits.
    cfg.sim.nconmax, cfg.sim.njmax = 48, 300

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
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = 1 if play else 4096
    cfg.seed = 42

    agent = deepcopy(MicroduckRlCfg)
    agent.algorithm = VelocityPpoCfg(**{
        item.name: getattr(agent.algorithm, item.name) for item in fields(agent.algorithm)})
    agent.algorithm.entropy_coef = .001  # It starts from a policy that skates: keep the noise small.
    agent.algorithm.learning_rate = 2e-4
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
