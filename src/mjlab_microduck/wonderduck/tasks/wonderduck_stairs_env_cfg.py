"""Blind stair climbing with the standard 61-value WonderDuck observation.

The actor sees exactly what the walking policy sees, so an exported stair
policy runs on the robot without new sensors. The critic also sees the stairs.
"""

from copy import deepcopy
from dataclasses import fields, replace
import math

from mjlab.managers import CurriculumTermCfg, EventTermCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from mjlab_microduck.tasks.mdp import randomize_bam_friction, reward_weight
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    NUM_STEPS_PER_ENV, MicroduckRlCfg, make_microduck_velocity_env_cfg,
)
from mjlab_microduck.tasks.symmetry import SYMMETRY_CFG
from mjlab_microduck.wonderduck.actuator.fitted_bam import configure_calibration
from mjlab_microduck.wonderduck.robot.resources import require_current_calibration
from mjlab_microduck.wonderduck.robot.wonderduck_constants import WONDERDUCK_CONTACT_ROBOT_CFG, WONDERDUCK_HOME_BASE_HEIGHT
from . import stair_terms as terms
from .geometry import adapt_robot_geometry
from .stair_terrain import make_stair_terrain
from .wonderduck_velocity_env_cfg import VelocityPpoCfg

FORWARD_SPEED = (.08, .25)
FEET = ("left_foot", "right_foot")


def _feet():
    return SceneEntityCfg("robot", site_names=FEET, preserve_order=True)


DESCEND_FRACTION = .6


def make_stairs_config(*, play=False, descend=False):
    """``descend`` adds walking down the flight and standing still at its end."""
    # The rough variant brings the softened box contacts and larger contact
    # buffers; its terrain is replaced below.
    cfg = deepcopy(make_microduck_velocity_env_cfg(play=play, rough=True))
    actuator, = deepcopy(cfg.scene.entities["robot"].articulation.actuators)
    adapt_robot_geometry(cfg, WONDERDUCK_CONTACT_ROBOT_CFG)
    parameters = require_current_calibration()
    robot = cfg.scene.entities["robot"]
    robot.articulation = replace(robot.articulation, actuators=(
        replace(actuator, motor_name=None, model=None, json_path=str(parameters)),))
    configure_calibration(cfg, parameters, "official")
    cfg.events["randomize_joint_friction"].func = randomize_bam_friction
    # Wood, laminate and carpet; the walking range's 0.4 is too slick to climb.
    cfg.events["foot_friction"].params["ranges"] = (.6, 1.5)
    for name, amplitude in (("base_ang_vel", .06), ("projected_gravity", .03), ("joint_pos", .01)):
        term = cfg.observations["actor"].terms[name]
        term.noise = replace(term.noise, n_min=-amplitude, n_max=amplitude)

    # Terrain, resets and episode limits.
    cfg.scene.terrain.terrain_generator = make_stair_terrain()
    cfg.scene.terrain.max_init_terrain_level = None if play else 2
    cfg.sim.contact_sensor_maxmatch = 128
    cfg.events["reset_base"] = EventTermCfg(func=terms.reset_on_stairs, mode="reset", params=dict(
        asset_cfg=SceneEntityCfg("robot"), approach_prob=1. if play else .5,
        base_height=WONDERDUCK_HOME_BASE_HEIGHT, descend_fraction=DESCEND_FRACTION if descend else 0.))
    if play:
        cfg.events.pop("push_robot")
    else:
        cfg.events["push_robot"].params["velocity_range"] = {"x": (-.12, .12), "y": (-.12, .12)}
    cfg.terminations["fell_over"].params["limit_angle"] = math.radians(55.)
    cfg.terminations["left_the_stairs"] = TerminationTermCfg(
        func=terms.left_the_stairs, time_out=True, params=dict(asset_cfg=SceneEntityCfg("robot")))
    cfg.terminations.pop("out_of_terrain_bounds", None)

    # Walk up the flight; the yaw command steers back to it, as an operator would.
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = FORWARD_SPEED
    twist.ranges.lin_vel_y = (-.03, .03)
    twist.ranges.ang_vel_z = (-.6, .6)
    twist.ranges.heading = (-.08, .08)
    twist.heading_command, twist.rel_heading_envs = True, 1.
    twist.heading_control_stiffness = 1.5
    twist.rel_forward_envs = twist.rel_world_envs = twist.rel_turn_in_place_envs = 0.
    twist.rel_standing_envs = 0. if play else .05
    twist.resampling_time_range = (4., 8.)
    if descend:
        # Turns descending robots round, and stops every robot past the flight.
        twist = cfg.commands["twist"] = terms.StairVelocityCommandCfg(**vars(twist))
        twist.rel_standing_envs = 0. if play else .12  # Also practise stopping partway.

    # Contacts of anything but the feet with the steps.
    cfg.scene.sensors = (*cfg.scene.sensors, ContactSensorCfg(
        name="body_stair_contact",
        primary=ContactMatch(mode="body", entity="robot", pattern=(
            r"^(trunk_base|(left|right)_(hip_roll|hip_pitch|knee)|head_roll|mouth)$")),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",), reduce="none", num_slots=1))

    # Rewards. Flat-ground height targets are replaced by stair-aware ones.
    rewards = cfg.rewards
    for name in ("foot_clearance", "foot_swing_height", "body_pose_tracking", "head_pose_bias"):
        rewards.pop(name)
    rewards["track_linear_velocity"] = RewardTermCfg(
        func=terms.track_forward_velocity, weight=2.,
        params=dict(std=.12, command_name="twist", asset_cfg=SceneEntityCfg("robot")))
    rewards["tread_gain"] = RewardTermCfg(func=terms.TreadGain, weight=1.5, params=dict(
        sensor_name="feet_ground_contact", asset_cfg=_feet()))
    rewards["swing_clearance"] = RewardTermCfg(func=terms.SwingClearance, weight=-.3, params=dict(
        sensor_name="feet_ground_contact", asset_cfg=_feet(), command_name="twist", margin=.012))
    rewards["riser_stumble"] = RewardTermCfg(func=terms.riser_stumble, weight=-.5, params=dict(
        sensor_name="feet_ground_contact", ratio=2., min_force=1.))
    rewards["body_contact"] = RewardTermCfg(
        func=terms.body_contact, weight=-.5, params=dict(sensor_name="body_stair_contact"))
    # Climbing needs deep knee bends and a forward lean.
    rewards["pose"].weight = .5
    rewards["pose"].params["std_walking"].update({
        r".*hip_roll.*": .12, r".*hip_pitch.*": .8, r".*knee.*": .8, r".*ankle.*": .6})
    rewards["upright"].params["std"] = math.sqrt(.12)
    rewards["air_time"].weight = 1.5
    rewards["air_time"].params["threshold_max"] = .5
    rewards["head_pose_tracking"].weight = .5

    # Fixed small head commands: the head stays free to balance, and the
    # command inputs stay alive for the shared policy interface.
    small = ((-.05, .05), (-.05, .05), (-.07, .07), (-.015, .015))
    cfg.commands["head_pose"].ranges = small
    for name in ("terrain_levels", "standing_envs", "head_pose_range", "head_pose_bias_weight"):
        cfg.curriculum.pop(name)
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(func=reward_weight, params=dict(
        reward_name="action_rate_l2", weight_stages=[
            dict(step=iteration * NUM_STEPS_PER_ENV, weight=weight)
            for iteration, weight in ((0, -.1), (1500, -.2), (3000, -.4))]))
    if not play:
        cfg.curriculum["stair_levels"] = CurriculumTermCfg(
            func=terms.stair_levels, params=dict(min_gain_fraction=.3))

    cfg.observations["critic"].terms["stair_context"] = ObservationTermCfg(
        func=terms.stair_context, params=dict(asset_cfg=_feet(), with_direction=descend))

    cfg.scene.num_envs = cfg.scene.terrain.num_envs = 1 if play else 4096
    cfg.seed = 42

    agent = deepcopy(MicroduckRlCfg)
    agent.algorithm = VelocityPpoCfg(**{
        item.name: getattr(agent.algorithm, item.name) for item in fields(agent.algorithm)})
    agent.algorithm.entropy_coef = .005
    agent.algorithm.symmetry_cfg = deepcopy(SYMMETRY_CFG)
    agent.seed = 42
    agent.max_iterations = 6000
    agent.save_interval = 250
    agent.resume = False
    agent.load_run = agent.load_checkpoint = ""
    agent.logger = "tensorboard"
    agent.upload_model = False
    agent.experiment_name = "wonderduck_stairs"
    agent.run_name = "stairs_updown" if descend else "stairs"
    return cfg, agent
