"""Learn to pump a two-cord swing from rest, using only the robot's own sensors.

See experiments/swing/README.md. The simple controller in wonderduck/swing/
already swings without training; this task is for going higher than it can.
"""

from copy import deepcopy
from dataclasses import fields, replace

from mjlab.entity import EntityCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg
from mjlab_microduck.wonderduck.actuator.fitted_bam import configure_calibration
from mjlab_microduck.wonderduck.robot.resources import ROBOT_XML, require_current_calibration
from mjlab_microduck.wonderduck.robot.wonderduck_constants import FULL_CONTACT_ROBOT_CFG
from mjlab_microduck.wonderduck.swing.model import SEATED_POSITION, seated_joint_positions
from mjlab_microduck.wonderduck.swing.simulate import LOSS_RANGE, build_swing_spec
from . import swing_terms as terms
from .geometry import HEAD_BODY_NAMES
from .wonderduck_velocity_env_cfg import VelocityPpoCfg

EPISODE_S = 24.0
STEPS_PER_ITERATION = 48
ACTION_SCALE = 0.7  # Radians of joint target per unit of action, as on Microduck.


def get_swing_spec():
    return build_swing_spec(ROBOT_XML)


def get_swing_display_spec():
    return build_swing_spec(ROBOT_XML, display=True)


def make_swing_config(*, play=False):
    cfg = deepcopy(make_microduck_velocity_env_cfg(play=play))

    # Robot, servos and swing.
    actuator, = cfg.scene.entities["robot"].articulation.actuators
    parameters = require_current_calibration()
    robot = deepcopy(FULL_CONTACT_ROBOT_CFG)
    robot.spec_fn = get_swing_display_spec if play else get_swing_spec
    robot.init_state = EntityCfg.InitialStateCfg(
        pos=SEATED_POSITION, joint_pos=seated_joint_positions(), joint_vel={".*": 0.0})
    robot.articulation = replace(robot.articulation, actuators=(
        replace(actuator, motor_name=None, model=None, json_path=str(parameters)),))
    cfg.scene.entities = {"robot": robot}
    configure_calibration(cfg, parameters, "official")
    cfg.scene.sensors = ()
    # The cords hang from fixed points in the world, which mjlab does not move
    # with each robot's place in the grid. Robots never touch each other anyway.
    cfg.scene.env_spacing = 0.0
    cfg.episode_length_s = EPISODE_S
    cfg.viewer.lookat, cfg.viewer.distance = (0.0, 0.0, 0.4), 1.3
    cfg.viewer.origin_type = cfg.viewer.OriginType.WORLD
    cfg.actions["joint_pos"].scale = ACTION_SCALE

    # The policy sees what the robot can measure. The critic also sees the swing.
    twist = cfg.commands["twist"]
    twist.rel_standing_envs = 1.0
    twist.debug_vis = False
    del cfg.commands["head_pose"], cfg.commands["body_pose"]
    actor, critic = (cfg.observations[group].terms for group in ("actor", "critic"))
    for name in ("foot_height", "foot_air_time", "foot_contact", "foot_contact_forces"):
        critic.pop(name, None)
    actor["command"] = ObservationTermCfg(func=terms.heading_cue)
    critic["command"] = ObservationTermCfg(func=terms.critic_peaks)
    for group in (actor, critic):
        group["head_command"] = ObservationTermCfg(func=terms.zero_pad, params={"size": 4})
    actor["body_command"] = ObservationTermCfg(func=terms.zero_pad, params={"size": 6})
    critic["body_command"] = ObservationTermCfg(func=terms.critic_swing_state)
    for name, amplitude in (("base_ang_vel", .06), ("projected_gravity", .03), ("joint_pos", .01)):
        actor[name].noise = replace(actor[name].noise, n_min=-amplitude, n_max=amplitude)

    cfg.rewards = {
        "new_peak": RewardTermCfg(func=terms.new_peak, weight=200.0),
        "height": RewardTermCfg(func=terms.height, weight=12.0),
        "energy": RewardTermCfg(func=terms.energy, weight=0.5),
        "sideways": RewardTermCfg(func=terms.sideways, weight=-1.0),
        "twist": RewardTermCfg(func=terms.twist, weight=-1.0),
        "slack": RewardTermCfg(func=terms.slack, weight=-4.0),
        "dof_pos_limits": RewardTermCfg(func=envs_mdp.joint_pos_limits, weight=-1.0),
        "action_rate_l2": RewardTermCfg(func=envs_mdp.action_rate_l2, weight=-0.03),
        "joint_torques_l2": RewardTermCfg(func=microduck_mdp.joint_torques_l2, weight=-0.001)}

    # Every run starts hanging still. Nothing pushes the duck.
    for name in ("foot_friction", "push_robot", "randomize_base_orientation"):
        cfg.events.pop(name, None)
    cfg.events["reset_base"].params.update(pose_range={}, velocity_range={})
    cfg.events["reset_robot_joints"].params.update(position_range=(-0.02, 0.02), velocity_range=(0.0, 0.0))
    if not play:
        cfg.events["randomize_head_com"].params["asset_cfg"].body_names = HEAD_BODY_NAMES
        cfg.events["randomize_joint_friction"].func = microduck_mdp.randomize_bam_friction
    cfg.events["swing_losses"] = EventTermCfg(
        func=terms.randomize_swing_losses, mode="reset", params={"damping_range": LOSS_RANGE})

    # Swinging high is not a fall.
    cfg.terminations = {name: cfg.terminations[name] for name in ("time_out", "nan_state")}
    cfg.terminations["nan_state"].params = {}
    cfg.curriculum = {}
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = 1 if play else 4096
    cfg.seed = 42

    agent = deepcopy(MicroduckRlCfg)
    agent.algorithm = VelocityPpoCfg(**{
        field.name: getattr(agent.algorithm, field.name) for field in fields(agent.algorithm)})
    agent.algorithm.gamma = 0.995  # One swing takes 1.4 s, so rewards arrive late.
    agent.actor.distribution_cfg = dict(agent.actor.distribution_cfg, init_std=0.3)
    agent.clip_actions = 1.0
    agent.num_steps_per_env = STEPS_PER_ITERATION
    agent.seed = 42
    agent.max_iterations = 5000
    agent.save_interval = 250
    agent.resume = False
    agent.load_run = agent.load_checkpoint = ""
    agent.logger = "tensorboard"
    agent.upload_model = False
    agent.experiment_name = "wonderduck_swing"
    agent.run_name = "swing"
    return cfg, agent
