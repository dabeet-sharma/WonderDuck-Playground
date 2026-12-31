"""Balance on a free-rolling basketball and roll it slowly on command.

Port of Microduck Playground's basketball recipe to the WonderDuck's geometry,
collision shapes and calibrated servos. The released-style actor is blind: it
sees only the robot's own sensors and uses an LSTM to infer the ball's motion.
"""

from copy import deepcopy
from dataclasses import fields, replace

from mjlab.entity import EntityCfg
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.sensor import ContactMatch
from mjlab_microduck.tasks.mdp import randomize_bam_friction
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg
from mjlab_microduck.wonderduck.actuator.fitted_bam import configure_calibration
from mjlab_microduck.wonderduck.robot.resources import require_current_calibration
from mjlab_microduck.wonderduck.robot.wonderduck_constants import (
    WONDERDUCK_HOME_BASE_HEIGHT, make_wonderduck_contact_robot_cfg)
from . import basketball_terms as terms
from .geometry import HEAD_BODY_NAMES
from .wonderduck_velocity_env_cfg import VelocityPpoCfg

EPISODE_S = 10.0
ASSIST_LEVELS = (1.0, 0.5, 0.25, 0.1, 0.03, 0.0)
# A policy that already balances only needs a short settling-in. With a pinned
# ball it could not follow any speed command.
STEER_ASSIST_LEVELS = (0.03, 0.0)
COMMAND_RANGES = dict(lin_vel_x=(-0.15, 0.15), lin_vel_y=(-0.10, 0.10), ang_vel_z=(-0.5, 0.5))
PUSH_SPEED = 0.09
# Root height above the ball's top when both soles touch it in the home pose. The
# feet straddle the top, so this is 6 mm lower than standing on a flat floor.
ROOT_HEIGHT = WONDERDUCK_HOME_BASE_HEIGHT - 0.006
STEER_LINEAR_STD = 0.1
STEER_TURN_STD = 0.4
STEER_TIGHT_LINEAR_STD = 0.06
SOLE_GAP = 0.002  # Foot site to ball surface with the sole tangent to the ball.

_WALKING_ONLY_REWARDS = (
    "air_time", "foot_clearance", "foot_swing_height", "foot_slip",
    "head_pose_tracking", "head_pose_bias", "body_pose_tracking")


def make_basketball_config(*, play=False, blind=True, steer=False, tight=False):
    """Build the task. `steer` is the follow-up that trains command following.

    `tight` is a second steering try: the first one stopped at half the requested speed.
    """
    cfg = deepcopy(make_microduck_velocity_env_cfg(play=play))
    assist_levels = STEER_ASSIST_LEVELS if steer else ASSIST_LEVELS

    # Robot, servos and ball.
    actuator, = cfg.scene.entities["robot"].articulation.actuators
    parameters = require_current_calibration()
    actuator = replace(actuator, motor_name=None, model=None, json_path=str(parameters))
    robot = make_wonderduck_contact_robot_cfg()
    robot.articulation = replace(robot.articulation, actuators=(actuator,))
    cfg.scene.entities = {"robot": robot, "ball": EntityCfg(spec_fn=terms.basketball_spec)}
    configure_calibration(cfg, parameters, "official")
    cfg.scene.env_spacing = max(cfg.scene.env_spacing, 2.5)
    # GPU memory grows with these limits. The most seen, with robots flailing on
    # the floor, was 24 contact candidates per robot on average and 113
    # constraints for a single robot.
    cfg.sim.nconmax = 48
    cfg.sim.njmax = 300
    cfg.episode_length_s = EPISODE_S
    cfg.viewer.distance = 1.2
    # The robot's own program stops every joint target at the joint's limits, so
    # the policy has to learn with the same stop.
    spec = robot.spec_fn()
    cfg.actions["joint_pos"].clip = {
        f"^{name}$": tuple(float(limit) for limit in spec.joint(name).range)
        for name in robot.init_state.joint_pos}
    cfg.actions["ball_assist"] = terms.BallAssistCfg(levels=(0.0,) if play else assist_levels)

    # The support surface is the ball, so foot contact is measured against it.
    for sensor in cfg.scene.sensors:
        if sensor.name == "feet_ground_contact":
            sensor.secondary = ContactMatch(mode="body", pattern="ball", entity="ball")

    # Commands and observations.
    twist = cfg.commands["twist"]
    for name, bounds in COMMAND_RANGES.items():
        setattr(twist.ranges, name, bounds)
    twist.rel_forward_envs = 0.0
    del cfg.commands["head_pose"], cfg.commands["body_pose"]
    for group in ("actor", "critic"):
        observations = cfg.observations[group].terms
        for name, size in (("head_command", 4), ("body_command", 6)):
            observations[name] = deepcopy(observations[name])
            observations[name].func = terms.zero_pad
            observations[name].params = {"size": size}
        if group == "critic" or not blind:
            observations["body_command"].func = terms.ball_state
            observations["body_command"].params = {}
    for name, amplitude in (("base_ang_vel", .06), ("projected_gravity", .03), ("joint_pos", .01)):
        term = cfg.observations["actor"].terms[name]
        term.noise = replace(term.noise, n_min=-amplitude, n_max=amplitude)

    # Rewards.
    for name in _WALKING_ONLY_REWARDS:
        del cfg.rewards[name]
    # Soles have to roll inward to lie on a sphere.
    for name in ("std_standing", "std_walking", "std_running"):
        cfg.rewards["pose"].params[name] = {**cfg.rewards["pose"].params[name], r".*hip_roll.*": 0.2}
    cfg.rewards["track_linear_velocity"].weight = 1.0
    cfg.rewards["track_angular_velocity"].weight = 0.5
    cfg.rewards["action_rate_l2"].weight = -0.05
    cfg.rewards["upright"] = RewardTermCfg(func=terms.upright, weight=1.0, params={"std": 0.3})
    cfg.rewards["centered"] = RewardTermCfg(func=terms.centered, weight=2.0, params={"std": 0.04})
    cfg.rewards["feet_on_ball"] = RewardTermCfg(func=terms.feet_on_ball, weight=1.0, params={
        "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
        "sole_gap": SOLE_GAP, "std": 0.02})
    cfg.rewards["height"] = RewardTermCfg(
        func=terms.standing_height, weight=1.0, params={"root_height": ROOT_HEIGHT, "std": 0.03})
    cfg.rewards["ball_speed"] = RewardTermCfg(func=terms.ball_speed_l2, weight=-0.05)
    if steer:
        # The first policy balanced but ignored commands: at these small speeds
        # the wide walking kernels pay 80% for standing still, and its yaw wobble
        # of about 1.4 rad/s sat on the flat part of the turning kernel.
        cfg.rewards["track_linear_velocity"].weight = 2.0
        cfg.rewards["track_linear_velocity"].params["std"] = STEER_LINEAR_STD
        cfg.rewards["track_angular_velocity"].weight = 1.0
        cfg.rewards["track_angular_velocity"].params["std"] = STEER_TURN_STD
        cfg.rewards["turn_error"] = RewardTermCfg(
            func=terms.turn_error_l2, weight=-0.2, params={"command_name": "twist", "limit": 2.0})
        if tight:
            # Following half the request already earned two thirds of the tracking
            # pay, so the rest was not worth a fall. A squared cost keeps pulling.
            cfg.rewards["track_linear_velocity"].params["std"] = STEER_TIGHT_LINEAR_STD
            cfg.rewards["speed_error"] = RewardTermCfg(
                func=terms.speed_error_l2, weight=-40.0, params={"command_name": "twist", "limit": 0.3})
            del cfg.rewards["ball_speed"]  # It charged the ball for going where it was sent.
        # Falls after 10 s were the first policy's main failure.
        cfg.episode_length_s = 2 * EPISODE_S

    # Falling, resets, pushes and randomization.
    del cfg.terminations["fell_over"]
    cfg.terminations["fell"] = TerminationTermCfg(func=terms.fell_off, params={
        "max_tilt_deg": 55.0, "min_height": 0.045, "max_offset": 0.16})
    del cfg.events["reset_base"], cfg.events["reset_robot_joints"]
    ball_friction = cfg.events.pop("foot_friction")
    ball_friction.params["asset_cfg"] = SceneEntityCfg("ball", geom_names=("ball_sphere",))
    ball_friction.params["ranges"] = (0.6, 1.3)
    cfg.events = {
        "reset_on_ball": EventTermCfg(func=terms.reset_on_ball, mode="reset", params={
            "root_height": ROOT_HEIGHT, "xy_noise": 0.01, "tilt_noise_deg": 2.0, "joint_noise": 0.05}),
        "ball_friction": ball_friction,
        **cfg.events}
    cfg.events["randomize_head_com"].params["asset_cfg"].body_names = HEAD_BODY_NAMES
    cfg.events["randomize_joint_friction"].func = randomize_bam_friction
    cfg.events["push_robot"].params["velocity_range"] = {
        axis: (-PUSH_SPEED, PUSH_SPEED) for axis in ("x", "y")}

    # Curricula: drop those of removed terms, add the fading assist.
    for name, term in list(cfg.curriculum.items()):
        if (term.params.get("command_name", "twist") not in cfg.commands
                or term.params.get("reward_name", "pose") not in cfg.rewards):
            del cfg.curriculum[name]
    if not play:
        cfg.curriculum["ball_assist"] = CurriculumTermCfg(func=terms.assist_curriculum, params={
            "levels": assist_levels, "promote_s": 6.0, "demote_s": 1.5})
    # The walking ramp to -1.0 would tax the constant small corrections that
    # balancing needs. The playground's released policy trained at -0.2.
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
        {"step": 0, "weight": -0.05}, {"step": 1500 * 24, "weight": -0.1},
        {"step": 3000 * 24, "weight": -0.2}]
    if steer:  # Starts from a policy that already moves smoothly.
        cfg.rewards["action_rate_l2"].weight = -0.2
        cfg.curriculum["action_rate_weight"].params["weight_stages"] = [{"step": 0, "weight": -0.2}]
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = 1 if play else 4096
    cfg.seed = 42

    agent = deepcopy(MicroduckRlCfg)
    agent.algorithm = VelocityPpoCfg(**{
        field.name: getattr(agent.algorithm, field.name) for field in fields(agent.algorithm)})
    if blind:
        agent.actor.class_name = "RNNModel"
        agent.actor.rnn_type = "lstm"
        agent.actor.rnn_hidden_dim = 256
        agent.actor.rnn_num_layers = 1
    agent.seed = 42
    agent.max_iterations = 4000 if steer else 8000
    agent.save_interval = 250
    agent.resume = False
    agent.load_run = agent.load_checkpoint = ""
    agent.logger = "tensorboard"
    agent.upload_model = False
    agent.experiment_name = "wonderduck_basketball"
    agent.run_name = ("basketball" if blind else "basketball_ball_state") + ("_steer" if steer else "") + ("_tight" if tight else "")
    return cfg, agent
