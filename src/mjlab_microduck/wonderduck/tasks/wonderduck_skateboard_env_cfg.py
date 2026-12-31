"""Push off, ride at a requested speed and turn rate, brake and hold still, standing sideways.

A person puts the duck on the board. The policy starts out able to stand on it, see
``skateboard_runner.py``.
"""

from copy import deepcopy
from dataclasses import fields, replace

from mjlab.entity import EntityCfg
from mjlab.envs.mdp import dr, is_terminated
from mjlab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.sensor import ContactMatch

from mjlab_microduck.tasks.mdp import randomize_bam_friction
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg
from mjlab_microduck.tasks.symmetry import SYMMETRY_CFG
from mjlab_microduck.wonderduck.actuator.fitted_bam import configure_calibration
from mjlab_microduck.wonderduck.robot.resources import require_current_calibration
from mjlab_microduck.wonderduck.robot.wonderduck_constants import (
    WONDERDUCK_HOME_BASE_HEIGHT, make_wonderduck_contact_robot_cfg)
from . import skateboard_terms as terms
from .geometry import HEAD_BODY_NAMES
from .wonderduck_velocity_env_cfg import VelocityPpoCfg

EPISODE_S = 12.
STEPS_PER_ITERATION = 24
STANCE = .0425         # Half the distance between the feet in the home pose.
FOOT_FORWARD = -.0018  # Middle of the soles, ahead of the trunk's origin.
LOOK_ANGLE = 1.2
# Riding low with a foot on the floor is easy to find, but not good. Forbidding it at once makes
# the duck stand still or fall as it jumps up, so these costs grow, in stages of 250 rounds.
TIGHTEN = {"resting_foot": (-.25, -.5, -1., -1.5, -2.), "crouching": (-.5, -1., -2., -3., -4.),
           "slouching": (-.25, -.5, -1., -2., -3.)}

_WALKING_ONLY_REWARDS = (
    "track_linear_velocity", "track_angular_velocity", "air_time", "foot_clearance", "foot_swing_height",
    "foot_slip", "head_pose_tracking", "head_pose_bias", "body_pose_tracking")


def make_skateboard_config(*, play=False):
    cfg = deepcopy(make_microduck_velocity_env_cfg(play=play))

    # Robot, servos and board.
    actuator, = cfg.scene.entities["robot"].articulation.actuators
    parameters = require_current_calibration()
    actuator = replace(actuator, motor_name=None, model=None, json_path=str(parameters))
    robot = make_wonderduck_contact_robot_cfg()
    robot.articulation = replace(robot.articulation, actuators=(actuator,))
    cfg.scene.entities = {"robot": robot, "board": EntityCfg(spec_fn=terms.skateboard_spec)}
    configure_calibration(cfg, parameters, "official")
    # GPU memory grows with these limits: 200 contacts for each robot do not fit in 12 GB.
    cfg.sim.nconmax, cfg.sim.njmax = 48, 300
    # The robot's own program stops every joint target at the joint's limits.
    spec = robot.spec_fn()
    cfg.actions["joint_pos"].clip = {
        f"^{name}$": tuple(float(limit) for limit in spec.joint(name).range) for name in robot.init_state.joint_pos}
    # With the default friction model, a parked board slowly creeps on its wheels.
    cfg.sim.mujoco.cone, cfg.sim.mujoco.impratio = "elliptic", 10.
    cfg.episode_length_s = EPISODE_S
    cfg.viewer.distance = 1.2
    for sensor in cfg.scene.sensors:
        if sensor.name == "feet_ground_contact":
            sensor.secondary = ContactMatch(mode="body", pattern="skateboard", entity="board")

    # Commands and observations.
    feet = SceneEntityCfg("robot", site_names=("left_foot", "right_foot"), preserve_order=True)
    head = SceneEntityCfg("robot", body_names=("head_roll",))
    cfg.commands = {"twist": terms.RideCommandCfg()}
    for group in ("actor", "critic"):
        observations = cfg.observations[group].terms
        for name, first, size in (("head_command", 0, 4), ("body_command", 4, 6)):
            observations[name] = ObservationTermCfg(func=terms.ride_inputs, params={"first": first, "size": size})
    cfg.observations["critic"].terms["board_state"] = ObservationTermCfg(
        func=terms.board_state, params={"asset_cfg": feet})
    for name, amplitude in (("base_ang_vel", .06), ("projected_gravity", .03), ("joint_pos", .01)):
        term = cfg.observations["actor"].terms[name]
        term.noise = replace(term.noise, n_min=-amplitude, n_max=amplitude)

    # Rewards.
    for name in _WALKING_ONLY_REWARDS:
        del cfg.rewards[name]
    for name, func, weight, params in (
            ("ride_speed", terms.track_ride_speed, 5., {"std": .08}),
            ("ride_turn", terms.track_ride_turn, 1.5, {"std": .15}),
            ("over_board", terms.over_board, 1., {"std": .04}),
            ("feet_on_deck", terms.feet_on_deck, 2., {"asset_cfg": feet, "stance": STANCE, "std": .03}),
            ("push", terms.push_with_rear_foot, 4., {"asset_cfg": feet, "speed": .3}),
            ("restless", terms.restless, -4., {}),
            ("resting_foot", terms.resting_foot, TIGHTEN["resting_foot"][0], {"asset_cfg": feet, "height": .012}),
            ("crouching", terms.crouching, TIGHTEN["crouching"][0], {
                "head_cfg": head, "trunk_height": .115, "head_height": .19}),
            ("slouching", terms.slouching, TIGHTEN["slouching"][0], {
                "asset_cfg": feet, "head_cfg": head, "height": .012, "trunk_height": .115, "head_height": .19}),
            ("fell", is_terminated, -100., {}),
            ("look_ahead", terms.look_ahead, .3, {
                "asset_cfg": SceneEntityCfg("robot", joint_names=("head_yaw",)),
                "angle": LOOK_ANGLE, "std": .5})):
        cfg.rewards[name] = RewardTermCfg(func=func, weight=weight, params=params)
    # Swaying is what drives the board, so leave room for it.
    cfg.rewards["upright"].weight = 1.
    cfg.rewards["pose"].weight = .3
    cfg.rewards["body_ang_vel"].weight = -.02
    cfg.rewards["action_rate_l2"].weight = -.05

    # Falling, resets and randomization.
    del cfg.terminations["fell_over"]
    cfg.terminations["fell"] = TerminationTermCfg(func=terms.fell, params={
        "asset_cfg": feet, "head_cfg": head, "max_tilt_deg": 55., "min_height": .07, "min_head_height": .09})
    del cfg.events["reset_base"], cfg.events["reset_robot_joints"]
    cfg.events = {
        "reset_on_board": EventTermCfg(func=terms.reset_on_board, mode="reset", params={
            "pushing": 0. if play else .35, "root_height": WONDERDUCK_HOME_BASE_HEIGHT,
            "foot_forward": FOOT_FORWARD, "xy_noise": .008, "yaw_noise": .1, "tilt_noise_deg": 3.,
            "joint_noise": .05}),
        "bearing_friction": EventTermCfg(func=dr.joint_friction, mode="reset", params={
            "asset_cfg": SceneEntityCfg("board", joint_names=(".*_wheel",)),
            "operation": "scale", "ranges": (.4, 2.)}),
        "truck_stiffness": EventTermCfg(func=dr.joint_stiffness, mode="reset", params={
            "asset_cfg": SceneEntityCfg("board", joint_names=(".*_steer",)),
            "operation": "scale", "ranges": (.6, 1.6)}),
        **cfg.events}
    cfg.events["foot_friction"].params["ranges"] = (.6, 1.3)
    cfg.events["randomize_head_com"].params["asset_cfg"].body_names = HEAD_BODY_NAMES
    cfg.events["randomize_joint_friction"].func = randomize_bam_friction
    cfg.events["push_robot"].params["velocity_range"] = {axis: (-.08, .08) for axis in ("x", "y")}

    # Drop the schedules of removed terms.
    for name, term in list(cfg.curriculum.items()):
        if (term.params.get("command_name", "twist") not in cfg.commands
                or term.params.get("reward_name", "pose") not in cfg.rewards
                or name == "standing_envs"):
            del cfg.curriculum[name]
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
        {"step": 0, "weight": -.05}, {"step": 1500 * STEPS_PER_ITERATION, "weight": -.1}, {"step": 3000 * STEPS_PER_ITERATION, "weight": -.2}]
    for name, weights in TIGHTEN.items():
        cfg.curriculum[f"{name}_weight"] = replace(cfg.curriculum["action_rate_weight"], params={
            "reward_name": name, "weight_stages": [
                {"step": 250 * stage * STEPS_PER_ITERATION, "weight": weight} for stage, weight in enumerate(weights)]})
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = 1 if play else 4096
    cfg.seed = 42

    agent = deepcopy(MicroduckRlCfg)
    agent.algorithm = VelocityPpoCfg(**{
        field.name: getattr(agent.algorithm, field.name) for field in fields(agent.algorithm)})
    agent.algorithm.symmetry_cfg = deepcopy(SYMMETRY_CFG)
    agent.algorithm.entropy_coef = .003  # With .01 the noise grew until crouching low paid best.
    agent.seed = 42
    agent.max_iterations = 6000
    agent.save_interval = 250
    agent.resume = False
    agent.load_run = agent.load_checkpoint = ""
    agent.logger = "tensorboard"
    agent.upload_model = False
    agent.experiment_name = "wonderduck_skateboard"
    agent.run_name = "skateboard"
    return cfg, agent
