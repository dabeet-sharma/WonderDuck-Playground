"""Headstand recipe: tip forward from standing, stop on the head, and balance.

Exported policies fit the headstand slot already present in the robot runtime
(``command_encoding = headstand_phase``). Measured model facts behind the
numbers below are recorded in ``experiments/headstand/README.md``.
"""

from copy import deepcopy
from dataclasses import replace
import math

from mjlab.envs import mdp as envs_mdp
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_roulade_env_cfg import (
    MicroduckRouladeRlCfg, make_microduck_roulade_env_cfg,
)
from mjlab_microduck.wonderduck.actuator.fitted_bam import configure_calibration
from mjlab_microduck.wonderduck.headstand_pose import GOAL_PITCH, GOAL_POSE, HEAD_GEOMS
from mjlab_microduck.wonderduck.robot.resources import require_current_calibration
from mjlab_microduck.wonderduck.robot.wonderduck_constants import make_wonderduck_contact_robot_cfg
from mjlab_microduck.wonderduck.robot.wonderduck_contact import (
    GROUND_CONTACT_GEOMS, GROUND_UPPER_FOOT_GEOMS,
)

from . import headstand_terms as terms

EPISODE_LENGTH_S = 8.0
STEPS_PER_ITERATION = 24
PUSH_SPEED = 0.05

HEAD_BODIES = ("head_pitch", "neck_pitch", "head_yaw", "head_roll", "mouth")
OTHER_GEOMS = tuple(name for name in (*GROUND_CONTACT_GEOMS.values(), *GROUND_UPPER_FOOT_GEOMS)
                    if name not in HEAD_GEOMS)


def _ground_sensor(name, geoms, **kwargs):
    return ContactSensorCfg(
        name=name,
        primary=ContactMatch(mode="geom", pattern=tuple(f"^{geom}$" for geom in geoms),
                             entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        num_slots=1, **kwargs)


def make_headstand_config(*, play=False):
    """Return the environment and learning settings."""
    env = make_microduck_roulade_env_cfg(play=play)
    agent = deepcopy(MicroduckRouladeRlCfg)

    robot = make_wonderduck_contact_robot_cfg(delay_min_lag=3, delay_max_lag=6)
    env.scene.entities = {"robot": robot}
    configure_calibration(env, require_current_calibration(), "official")
    kept = tuple(sensor for sensor in env.scene.sensors
                 if sensor.name in ("feet_ground_contact", "self_collision"))
    env.scene.sensors = kept + (
        _ground_sensor(terms.HEAD_SENSOR, HEAD_GEOMS, fields=("found", "force"), reduce="netforce"),
        _ground_sensor(terms.OTHER_SENSOR, OTHER_GEOMS, fields=("found",), reduce="none"),
    )
    # The robot's own program stops every joint target at the joint's limits.
    spec = robot.spec_fn()
    env.actions["joint_pos"].clip = {
        f"^{name}$": tuple(float(limit) for limit in spec.joint(name).range)
        for name in robot.init_state.joint_pos}
    # GPU memory grows with these limits. The most seen with robots thrashing
    # on the floor was 22 contact candidates per robot on average and 138
    # constraints for a single robot.
    env.sim.nconmax = 48
    env.sim.njmax = 300
    env.episode_length_s = EPISODE_LENGTH_S

    env.commands = {"twist": terms.HeadstandPhaseCommandCfg()}

    # Reset and randomization. All floor contacts matter here, not just the feet.
    del env.events["set_roulade_state"]
    env.events["set_headstand_state"] = EventTermCfg(
        func=terms.HeadstandReset, mode="reset", params=dict(
            standing_prob=0.3, tipping_prob=0.2, motion_prob=0.25, goal_pose=GOAL_POSE, goal_pitch=GOAL_PITCH))
    env.events["randomize_head_com"].params["asset_cfg"].body_names = HEAD_BODIES
    friction = env.events["foot_friction"].params
    friction["asset_cfg"].geom_names = HEAD_GEOMS + OTHER_GEOMS
    friction["ranges"] = (0.4, 1.3)
    env.events["push_robot"] = EventTermCfg(
        func=envs_mdp.push_by_setting_velocity, mode="interval", interval_range_s=(2.0, 4.0),
        params=dict(velocity_range={axis: (-PUSH_SPEED, PUSH_SPEED) for axis in ("x", "y")}))
    env.observations["actor"].terms["joint_pos"].noise = replace(
        env.observations["actor"].terms["joint_pos"].noise, n_min=-0.01, n_max=0.01)

    for name in [name for name in env.rewards if name.startswith("roulade_")]:
        del env.rewards[name]
    del env.rewards["arrival_damping"]
    goal = dict(goal_pitch=GOAL_PITCH)
    env.rewards.update(
        headstand_progress=RewardTermCfg(func=terms.headstand_progress, weight=8.0),
        headstand_inverted=RewardTermCfg(func=terms.headstand_inverted, weight=1.0),
        headstand_hold=RewardTermCfg(func=terms.headstand_hold, weight=3.0, params=dict(goal)),
        headstand_pose=RewardTermCfg(func=terms.headstand_pose, weight=1.0,
                                     params=dict(goal, goal_pose=GOAL_POSE)),
        headstand_still=RewardTermCfg(func=terms.headstand_still, weight=1.0, params=dict(goal)),
        not_inverted=RewardTermCfg(func=terms.not_inverted, weight=-0.5),
        lateral_tilt=RewardTermCfg(func=terms.lateral_tilt, weight=-1.0),
        head_force_excess=RewardTermCfg(func=terms.head_force_excess, weight=-0.02),
        fell=RewardTermCfg(func=envs_mdp.is_terminated, weight=-50.0),
    )
    env.terminations["fell_from_headstand"] = TerminationTermCfg(
        func=terms.fell_from_headstand, time_out=False)

    del env.curriculum["roulade_spawn_mix"]
    del env.curriculum["arrival_damping_weight"]
    env.curriculum["headstand_starts"] = CurriculumTermCfg(
        func=microduck_mdp.event_param_curriculum, params=dict(
            event_name="set_headstand_state", param_stages=[
                dict(step=0, params=dict(standing_prob=0.3, tipping_prob=0.2, motion_prob=0.25)),
                dict(step=2000 * STEPS_PER_ITERATION,
                     params=dict(standing_prob=0.5, tipping_prob=0.1, motion_prob=0.25)),
                dict(step=5000 * STEPS_PER_ITERATION,
                     params=dict(standing_prob=0.75, tipping_prob=0.05, motion_prob=0.15)),
            ]))
    if play:
        env.curriculum.pop("headstand_starts")
        env.events["set_headstand_state"].params.update(
            standing_prob=1.0, tipping_prob=0.0, motion_prob=0.0)

    env.scene.num_envs = env.scene.terrain.num_envs = 4096
    env.seed = agent.seed = 42
    agent.algorithm.symmetry_cfg = dict(
        agent.algorithm.symmetry_cfg,
        data_augmentation_func="mjlab_microduck.wonderduck.tasks.headstand_terms.headstand_symmetry")
    agent.max_iterations = 10000
    agent.save_interval = 250
    agent.logger = "tensorboard"
    agent.upload_model = False
    agent.experiment_name = "wonderduck_headstand"
    agent.run_name = "headstand"
    return env, agent
