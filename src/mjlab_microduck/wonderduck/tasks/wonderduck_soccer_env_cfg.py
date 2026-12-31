"""Learned soccer: improve on the CPU planner, starting from the walking policy.

At iteration 0 the policy is the released walker following the same steering as
``wonderduck.soccer``. Training can only change how it touches the ball: it adds
the ball's position to the inputs, and pays for ball progress and goals.
"""

from copy import deepcopy
from dataclasses import fields
import math

import mujoco
import torch
from mjlab.entity import EntityCfg
from mjlab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.manager_base import ManagerTermBase

from mjlab_microduck.robot.microduck_constants import MICRODUCK_BALL_CFG, get_ball_spec
from mjlab_microduck.tasks.mdp import ball_pos_in_base, ball_vel_in_base
from mjlab_microduck.tasks.microduck_velocity_env_cfg import make_microduck_velocity_env_cfg
from mjlab_microduck.wonderduck.soccer.arena import BALL_RADIUS, GOAL_WIDTH, GOAL_X, ArenaCfg
from .soccer_commands import SoccerCommandCfg, SoccerViewCfg
from .soccer_learning import SoccerPpoCfg
from .wonderduck_velocity_env_cfg import make_velocity_config

EPISODE_LENGTH_S = 20.
# The walker's own objectives, in their basic form. They keep the gait while the
# ball terms reshape it. In the first training run they had almost their walking
# weights, which a duck that stands still collects as well: it stopped scoring
# within 250 rounds. So they are small here, and the ball pays the most.
WALKING_REWARDS = ("track_linear_velocity", "track_angular_velocity", "upright", "pose",
                   "body_ang_vel", "angular_momentum", "dof_pos_limits", "action_rate_l2",
                   "foot_slip", "self_collisions", "head_pose_tracking")
STEERING_WEIGHT = .5
STEERING_STD = {"track_linear_velocity": .2, "track_angular_velocity": .4}
POSTURE_WEIGHTS = {"upright": .5, "pose": .1, "head_pose_tracking": .5}
ACTION_RATE_WEIGHT = -.3
PROGRESS_WEIGHT = 30.  # Per metre the ball gets closer to the goal.
GOAL_BONUS = 30.
WIDE_PENALTY = 15.
ACTION_LIMIT = 6.        # Of the network's raw output, in radians from home at scale 1.


def rolling_ball_spec():
    """The kick task's ball, with rolling resistance enabled."""
    spec = get_ball_spec()
    spec.geom("ball_geom").condim = 6
    return spec


def ball_on_pitch(env):
    """Ball position relative to each environment's own pitch."""
    return env.scene["ball"].data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]


def over_line(env):
    return ball_on_pitch(env)[:, 0] > GOAL_X + BALL_RADIUS


def scored(env):
    return over_line(env) & (ball_on_pitch(env)[:, 1].abs() < GOAL_WIDTH / 2)


def shot_wide(env):
    return over_line(env) & ~scored(env)


def goal_event(env):
    return scored(env).float() / env.step_dt


def wide_event(env):
    return shot_wide(env).float() / env.step_dt


class BallProgress(ManagerTermBase):
    """Pay for the change in ball-to-goal distance, so holding still pays nothing."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self.previous = torch.full((env.num_envs,), math.nan, device=env.device)

    def reset(self, env_ids=None):
        self.previous[slice(None) if env_ids is None else env_ids] = math.nan

    def __call__(self, env):
        ball = ball_on_pitch(env)
        distance = (ball - ball.new_tensor((GOAL_X + .08, 0.))).norm(dim=1)
        change = torch.nan_to_num(self.previous - distance, nan=0.)
        self.previous = distance.clone()
        return change / env.step_dt


def reset_pitch(env, env_ids, robot_distance, near_probability, near_distance):
    """Random ball, and the robot around it: the CPU arena's starting layout.

    Some episodes begin lined up behind the ball, to give more practice at the
    touch itself than a full approach allows.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    n, device = len(env_ids), env.device
    robot, ball = env.scene["robot"], env.scene["ball"]
    origins = env.scene.env_origins[env_ids]

    def uniform(low, high):
        return torch.rand(n, device=device) * (high - low) + low

    ball_xy = torch.stack((uniform(0., .6), uniform(-.5, .5)), dim=1)
    around, yaw = uniform(-math.pi, math.pi), uniform(-math.pi, math.pi)
    distance = uniform(*robot_distance)
    near = torch.rand(n, device=device) < near_probability
    behind = torch.atan2(ball_xy[:, 1], ball_xy[:, 0] - GOAL_X - .08)  # Goal to ball.
    around = torch.where(near, behind + uniform(-.3, .3), around)
    yaw = torch.where(near, behind + math.pi + uniform(-.3, .3), yaw)
    distance = torch.where(near, uniform(*near_distance), distance)
    robot_xy = ball_xy + distance[:, None] * torch.stack((around.cos(), around.sin()), dim=1)

    pose = env.sim.data.qpos[env_ids][:, robot.indexing.free_joint_q_adr].clone()
    pose[:, :2] = robot_xy + origins[:, :2]
    pose[:, 3:] = 0.
    pose[:, 3], pose[:, 6] = (yaw / 2).cos(), (yaw / 2).sin()
    robot.write_root_link_pose_to_sim(pose, env_ids)
    ball_pose = torch.zeros(n, 7, device=device)
    ball_pose[:, :2] = ball_xy + origins[:, :2]
    ball_pose[:, 2] = origins[:, 2] + BALL_RADIUS
    ball_pose[:, 3] = 1.
    ball.write_root_link_pose_to_sim(ball_pose, env_ids)
    ball.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=device), env_ids)


def make_soccer_config(*, play=False):
    cfg, agent = make_velocity_config(play=play)
    walking = make_microduck_velocity_env_cfg(play=play).rewards
    ball = deepcopy(MICRODUCK_BALL_CFG)
    ball.spec_fn = rolling_ball_spec
    cfg.scene.entities["ball"] = ball  # The robot must stay first.
    cfg.episode_length_s = EPISODE_LENGTH_S
    # Measured with flailing robots: 14 contacts on average, and at most 72
    # constraints for a single robot.
    cfg.sim.nconmax = 50
    cfg.sim.njmax = 300
    # The robot's own program stops every joint target at the joint's limits, so
    # the policy has to learn with the same stop.
    robot = cfg.scene.entities["robot"]
    spec = robot.spec_fn()
    cfg.actions["joint_pos"].clip = {
        f"^{name}$": tuple(float(limit) for limit in spec.joint(name).range)
        for name in robot.init_state.joint_pos}

    cfg.commands = {"twist": SoccerCommandCfg(),
                    "head_pose": SoccerViewCfg(attribute="head"),
                    "body_pose": SoccerViewCfg(attribute="ball_inputs")}

    cfg.rewards = {name: deepcopy(walking[name]) for name in WALKING_REWARDS}
    for name, std in STEERING_STD.items():
        cfg.rewards[name].weight = STEERING_WEIGHT
        cfg.rewards[name].params["std"] = std
    for name, weight in POSTURE_WEIGHTS.items():
        cfg.rewards[name].weight = weight
    cfg.rewards["action_rate_l2"].weight = ACTION_RATE_WEIGHT
    cfg.rewards["ball_progress"] = RewardTermCfg(func=BallProgress, weight=PROGRESS_WEIGHT)
    cfg.rewards["goal"] = RewardTermCfg(func=goal_event, weight=GOAL_BONUS)
    cfg.rewards["shot_wide"] = RewardTermCfg(func=wide_event, weight=-WIDE_PENALTY)

    cfg.metrics = {}  # The walker's metrics read its own command generator.

    # The ball crossing the line ends the episode as a time-out: the learner then
    # values it as if play went on. As a plain ending it would cost the walking
    # rewards still to come, and never touching the ball would pay better.
    cfg.terminations["goal"] = TerminationTermCfg(func=scored, time_out=True)
    cfg.terminations["shot_wide"] = TerminationTermCfg(func=shot_wide, time_out=True)

    from mjlab.envs.mdp import dr
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    cfg.events["reset_pitch"] = EventTermCfg(func=reset_pitch, mode="reset", params=dict(
        robot_distance=(.35, .9), near_probability=0. if play else .4, near_distance=(.16, .3)))
    low, high = ArenaCfg.rolling_resistance
    cfg.events["ball_rolling"] = EventTermCfg(func=dr.geom_friction, mode="reset", params=dict(
        asset_cfg=SceneEntityCfg("ball", geom_names=("ball_geom",)), operation="abs", axes=[2],
        ranges=(low * BALL_RADIUS, high * BALL_RADIUS)))

    cfg.observations["critic"].terms["ball_position"] = ObservationTermCfg(
        func=ball_pos_in_base, params={"asset_name": "ball"})
    cfg.observations["critic"].terms["ball_velocity"] = ObservationTermCfg(
        func=ball_vel_in_base, params={"asset_name": "ball"})

    # These schedules drive walking commands and reward weights that are gone.
    cfg.curriculum = {name: term for name, term in cfg.curriculum.items()
                      if name in ("com_range", "head_com_range")}

    agent.algorithm = SoccerPpoCfg(**{field.name: getattr(agent.algorithm, field.name)
                                      for field in fields(agent.algorithm)})
    agent.algorithm.class_name = "mjlab_microduck.wonderduck.tasks.soccer_learning:SoccerPpo"
    agent.algorithm.learning_rate = 1.e-4
    agent.algorithm.desired_kl = .005
    agent.algorithm.entropy_coef = .002
    agent.algorithm.gamma = .997  # Looks about 7 seconds ahead, against 2 in walking.
    # The joint targets stop at the joint limits, so the body never feels an output
    # beyond them. But the network sees its own last output, and without a limit
    # that loop grew until the first training run crashed.
    agent.clip_actions = ACTION_LIMIT
    agent.actor.distribution_cfg = dict(agent.actor.distribution_cfg, init_std=.15)
    agent.max_iterations = 3000
    agent.experiment_name = "wonderduck_soccer"
    agent.run_name = "soccer"
    return cfg, agent
