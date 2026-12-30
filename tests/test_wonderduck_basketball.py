"""WonderDuck basketball task: configuration, ball model and MDP terms (CPU only)."""

from types import SimpleNamespace

import mujoco
import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab_microduck.wonderduck.robot.contact_profiles import training_contact_profile
from mjlab_microduck.wonderduck.tasks import basketball_terms as terms
from mjlab_microduck.wonderduck.tasks import wonderduck_basketball_env_cfg as basketball

TASK = "Mjlab-Basketball-Flat-Wonderduck"
REFERENCE = "Mjlab-Basketball-BallState-Flat-Wonderduck"
STEER = "Mjlab-Basketball-Steer-Flat-Wonderduck"


def fake_env(root, ball, *, gravity=(0.0, 0.0, -1.0), quat=(1.0, 0.0, 0.0, 0.0), episode_steps=None):
    root, ball = torch.tensor(root, dtype=torch.float32), torch.tensor(ball, dtype=torch.float32)
    count = len(root)
    zeros = torch.zeros(count, 3)

    def entity(position):
        return SimpleNamespace(data=SimpleNamespace(
            root_link_pos_w=position, root_link_quat_w=torch.tensor([quat] * count),
            root_link_lin_vel_w=zeros.clone(), root_link_ang_vel_w=zeros.clone(),
            projected_gravity_b=torch.tensor([gravity] * count)))

    return SimpleNamespace(
        num_envs=count, device="cpu", step_dt=0.02, scene={"robot": entity(root), "ball": entity(ball)},
        episode_length_buf=torch.tensor(episode_steps or [0] * count))


def test_ball_is_a_hollow_size_7_basketball():
    model = terms.basketball_spec().compile()
    assert (model.nq, model.nv) == (7, 6)
    assert model.geom_size[0, 0] == pytest.approx(0.12)
    assert model.body_mass[1] == pytest.approx(0.62)
    assert model.body_inertia[1] == pytest.approx([2 / 3 * 0.62 * 0.12**2] * 3)


def test_ball_friction_wins_over_feet_and_floor():
    cfg = load_env_cfg(TASK)
    robot = cfg.scene.entities["robot"].spec_fn().compile()
    ball = terms.basketball_spec().compile()
    assert ball.geom_priority[0] > robot.geom_priority.max()
    for name in ("left_foot_collision", "right_foot_collision"):
        assert robot.geom(name).contype[0] & ball.geom_conaffinity[0]
    assert cfg.events["ball_friction"].params["asset_cfg"].name == "ball"


@pytest.mark.parametrize("task,actor_term", [(TASK, terms.zero_pad), (REFERENCE, terms.ball_state)])
def test_only_the_reference_actor_sees_the_ball(task, actor_term):
    cfg, agent = load_env_cfg(task), load_rl_cfg(task)
    assert cfg.observations["actor"].terms["body_command"].func is actor_term
    assert cfg.observations["critic"].terms["body_command"].func is terms.ball_state
    assert agent.actor.class_name == ("RNNModel" if task == TASK else "MLPModel")


def test_policy_is_evaluated_without_assist():
    assert load_env_cfg(TASK).actions["ball_assist"].levels == basketball.ASSIST_LEVELS
    assert basketball.ASSIST_LEVELS[-1] == 0.0
    play = load_env_cfg(TASK, play=True)
    assert play.actions["ball_assist"].levels == (0.0,)
    assert "ball_assist" not in play.curriculum


def test_references_resolve_and_robot_is_the_wonderduck():
    cfg = load_env_cfg(TASK)
    assert training_contact_profile(cfg.scene.entities["robot"].spec_fn) == "ground"
    assert next(iter(cfg.events)) == "reset_on_ball"
    for term in cfg.curriculum.values():
        assert term.params.get("command_name", "twist") in cfg.commands
        assert term.params.get("reward_name", "upright") in cfg.rewards
    sensor, = (s for s in cfg.scene.sensors if s.name == "feet_ground_contact")
    assert sensor.secondary.entity == "ball"


def test_building_the_task_leaves_walking_unchanged():
    before = load_env_cfg("Mjlab-Velocity-Flat-Wonderduck")
    basketball.make_basketball_config()
    after = load_env_cfg("Mjlab-Velocity-Flat-Wonderduck")
    assert after.commands["twist"].ranges == before.commands["twist"].ranges
    assert "foot_friction" in after.events and "ball" not in after.scene.entities


def test_fall_detection():
    up = terms.BALL_RADIUS + basketball.ROOT_HEIGHT
    params = load_env_cfg(TASK).terminations["fell"].params
    env = fake_env([[0, 0, .12 + up], [.17, 0, .12 + up], [0, 0, .27]], [[0, 0, .12]] * 3)
    assert terms.fell_off(env, **params).tolist() == [False, True, True]
    tilted = fake_env([[0, 0, .12 + up]], [[0, 0, .12]], gravity=(0.87, 0.0, -0.5))
    assert terms.fell_off(tilted, **params).tolist() == [True]


def test_rewards_peak_over_the_ball_and_stay_finite():
    height = 2 * terms.BALL_RADIUS + basketball.ROOT_HEIGHT
    env = fake_env([[0, 0, height], [.05, 0, height], [float("nan")] * 3], [[0, 0, .12]] * 3)
    centered = terms.centered(env, std=0.04)
    assert centered[0] == pytest.approx(1.0) and centered[1] < 0.3
    assert terms.standing_height(env, basketball.ROOT_HEIGHT, 0.03)[0] == pytest.approx(1.0)
    assert torch.isfinite(terms.ball_state(env)).all() and torch.isfinite(centered).all()


def test_ball_state_is_in_the_body_frame():
    half = 0.5**0.5  # Robot turned 90 degrees left, ball 0.1 m ahead in the world.
    env = fake_env([[0, 0, .3]], [[.1, 0, .3]], quat=(half, 0.0, 0.0, half))
    assert terms.ball_state(env)[0, :3].tolist() == pytest.approx([0.0, -0.3, 0.0], abs=1e-6)


def test_assist_fades_after_long_episodes_and_returns_after_falls():
    env = fake_env([[0, 0, .35]] * 3, [[0, 0, .12]] * 3, episode_steps=[400, 20, 0])
    terms._state(env).level[:] = 1
    levels = basketball.ASSIST_LEVELS
    terms.assist_curriculum(env, torch.arange(3), levels, promote_s=6.0, demote_s=1.5)
    state = terms._state(env)
    assert state.level.tolist() == [2, 0, 1]
    assert state.hold.tolist() == pytest.approx([levels[2], levels[0], levels[1]])


def test_steering_task_pays_more_for_following_commands():
    first, steer = load_env_cfg(TASK), load_env_cfg(STEER)
    for name in ("track_linear_velocity", "track_angular_velocity"):
        assert steer.rewards[name].weight > first.rewards[name].weight
        assert steer.rewards[name].params["std"] < first.rewards[name].params["std"]
    # Standing still must cost a clear part of the reward at the largest command.
    fastest = max(abs(bound) for bound in basketball.COMMAND_RANGES["lin_vel_x"])
    assert torch.exp(torch.tensor(-(fastest / basketball.STEER_LINEAR_STD) ** 2)) < 0.2
    assert "turn_error" in steer.rewards and "turn_error" not in first.rewards
    assert steer.episode_length_s > first.episode_length_s
    # Same robot, ball, sensors and commands, so the first policy can continue.
    assert steer.observations == first.observations
    assert steer.actions["joint_pos"] == first.actions["joint_pos"]
    assert steer.actions["ball_assist"].levels == basketball.STEER_ASSIST_LEVELS
    assert steer.commands == first.commands
    assert load_rl_cfg(STEER).actor == load_rl_cfg(TASK).actor
    assert load_env_cfg(STEER, play=True).actions["ball_assist"].levels == (0.0,)


def test_turn_error_grows_with_the_miss_and_is_capped():
    env = fake_env([[0, 0, .35]] * 4, [[0, 0, .12]] * 4)
    env.scene["robot"].data.root_link_ang_vel_b = torch.tensor(
        [[0, 0, .3], [0, 0, 1.3], [0, 0, 9.0], [0, 0, float("nan")]])
    env.command_manager = SimpleNamespace(get_command=lambda name: torch.tensor([[0.0, 0.0, 0.3]] * 4))
    cost = terms.turn_error_l2(env, "twist", limit=2.0)
    assert cost.tolist() == pytest.approx([0.0, 1.0, 4.0, 0.09])


def test_joint_targets_stop_at_the_joint_limits():
    cfg = load_env_cfg(TASK)
    robot = cfg.scene.entities["robot"]
    spec, clip = robot.spec_fn(), cfg.actions["joint_pos"].clip
    assert len(clip) == 14
    for name, home in robot.init_state.joint_pos.items():
        low, high = clip[f"^{name}$"]
        assert (low, high) == pytest.approx(tuple(spec.joint(name).range))
        assert low < home < high
