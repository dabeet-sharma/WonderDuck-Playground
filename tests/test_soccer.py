"""CPU checks for the soccer planner, its batched twin and the training task."""

import math

import numpy as np
import pytest
import torch

from mjlab_microduck.tasks.symmetry import microduck_vel_symmetry
from mjlab_microduck.wonderduck.robot.resources import home_joint_positions
from mjlab_microduck.wonderduck.soccer.arena import WALKING_POLICY
from mjlab_microduck.wonderduck.soccer.planner import (
    BallTracker, PlannerCfg, SoccerPlanner, to_robot,
)
from mjlab_microduck.wonderduck.tasks.soccer_commands import BatchedPlanner, ball_slots


def test_planner_lines_up_and_scores_with_an_ideal_walker():
    """Kinematic robot, ball carried along on contact: every start must score."""
    rng = np.random.default_rng(0)
    goal = np.array([1.5, 0.])
    for _ in range(50):
        planner = SoccerPlanner()
        ball = rng.uniform((0., -.5), (.6, .5))
        angle, distance = rng.uniform(-math.pi, math.pi), rng.uniform(.35, .9)
        pose = np.array([*(ball + distance * np.array([math.cos(angle), math.sin(angle)])),
                         rng.uniform(-math.pi, math.pi)])
        for _ in range(3000):
            vx, vy, wz = planner.command(to_robot(ball, pose), to_robot(goal, pose))
            c, s = math.cos(pose[2]), math.sin(pose[2])
            pose += np.array([c * vx - s * vy, s * vx + c * vy, wz]) * .02
            offset = ball - pose[:2]
            if np.linalg.norm(offset) < .08:
                ball = pose[:2] + offset / np.linalg.norm(offset) * .08
            if ball[0] > goal[0]:
                break
        assert ball[0] > goal[0] and abs(ball[1]) < .25


def test_batched_planner_matches_the_deployed_one():
    generator = np.random.default_rng(1)
    count = 64
    batched = BatchedPlanner(count, "cpu")
    singles = [SoccerPlanner() for _ in range(count)]
    ball = generator.uniform(-.6, .6, (count, 2))
    goal = generator.uniform((.3, -.8), (1.5, .8), (count, 2))
    visited = set()
    for step in range(400):
        ball += generator.normal(0, .02, ball.shape)
        if step % 40 == 0:  # Put some robots exactly where dribbling begins.
            ball[::3], goal[::3] = (.18, 0.), (1.2, 0.)
        seen = generator.random(count) > (.5 if step % 50 > 40 else 0.)
        actual = batched.command(torch.tensor(ball), torch.tensor(goal), torch.tensor(seen))
        expected = np.stack([planner.command(ball[i] if seen[i] else None, goal[i])
                             for i, planner in enumerate(singles)])
        np.testing.assert_allclose(actual.numpy(), expected, atol=1e-5)
        slots = ball_slots(torch.tensor(ball), torch.tensor(seen), batched.heading, batched.lateral)
        np.testing.assert_allclose(slots.numpy(), np.stack([
            planner.ball_inputs(ball[i] if seen[i] else None) for i, planner in enumerate(singles)
        ]), atol=1e-5)
        visited |= {planner.mode for planner in singles}
    assert visited == {"search", "align", "dribble"}


def test_commands_stay_in_the_walkers_trained_range():
    limits = np.array(PlannerCfg().limits)
    rng = np.random.default_rng(2)
    planner = SoccerPlanner()
    for _ in range(2000):
        command = planner.command(rng.uniform(-3, 3, 2), rng.uniform(-3, 3, 2))
        assert np.all(np.abs(command) <= limits + 1e-9)


def test_tracker_places_a_late_sighting_with_the_pose_of_its_image():
    tracker = BallTracker()
    ball = np.array([1., .5])
    for tick in range(50):
        pose = np.array([.01 * tick, 0., .02 * tick])  # Walking and turning.
        tracker.add_pose(tick * .02, pose)
    image_pose = np.array([.4, 0., .8])  # Tick 40.
    tracker.add_sighting(.8, to_robot(ball, image_pose))
    np.testing.assert_allclose(tracker.estimate(.98), ball, atol=1e-9)
    assert tracker.estimate(.8 + tracker.timeout + .1) is None


def test_ball_inputs_mirror_with_the_walking_symmetry_table():
    ball, seen = torch.tensor([[.2, .05]]), torch.tensor([True])
    slots = ball_slots(ball, seen, torch.tensor([.3]), torch.tensor([.04]))
    mirrored = ball_slots(ball * torch.tensor([1., -1.]), seen, torch.tensor([-.3]), torch.tensor([-.04]))
    observation = torch.zeros(1, 61)
    observation[:, 55:] = slots
    from tensordict import TensorDict
    result, _ = microduck_vel_symmetry(None, TensorDict({
        "actor": observation, "critic": torch.zeros(1, 82)}, batch_size=[1]), None)
    torch.testing.assert_close(result["actor"][-1, 55:], mirrored[0])


def make_actor():
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    return MLPModel(TensorDict({"actor": torch.zeros(1, 61)}, batch_size=[1]), {"actor": ["actor"]},
                    "actor", 14, hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True,
                    distribution_cfg=dict(class_name="GaussianDistribution", init_std=.15))


def test_soccer_starts_as_the_walker_whatever_the_ball_inputs_say():
    onnxruntime = pytest.importorskip("onnxruntime")
    from tensordict import TensorDict

    from mjlab_microduck.wonderduck.tasks.onnx_teacher import OnnxTeacher
    from mjlab_microduck.wonderduck.tasks.soccer_learning import load_walker

    home = home_joint_positions()
    session = onnxruntime.InferenceSession(str(WALKING_POLICY), providers=["CPUExecutionProvider"])
    names = session.get_modelmeta().custom_metadata_map["joint_names"].split(",")
    walker = OnnxTeacher(WALKING_POLICY, ("actor",),
                         {"joint_names": names, "home": [home[name] for name in names]})
    actor = make_actor()
    load_walker(actor, walker)
    observation = torch.randn(8, 61) * .3
    walking = observation.clone()
    walking[:, 55:] = 0.
    expected = np.concatenate([session.run(None, {session.get_inputs()[0].name: row[None]})[0]
                               for row in walking.numpy()])
    actual = actor(TensorDict({"actor": observation}, batch_size=[8]))
    np.testing.assert_allclose(actual.detach().numpy(), expected, atol=2e-3)


def test_task_config_keeps_the_shared_contract():
    from mjlab_microduck.wonderduck.tasks.wonderduck_soccer_env_cfg import make_soccer_config

    cfg, agent = make_soccer_config()
    assert next(iter(cfg.scene.entities)) == "robot"
    assert list(cfg.observations["actor"].terms)[-3:] == ["command", "head_command", "body_command"]
    assert cfg.terminations["goal"].time_out and not cfg.terminations["shot_wide"].time_out
    # The ball's true position is for the critic only.
    assert not any("ball" in name for name in cfg.observations["actor"].terms)
    assert cfg.rewards["ball_progress"].weight > 0 > cfg.rewards["shot_wide"].weight
    assert agent.experiment_name == "wonderduck_soccer"


def test_joint_targets_stop_at_the_joint_limits():
    from mjlab_microduck.wonderduck.tasks.wonderduck_soccer_env_cfg import make_soccer_config

    cfg, _ = make_soccer_config()
    robot = cfg.scene.entities["robot"]
    spec, clip = robot.spec_fn(), cfg.actions["joint_pos"].clip
    assert len(clip) == 14
    for name in robot.init_state.joint_pos:
        assert clip[f"^{name}$"] == pytest.approx(tuple(spec.joint(name).range))
