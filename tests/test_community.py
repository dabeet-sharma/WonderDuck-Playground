"""The community tasks: carpet walking and the squat-kick dance (CPU)."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
import mjlab.tasks  # noqa: F401  Discovers the task plugins.

from mjlab_microduck.wonderduck.dance import choreography, rewards
from mjlab_microduck.wonderduck.infer_velocity import load_session
from mjlab_microduck.wonderduck.robot.wonderduck_constants import get_wonderduck_walk_spec

CARPET = "Mjlab-Velocity-Carpet-V6-Wonderduck"
DANCE = "Mjlab-Dance-SquatKick-Flat-Wonderduck"
POLICY = Path(__file__).parents[1] / "community/carpet-walking/policy/wonderduck_carpet_v6_2250.onnx"


def make_env(task, **kwargs):
    cfg = load_env_cfg(task, **kwargs)
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = 4
    env = ManagerBasedRlEnv(cfg, device="cpu")
    env.reset()
    return env


@pytest.fixture(scope="module")
def dance_env():
    env = make_env(DANCE)
    yield env
    env.close()


@pytest.fixture(scope="module")
def dance():
    return choreography.load_dance(choreography.list_dances()[0])


def test_carpet_softens_all_four_foot_parts_and_steps():
    env = make_env(CARPET, play=True)
    try:
        params = env.event_manager.get_term_cfg("carpet_contact_compliance").params
        params["hard_floor_prob"] = 0.
        env.reset()
        geoms = env.scene["robot"].indexing.geom_ids[params["asset_cfg"].geom_ids]
        assert len(geoms) == 4
        assert (env.sim.model.geom_solref[:, geoms, 0] > .03).all()
        assert (torch.as_tensor(env.sim.mj_model.geom_priority)[geoms.cpu()] == 1).all()
        for _ in range(5):
            observations, reward, *_ = env.step(torch.zeros(4, 14))
        assert observations["actor"].shape == (4, 61)
        assert torch.isfinite(reward).all()
    finally:
        env.close()


def test_carpet_policy_has_the_walking_interface():
    session = load_session(POLICY)
    metadata = session.get_modelmeta().custom_metadata_map
    assert metadata["collision_profile"] == "walk"
    assert metadata["joint_names"].split(",") == choreography.JOINTS


def test_dance_keyframes_pass_the_foot_checks(dance):
    assert choreography.foot_check(dance, get_wonderduck_walk_spec().compile()) == []


def test_reference_follows_the_keyframes(dance):
    table, support = choreography.reference(dance)
    assert table.shape == (100, 14) and set(support) == {"both", "left", "right"}
    assert np.abs(table[0] - choreography.HOME).max() < choreography.HOME_TOL
    for keyframe in dance["keyframes"]:
        for name, value in keyframe["pose"].items():
            assert choreography.interpolate(dance, keyframe["t"])[choreography.JOINTS.index(name)] == pytest.approx(value)


@pytest.mark.parametrize("change", (
    {"keyframes": [{"t": .1, "pose": {}}]},
    {"keyframes": [{"t": 0., "pose": {"nope": .1}}]},
    {"keyframes": [{"t": 0., "pose": {"left_knee": .2}}]},
    {"period_s": 1.},
))
def test_bad_dances_are_refused(dance, change):
    with pytest.raises(ValueError):
        choreography.validate(dance | change)


def test_dance_clock_fills_the_command_inputs(dance_env):
    names = dance_env.observation_manager.active_terms["actor"]
    assert names[-3:] == ["command", "head_command", "body_command"]
    slot = dance_env.observation_manager.compute()["actor"][:, -13:]
    phase = rewards.phase_of(dance_env.command_manager.get_command("twist"))
    torch.testing.assert_close(slot[:, 0], torch.cos(2 * math.pi * phase), atol=1e-5, rtol=0)
    torch.testing.assert_close(slot[:, 1], torch.sin(2 * math.pi * phase), atol=1e-5, rtol=0)
    assert (slot[:, 2:] == 0).all()


def test_dance_rewards_are_finite_and_penalties_negative(dance_env):
    for _ in range(10):
        dance_env.step(torch.randn(4, 14) * .3)
    manager = dance_env.reward_manager
    values = dict(zip(manager.active_terms, manager._step_reward.T))
    assert all(torch.isfinite(value).all() for value in values.values())
    assert (values["dance_pose"] >= 0).all() and (values["dance_pose_l1"] <= 0).all()
    assert (values["action_rate_l2"] <= 0).all()


def test_skipping_a_kick_costs_most_of_the_pose_reward(dance_env):
    robot = dance_env.scene["robot"]
    params = dance_env.reward_manager.get_term_cfg("dance_pose").params
    table = torch.tensor(params["table"])
    ids, _ = robot.find_joints(choreography.JOINTS, preserve_order=True)
    kick = .47
    dance_env.command_manager.get_command("twist")[:] = torch.tensor(
        [math.cos(2 * math.pi * kick), math.sin(2 * math.pi * kick), 0.])
    on_beat = rewards.table_at_torch(table, torch.full((4,), kick))
    skipped = on_beat.clone()
    hip = choreography.JOINTS.index("right_hip_pitch")
    skipped[:, hip] = choreography.HOME[hip]
    scores = []
    for pose in (on_beat, skipped):
        robot.write_joint_state_to_sim(pose, torch.zeros_like(pose), joint_ids=torch.as_tensor(ids))
        scores.append(rewards.dance_pose(dance_env, table=params["table"], weights=params["weights"], std=params["std"]))
    assert (scores[0] > .99).all() and (scores[1] < .2).all()


def test_dance_task_leaves_the_walking_task_alone():
    assert load_rl_cfg(DANCE).algorithm.symmetry_cfg is None
    assert load_rl_cfg("Mjlab-Velocity-Flat-Wonderduck").algorithm.symmetry_cfg is not None
