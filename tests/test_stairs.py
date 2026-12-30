"""Stair geometry, reward signs and policy interface of the stair task (CPU)."""

import mujoco
import numpy as np
import pytest
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
import mjlab.tasks  # noqa: F401  Discovers the task plugins.

from mjlab_microduck.wonderduck.tasks import stair_terms as terms
from mjlab_microduck.wonderduck.tasks.stair_terrain import (
    FIRST_RISER_X, NUM_LEVELS, NUM_STEPS, STEP_HEIGHTS, Staircase, StraightStairsCfg,
)

TASK = "Mjlab-Stairs-Wonderduck"


@pytest.fixture(scope="module")
def env():
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = 8
    value = ManagerBasedRlEnv(cfg, device="cpu")
    value.reset()
    yield value
    value.close()


def test_staircase_columns_are_contiguous_and_rise_evenly():
    stairs = Staircase(.02, .1, num_steps=5)
    columns = list(stairs.columns(-.6, 2.))
    assert len(columns) == 6
    assert all(a[1] == pytest.approx(b[0]) for a, b in zip(columns, columns[1:]))
    assert np.diff([column[2] for column in columns]) == pytest.approx([.02] * 5)
    assert columns[-1][0] == pytest.approx(stairs.top_x)
    assert columns[-1][2] == pytest.approx(stairs.top_z)


@pytest.mark.parametrize("noise", (0., .5, .999))
def test_each_row_has_exactly_its_listed_height(noise):
    # Rewards look heights up by row, so generator noise must not change them.
    for row in range(NUM_LEVELS):
        spec = mujoco.MjSpec()
        spec.worldbody.add_body(name="terrain")
        cfg = StraightStairsCfg(tread_depth=.12, size=(3.8, 2.))
        output = cfg.function((row + noise) / NUM_LEVELS, spec, np.random.default_rng(0))
        top = max(g.geom.pos[2] + g.geom.size[2] for g in output.geometries)
        assert top == pytest.approx(NUM_STEPS * STEP_HEIGHTS[row])


def test_policy_interface_matches_the_walking_policy(env):
    observations = env.observation_manager.compute()
    assert observations["actor"].shape == (8, 61)
    assert env.action_manager.total_action_dim == 14
    assert list(env.observation_manager.active_terms["actor"])[-3:] == ["command", "head_command", "body_command"]


def test_map_heights_match_the_compiled_terrain(env):
    stairs = terms.stair_map(env)
    model, data = env.sim.mj_model, mujoco.MjData(env.sim.mj_model)
    mujoco.mj_kinematics(model, data)
    terrain = model.body("terrain").id
    group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    for i in range(env.num_envs):
        origin = env.scene.env_origins[i].double().numpy()
        for tread in (0, 1, 6, NUM_STEPS):
            x = FIRST_RISER_X + (tread - .5) * float(stairs.tread_depth[i])
            geom = np.zeros(1, dtype=np.int32)
            distance = mujoco.mj_ray(model, data, origin + [x, .9, 1.], np.array([0., 0., -1.]), group, 1, -1, geom)
            assert model.geom_bodyid[geom[0]] == terrain
            assert 1. - distance == pytest.approx(tread * float(stairs.step_height[i]), abs=1e-5)


def test_spawns_start_on_a_tread_without_penetration(env):
    env.reset()
    feet, index, above = terms._feet(env, env.reward_manager.get_term_cfg("tread_gain").params["asset_cfg"])
    del feet, index
    assert (above > -.003).all() and (above < .02).all()


def test_tread_gain_pays_once_and_never_for_standing(env):
    env.reset()
    term = env.wonderduck_tread_gain
    params = env.reward_manager.get_term_cfg("tread_gain").params
    assert torch.all(term(env, **params) == 0.)  # First call only records the start.
    term._best -= 1.  # As if both feet had just climbed one tread.
    first = term(env, **params)
    assert (first * env.step_dt <= 1.).all()
    assert torch.all(term(env, **params) == 0.)


def test_penalties_are_never_positive(env):
    env.reset()
    for _ in range(25):
        env.step(torch.randn(8, 14) * .5)
    manager = env.reward_manager
    values = dict(zip(manager.active_terms, manager._step_reward.T))
    for name in ("swing_clearance", "riser_stumble", "body_contact", "action_rate_l2", "self_collisions"):
        assert (values[name] <= 0.).all(), name
    assert all(torch.isfinite(value).all() for value in values.values())


def test_walking_policy_initializes_the_actor_exactly(env):
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg
    from dataclasses import asdict
    from tensordict import TensorDict
    from mjlab_microduck.wonderduck.stair_runner import StairRunner, TEACHERS
    import onnxruntime

    runner = StairRunner(RslRlVecEnvWrapper(env), asdict(load_rl_cfg(TASK)), None, "cpu")
    actor = runner.alg.actor.eval()
    inputs = torch.randn(1, 61)
    expected = onnxruntime.InferenceSession(str(TEACHERS / "walking.onnx")).run(None, {"obs": inputs.numpy()})[0]
    with torch.no_grad():
        actual = actor(TensorDict({"actor": inputs}, batch_size=[1]))
    np.testing.assert_allclose(actual.numpy(), expected, atol=1e-4)


def test_evaluation_accepts_harder_steps_than_training():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("stairs_evaluate", root / "experiments/stairs/evaluate.py")
    evaluate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluate)
    policy = root / "src/mjlab_microduck/wonderduck/teachers/walking.onnx"
    hard_steps = []

    def record(sim, step):
        if not hard_steps:
            hard_steps.append(sim.model.geom("stair_1").solref[0])

    trial = evaluate.simulate(policy, Staircase(.02, .12, 3), 0, seconds=.2, contact_time=.01, on_step=record)
    assert trial["outcome"] == "timeout"
    assert hard_steps == [pytest.approx(.01)]
