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


def test_descending_robots_start_high_face_downhill_and_count_treads_downward():
    cfg = load_env_cfg("Mjlab-StairsUpDown-Wonderduck")
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = 16
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        stairs, robot = terms.stair_map(env), env.scene["robot"]
        down = stairs.descending
        assert down.any() and (~down).any()
        assert robot.data.heading_w[down].abs().min() > 2.5
        assert robot.data.heading_w[~down].abs().max() < .6
        # A climbing robot never starts past the top; a descending one never starts on the approach.
        local = stairs.local(robot.data.root_link_pos_w)
        assert local[down, 0].min() > FIRST_RISER_X
        index = torch.tensor([0., 3., NUM_STEPS]).repeat(env.num_envs, 1)
        progress = stairs.progress(index)
        assert progress[~down].tolist() == [[0., 3., NUM_STEPS]] * int((~down).sum())
        assert progress[down].tolist() == [[NUM_STEPS, NUM_STEPS - 3., 0.]] * int(down.sum())
        # Past the far end the command stops, whatever was sampled.
        top = FIRST_RISER_X + (NUM_STEPS - 1) * stairs.tread_depth
        x = torch.where(down, torch.full_like(top, .1), top + .4)
        assert stairs.finished(x).all()
        assert not stairs.finished(torch.where(down, top + .4, torch.full_like(top, .1))).any()
        critic = env.observation_manager.compute()["critic"]
        assert critic.shape[1] == 87
    finally:
        env.close()


def test_the_climbing_task_is_unchanged_by_the_descent_option(env):
    assert not terms.stair_map(env).descending.any()
    assert env.observation_manager.compute()["critic"].shape[1] == 85


def _run_health():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "experiments/stairs/run_health.py"
    spec = importlib.util.spec_from_file_location("stairs_run_health", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _training_log(iterations, *, up, down_mm, reward="12.5", nan="0.0000"):
    return "".join(
        f"\x1b[1m Learning iteration {i}/4000 \x1b[0m\n   Mean reward: {reward}\n"
        f"  Curriculum/stair_levels/up/success: {up}\n Curriculum/stair_levels/down/success: 0.5\n"
        f" Curriculum/stair_levels/down/mean_step_mm: {down_mm}\n Episode_Termination/nan_state: {nan}\n"
        for i in iterations)


@pytest.mark.parametrize("log, verdict", (
    (_training_log(range(1600), up=.9, down_mm=14.), "ok"),
    (_training_log(range(1600), up=.9, down_mm=6.), "bad"),         # never got past the lowest steps
    (_training_log(range(1300), up=.2, down_mm=20.), "bad"),        # forgot how to climb
    (_training_log(range(100), up=.1, down_mm=5.), "ok"),           # too early to judge
    (_training_log(range(2000, 2300), up=.2, down_mm=5.), "ok"),    # just resumed
    (_training_log(range(100), up=.9, down_mm=14., reward="nan"), "bad"),
    (_training_log(range(100), up=.9, down_mm=14., nan="0.0417"), "bad"),
))
def test_early_stop_only_condemns_runs_that_cannot_recover(tmp_path, log, verdict):
    file = tmp_path / "train.log"
    file.write_text(log)
    assert _run_health().health(file).startswith(verdict)


def test_checkpoint_pick_wants_descents_without_giving_up_the_climb(tmp_path):
    import json

    scores = {"run1_1500": (40, 15), "run1_2000": (38, 33), "run1_2500": (22, 40)}
    (tmp_path / "list.txt").write_text("\n".join(scores))
    for name, counts in scores.items():
        for direction, wins in zip(("up", "down"), counts):
            trials = [dict(outcome="success")] * wins + [dict(outcome="fell")] * (40 - wins)
            (tmp_path / f"pick_{name}_{direction}_120.json").write_text(json.dumps(
                dict(results=[dict(step_height_mm=30., trials=trials), dict(step_height_mm=10., trials=trials)])))
    assert _run_health().pick(tmp_path) == "run1_2000"


def test_evaluation_can_walk_down_and_asks_for_a_stand():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("stairs_evaluate_down", root / "experiments/stairs/evaluate.py")
    evaluate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluate)
    stairs = Staircase(.01, .12, 2)
    first = []

    def record(sim, step):
        if not first:
            position = sim.data.qpos[sim.root_qpos:sim.root_qpos + 3].copy()
            rotation = sim.data.xmat[sim.trunk].reshape(3, 3)
            first.append((position, rotation[0, 0]))

    trial = evaluate.simulate(root / "policies/stairs/policy.onnx", stairs, 0, down=True, stand=1., on_step=record)
    position, facing = first[0]
    assert position[0] > stairs.top_x and position[2] > stairs.top_z
    assert facing < -.9  # Facing down the flight.
    assert trial["outcome"] in ("success", "fell", "kept_moving")
    assert trial["treads"] <= 2
