"""Running: the fast simulator, the task and the exported policy (CPU only)."""

from pathlib import Path
import shutil

import numpy as np
import onnxruntime
import pytest
import torch

from mjlab_microduck.wonderduck.running import policy as policies
from mjlab_microduck.wonderduck.running.evaluate import POLICY, LimpFall, load, run
from mjlab_microduck.wonderduck.running.fastsim import WALKING, RobotPool
from mjlab_microduck.wonderduck.running.task import NUM_OBSERVATIONS, RunningTask, world_down

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")


def test_fast_simulator_matches_the_replay_simulator():
    pool = RobotPool(3)
    parameters = np.tile([4., 7.7, 1., 1., 1.] + [0.] * 6, (3, 1))
    pool.reset(np.arange(3), pool.qpos.copy(), pool.qvel.copy(), parameters)
    slow = load(WALKING)
    slow.adapter.lag = 4
    slow.reset()
    slow.set_velocity((.4, 0., 0.))
    for _ in range(50):
        slow.control_step()
        pool.step(np.tile(slow.adapter._pending_targets[pool.to_policy], (3, 1)))
        for _ in range(4):
            slow.physics_step()
    np.testing.assert_allclose(pool.qpos[0, :3], slow.data.qpos[:3], atol=.02)
    np.testing.assert_allclose(pool.qpos[0, 7:], slow.data.qpos[7:], atol=.1)
    assert (pool.qpos == pool.qpos[0]).all()  # Same robot, same result, on every thread.


def test_robots_differ_and_restart_cleanly():
    task = RunningTask(16, seed=3)
    first, privileged = task.observe()
    assert first.shape == (16, NUM_OBSERVATIONS) and len(privileged) == 16
    assert len(np.unique(task.parameters[:, 1])) == 16
    for _ in range(30):
        reward, fell, _, info = task.step(np.random.default_rng(0).normal(0, .5, (16, 14)))
        assert np.isfinite(reward).all()
        task.restart(np.flatnonzero(fell))
    costs = ("smooth", "limits", "wobble", "head", "hips", "slip", "landing", "power", "touching", "still",
             "off_speed", "off_course")
    assert all((info["rewards"][name] <= 0).all() for name in costs)
    task.restart(np.arange(16))
    assert (task.action == 0).all() and (task.pool.qpos[:, 2] > .08).all()


def test_gravity_points_down_in_the_trunk_frame():
    level, on_its_nose = [1, 0, 0, 0], [np.sqrt(.5), 0, np.sqrt(.5), 0]
    np.testing.assert_allclose(world_down(np.array([level, on_its_nose])), [[0, 0, -1], [1, 0, 0]], atol=1e-9)


def test_limp_reflex_needs_a_fast_fall():
    reflex = LimpFall()
    assert not any(reflex.trips((0, 0, -1.), (0, 5, 0)) for _ in range(5))
    tipping = (.6, 0, -.8), (0, 4, 0)
    assert [reflex.trips(*tipping) for _ in range(3)] == [False, False, True]


def test_export_fits_the_walking_slot(tmp_path):
    actor = policies.Actor()
    policies.export(actor, tmp_path / "policy.onnx")
    session = onnxruntime.InferenceSession(str(tmp_path / "policy.onnx"))
    walking = onnxruntime.InferenceSession(str(WALKING)).get_modelmeta().custom_metadata_map
    metadata = session.get_modelmeta().custom_metadata_map
    assert metadata["joint_names"] == walking["joint_names"]
    obs = torch.randn(1, 61)
    with torch.no_grad():
        np.testing.assert_allclose(session.run(None, {"obs": obs.numpy()})[0], actor(obs).numpy(), atol=1e-5)


@pytest.mark.skipif(not Path(POLICY).is_file(), reason="no trained policy yet")
def test_released_policy_runs_without_falling():
    result = run(POLICY, "straight", 5, seconds=4.)
    assert not result["fell"]
    assert result["speed"] > .6 and result["airborne"] > .05


def test_whole_skill_starts_and_ends_standing_still():
    result = run(POLICY, "from standing", 5)
    assert not result["fell"] and result["limp_reflex_s"] is None
    assert result["distance"] > 3. and result["moved_before"] < .02
    assert result["drift_after_stop"] < .01 and result["tilt_at_end"] < 3. and result["joint_speed_at_end"] < .3
