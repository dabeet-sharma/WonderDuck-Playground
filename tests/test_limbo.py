"""Limbo: the fold, the height that is asked for, the task, the bar and the released policy (CPU only)."""

from pathlib import Path
import shutil

import mujoco
import numpy as np
import pytest
import torch

from mjlab_microduck.wonderduck.limbo import evaluate
from mjlab_microduck.wonderduck.limbo.crouch import Poses
from mjlab_microduck.wonderduck.limbo.task import CROUCHES, LOW, TALL, LimboTask, folded, low_input
from mjlab_microduck.wonderduck.limbo.train import walking_start
from mjlab_microduck.wonderduck.moonwalk.train import from_walking
from mjlab_microduck.wonderduck.running.fastsim import CONTROL_DT

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")


def test_crouches_are_as_high_as_they_say_and_balanced():
    poses = Poses()
    for top, joints in list(zip(CROUCHES["top"], CROUCHES["joints"]))[::4]:
        found, height, weight = poses.look(joints[2], joints[3], joints[5], joints[6])
        assert np.allclose(found, joints, atol=2e-3)
        assert height == pytest.approx(top, abs=5e-4)
        assert -.010 < weight < .008


def test_network_folds_like_the_table():
    actor = walking_start()
    for height in (TALL, .27, .2, .15, .128, .11):
        crouch = actor.crouch(torch.tensor([[low_input(height)]], dtype=torch.float32)).detach().numpy()[0]
        assert np.allclose(crouch, folded(height) - folded(TALL), atol=1e-5)
    # Standing tall, it is the walking policy.
    seen = torch.randn(4, 61)
    seen[:, 51:] = 0
    assert torch.allclose(actor(seen), from_walking()(seen), atol=.05)


def test_height_goes_down_before_the_bar_and_up_after():
    allowed, heights, distances = TALL, [], np.arange(.7, -.5, -.25 * CONTROL_DT)
    for distance in distances:
        allowed = evaluate.allowed_height(allowed, distance, .15)
        heights.append(allowed)
    heights = np.array(heights)
    assert heights[0] == TALL and heights[-1] == pytest.approx(TALL)
    assert np.allclose(heights[(distances < evaluate.AHEAD - .01) & (distances > -evaluate.PAST)], .15)


def test_simulator_knows_how_high_the_duck_is():
    task = LimboTask(8, seed=1)
    for _ in range(15):  # It looks one physics step back, so let the ducks settle.
        task.pool.step(np.tile(task.pool.home, (8, 1)))
    data = mujoco.MjData(task.pool.model)
    for robot, top in enumerate(task.pool.tops()):
        data.qpos[:] = task.pool.qpos[robot]
        mujoco.mj_forward(task.pool.model, data)
        assert evaluate.highest(task.pool.model, data, -1)[0] == pytest.approx(top, abs=5e-4)


def test_task_runs():
    task = LimboTask(16, seed=2)
    for _ in range(30):
        observation, privileged = task.observe()
        assert observation.shape == (16, 61) and np.isfinite(privileged).all()
        assert not np.delete(observation[:, 51:], LOW - 51, 1).any()
        reward, fell, ended, _ = task.step(np.zeros((16, 14)))
        assert np.isfinite(reward).all()
        task.restart(np.flatnonzero(fell | ended))


@pytest.mark.skipif(not Path(evaluate.POLICY).is_file(), reason="no trained policy yet")
def test_released_policy_goes_under_and_stands():
    results = [evaluate.run(evaluate.POLICY, "normal", seed, .16) for seed in range(4)]
    assert sum(result["passed"] for result in results) >= 3


@pytest.mark.skipif(not Path(evaluate.POLICY).is_file(), reason="no trained policy yet")
def test_a_duck_that_stays_tall_hits_the_bar():
    result = evaluate.run(evaluate.POLICY, "normal", 0, .20, margin=-.095)
    assert result["touched_s"] is not None and not result["passed"]
