"""Front flip: the task, the hand-over between policies and the released policy (CPU only)."""

import math
from pathlib import Path
import shutil

import numpy as np
import onnxruntime
import pytest
import torch

from mjlab_microduck.wonderduck.flip import evaluate, search
from mjlab_microduck.wonderduck.flip.task import SKILL, STANDING, TURN, FlipTask, pitch_of, standing_policy
from mjlab_microduck.wonderduck.running.fastsim import RobotPool
from mjlab_microduck.wonderduck.running.task import NUM_OBSERVATIONS, world_down

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")


def test_pitch_grows_forwards():
    angles = np.radians([0, 45, 90, 135, -90])
    turned = np.stack([np.cos(angles / 2), 0 * angles, np.sin(angles / 2), 0 * angles], 1)
    np.testing.assert_allclose(pitch_of(world_down(turned)), angles, atol=1e-9)


def test_standing_network_matches_its_file():
    seen = np.random.default_rng(0).normal(size=(1, NUM_OBSERVATIONS)).astype(np.float32)
    wanted = onnxruntime.InferenceSession(str(STANDING)).run(None, {"obs": seen})[0]
    with torch.no_grad():
        np.testing.assert_allclose(standing_policy()(torch.from_numpy(seen)).numpy(), wanted, atol=1e-4)


def test_the_duck_just_stands_before_and_after_the_flip():
    task = FlipTask(16, seed=2, midair=0.)
    task.age[:], task.begin[:], task.end[:] = 0, 10, 10 + SKILL
    reckless = np.full((16, 14), 3.)
    for _ in range(10):
        task.observe()
        assert not task.in_charge().any()
        reward, failed, _, _ = task.step(reckless)  # Must be ignored: the standing policy is in charge.
        assert not failed.any() and np.isfinite(reward).all()
    task.observe()
    assert task.in_charge().all() and (np.abs(task.turned) < .2).all()
    task.age[:] = 10 + SKILL
    assert not task.in_charge().any()


def test_failing_to_flip_ends_the_attempt():
    task = FlipTask(8, seed=3, midair=0.)
    task.age[:], task.begin[:], task.end[:] = 0, 5, 5 + SKILL
    ended = np.zeros(8, bool)
    for _ in range(5 + SKILL + 1):
        task.observe()
        _, failed, _, info = task.step(np.zeros((8, 14)))
        ended |= failed
    assert ended.all() and info["tracked"]["landed"] == 0


def test_attempts_that_start_in_the_air_are_part_way_round():
    task = FlipTask(64, seed=4, midair=1.)
    tilt = pitch_of(world_down(task.pool.qpos[:, 3:7]))
    np.testing.assert_allclose(np.cos(task.turned - tilt), 1, atol=1e-5)
    assert (task.turned >= 2).all() and (task.pool.qpos[:, 2] > .1).all()


def test_body_contact_with_the_floor_is_measured():
    pool = RobotPool(2, "ground")
    qpos = pool.qpos.copy()
    qpos[1, 2:7] = [.2, 0, 1, 0, 0]  # Dropped on its head, upside down.
    pool.reset(np.arange(2), qpos, pool.qvel.copy(), np.tile([4., 7.7, 1., 1., 1.] + [0.] * 6, (2, 1)))
    peak = np.zeros(2)
    for _ in range(25):
        pool.step(np.tile(pool.home, (2, 1)))
        peak = np.maximum(peak, pool.extra[:, 8])
    assert peak[0] == 0 and peak[1] > 5


def test_search_scores_a_jump():
    pool = RobotPool(2, "ground")
    still = np.tile(pool.home[search.JOINTS], (2, search.KNOTS, 1))
    points, turned, airtime = search.score(pool, still)
    assert (turned < .1).all() and (airtime < .05).all() and np.isfinite(points).all()


@pytest.mark.skipif(not Path(evaluate.POLICY).is_file(), reason="no trained policy yet")
def test_released_policy_flips_and_lands():
    results = [evaluate.run(evaluate.POLICY, "flip", seed) for seed in range(4)]
    assert sum(result["landed"] for result in results) >= 3
    assert all(result["longest_airtime_s"] > .1 for result in results if result["landed"])
    assert math.isclose(np.median([result["turned_deg"] for result in results]), 360, abs_tol=12)


@pytest.mark.skipif(not Path(evaluate.POLICY).is_file(), reason="no trained policy yet")
def test_released_policy_ends_standing_when_the_timing_is_off():
    for test in ("cut short", "runs long"):
        result = evaluate.run(evaluate.POLICY, test, 2)
        assert result["standing"] and result["limp_reflex_s"] is None
