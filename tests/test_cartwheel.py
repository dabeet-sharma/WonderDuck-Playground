"""Cartwheel: how the turn is measured, the task, and the released policy (CPU only)."""

import math
from pathlib import Path
import shutil

import numpy as np
import onnxruntime
import pytest

from mjlab_microduck.tasks.symmetry import _JOINT_PERM, _JOINT_SIGN, _OBS_PERM, _OBS_SIGN
from mjlab_microduck.wonderduck.cartwheel import evaluate, search
from mjlab_microduck.wonderduck.cartwheel.mirror import mirror
from mjlab_microduck.wonderduck.cartwheel.task import SKILL, CartwheelTask, lean_of, load_motion, sideways_turn
from mjlab_microduck.wonderduck.running.fastsim import RobotPool
from mjlab_microduck.wonderduck.running.task import world_down

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")


def total_turn(axis):
    """What one full turn about a body axis counts for."""
    total, before = 0., 0.
    for angle in np.linspace(0, 2 * math.pi, 101)[1:]:
        down = world_down(np.array([[math.cos(angle / 2), *(math.sin(angle / 2) * np.array(axis, float))]]))
        total, before = total + sideways_turn(down, before)[0], lean_of(down)[0]
    return total


def test_only_turning_sideways_counts():
    assert total_turn([1, 0, 0]) == pytest.approx(2 * math.pi)
    assert abs(total_turn([0, 1, 0])) < .1  # A forward roll.
    assert abs(total_turn([0, 0, 1])) < .1  # A spin on the spot.


def test_partway_starts_follow_the_found_motion():
    task = CartwheelTask(64, seed=4, midair=1.)
    task.restart(np.arange(64))
    lean = lean_of(world_down(task.pool.qpos[:, 3:7]))
    away = np.abs((task.turned - lean + math.pi) % (2 * math.pi) - math.pi)
    assert np.median(away) < .1 and task.turned.max() > 3
    assert (task.end - task.begin == SKILL).all() and task.in_charge().all()


def test_standing_still_is_not_a_cartwheel():
    task = CartwheelTask(8, seed=3, midair=0.)
    task.age[:], task.begin[:], task.end[:] = 0, 5, 5 + SKILL
    ended = np.zeros(8, bool)
    for _ in range(5 + SKILL + 1):
        task.observe()
        reward, failed, _, info = task.step(np.zeros((8, 14)))
        assert np.isfinite(reward).all()
        ended |= failed
    assert ended.all() and info["tracked"]["landed"] == 0


def test_search_tells_a_cartwheel_from_standing():
    pool = RobotPool(2, "ground")
    motions = np.tile(pool.home, (2, search.KNOTS, 1))
    motions[1] = load_motion(pool.limits)[::round(search.SPACING / .02)][[*range(12), 11]]
    points, turned, upright = search.score(pool, motions)
    assert turned[0] < .2 and turned[1] > 5 and points[1] > points[0]


def test_training_can_practise_on_other_floors(monkeypatch):
    monkeypatch.setattr(CartwheelTask, "floor_grip", (.3, .31))
    robots = CartwheelTask(8, seed=1).random_robots(50)
    assert ((robots[:, 3] >= .3) & (robots[:, 3] <= .31)).all()


def test_mirrored_policy_does_the_same_seen_in_a_mirror(tmp_path):
    mirror(evaluate.POLICY, tmp_path / "left.onnx")
    seen = np.random.default_rng(0).normal(size=(1, 61)).astype(np.float32)
    swapped = seen[:, _OBS_PERM] * np.array(_OBS_SIGN, np.float32)
    right = onnxruntime.InferenceSession(str(evaluate.POLICY)).run(None, {"obs": swapped})[0]
    left = onnxruntime.InferenceSession(str(tmp_path / "left.onnx")).run(None, {"obs": seen})[0]
    np.testing.assert_allclose(left, right[:, _JOINT_PERM] * np.array(_JOINT_SIGN), atol=1e-6)


def test_released_left_policy_is_the_mirrored_right_one(tmp_path):
    mirror(evaluate.POLICY, tmp_path / "left.onnx")
    seen = np.random.default_rng(1).normal(size=(1, 61)).astype(np.float32)
    answers = [onnxruntime.InferenceSession(str(path)).run(None, {"obs": seen})[0]
               for path in (evaluate.LEFT_POLICY, tmp_path / "left.onnx")]
    np.testing.assert_allclose(*answers, atol=1e-6)


def test_released_left_policy_cartwheels_to_the_left():
    results = [evaluate.run(evaluate.LEFT_POLICY, "cartwheel", seed, side="left") for seed in range(2)]
    assert all(result["landed"] for result in results)
    assert not evaluate.run(evaluate.LEFT_POLICY, "cartwheel", 0)["landed"]  # Measured as going right, it fails.


@pytest.mark.skipif(not Path(evaluate.POLICY).is_file(), reason="no trained policy yet")
def test_released_policy_cartwheels_and_lands():
    results = [evaluate.run(evaluate.POLICY, "cartwheel", seed) for seed in range(4)]
    assert sum(result["landed"] for result in results) >= 3
    assert math.isclose(np.median([result["turned_deg"] for result in results]), 360, abs_tol=12)


@pytest.mark.skipif(not Path(evaluate.POLICY).is_file(), reason="no trained policy yet")
def test_released_policy_ends_standing_when_the_timing_is_off():
    for test in ("cut short", "runs long"):
        result = evaluate.run(evaluate.POLICY, test, 2)
        assert result["standing"] and result["limp_reflex_s"] is None
