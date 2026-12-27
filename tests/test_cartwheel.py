"""Cartwheel: how the turn is measured, the task, and the released policy (CPU only)."""

import math
from pathlib import Path
import shutil

import numpy as np
import pytest

from mjlab_microduck.wonderduck.cartwheel import evaluate, search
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


@pytest.mark.skipif(not Path(evaluate.POLICY).is_file(), reason="no trained policy yet")
def test_released_policy_cartwheels_and_lands():
    results = [evaluate.run(evaluate.POLICY, "cartwheel", seed) for seed in range(4)]
    assert sum(result["landed"] for result in results) >= 3
    assert math.isclose(np.median([result["turned_deg"] for result in results]), 360, abs_tol=12)
