"""Windmill: how it is measured, the task, and the released policy (CPU only)."""

import math
from pathlib import Path
import shutil

import numpy as np
import pytest

from mjlab_microduck.wonderduck.breakdance import evaluate, search
from mjlab_microduck.wonderduck.breakdance.measure import TURN, turns_since
from mjlab_microduck.wonderduck.running.evaluate import LimpFall
from mjlab_microduck.wonderduck.breakdance.task import SKILL, BreakdanceTask, load_motion
from mjlab_microduck.wonderduck.running.fastsim import RobotPool

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")


def times(a, b):
    """Product of two quaternions."""
    return np.array([a[0] * b[0] - a[1:] @ b[1:], *(a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:]))])


def about(axis, angle):
    return np.array([math.cos(angle / 2), *(math.sin(angle / 2) * np.array(axis, float))])


def total(spins, rolls):
    """Spin and roll measured while a duck on its back turns ``spins`` and ``rolls`` times."""
    poses = np.array([times(about([0, 0, 1], -part * spins * TURN),
                            times(about([0, 1, 0], -math.pi / 2), about([0, 0, 1], part * rolls * TURN)))
                      for part in np.linspace(0, 1, 201)])
    return [value.sum() for value in turns_since(poses[:-1], poses[1:])]


def test_spin_and_roll_are_told_apart():
    assert total(1, 0) == pytest.approx([TURN, 0], abs=.02)  # A spin on the back.
    assert total(0, 1) == pytest.approx([0, TURN], abs=.02)  # A log roll.
    assert total(1, 1) == pytest.approx([TURN, TURN], abs=.05)
    assert total(-1, -1) == pytest.approx([-TURN, -TURN], abs=.05)


def test_turning_while_upright_does_not_count():
    poses = np.array([about([0, 0, 1], -angle) for angle in np.linspace(0, TURN, 101)])
    assert np.abs(np.array(turns_since(poses[:-1], poses[1:]))).max() < 1e-9


def test_search_tells_a_windmill_from_standing():
    """The found motion is touchy, so play it with small variations and take the middle one."""
    pool = RobotPool(32, "ground")
    still = np.tile(pool.home, (32, 2, 1))
    points, spun, rolled = search.score(pool, still, np.tile(pool.home, (SKILL, 1)))
    assert max(spun.max(), rolled.max()) < .2
    varied = np.random.default_rng(0).normal(0, .005, (32, SKILL, 14)) + load_motion(pool.limits)
    better, spun, rolled = search.score(pool, still, varied.transpose(1, 0, 2))
    assert np.median(np.minimum(spun, rolled)) > TURN and np.median(better) > points.max() + 3


def test_standing_still_earns_no_turns():
    task = BreakdanceTask(8, seed=3, midair=0.)
    task.age[:], task.begin[:], task.end[:] = 0, 5, 5 + SKILL
    for _ in range(5 + SKILL):
        task.observe()
        reward, over, _, info = task.step(np.zeros((8, 14)))
        assert np.isfinite(reward).all()
    assert over.all() and info["tracked"]["turns"] < .05


def test_shell_grip_changes_the_shell_only():
    """A duck lying on its side slides further when only its shell is slippery."""
    moved = {}
    for grip in (.05, 1.):
        pool = RobotPool(1, "ground")
        pose = pool.home_qpos[None].copy()
        pose[0, 2], pose[0, 3:7] = .08, about([0, 1, 0], -math.pi / 2)
        speed = np.zeros((1, 20))
        speed[0, 0] = 1.
        pool.reset([0], pose, speed, np.array([[4., 7.7, 1., 1., 1.] + [0.] * 6]))
        pool.set_body_friction([0], [grip])
        for _ in range(40):
            pool.step(pool.home[None])
        moved[grip] = pool.qpos[0, 0]
    assert moved[.05] > 1.5 * moved[1.]


def tips(reflex, steps=5):
    """Whether the reflex trips on a duck that tips over forwards."""
    return any(reflex.trips(np.array([.6, 0., -.8]), np.array([0., 3., 0.])) for _ in range(steps))


def test_limp_reflex_waits_for_a_quiet_stand():
    upright, still = np.array([0., 0., -1.]), np.zeros(3)
    assert tips(LimpFall())  # Always ready: stricter than the robot.
    reflex = LimpFall(arming=True)
    assert not tips(reflex)  # Not armed yet.
    assert not any(reflex.trips(upright, still) for _ in range(50))
    assert tips(reflex)  # One second of quiet standing arms it.
    assert not tips(reflex)  # A trip has to be earned again.
    for _ in range(50):
        reflex.trips(upright, still)
    reflex.reset()  # As during a skill.
    assert not tips(reflex)


def test_limp_reflex_leaves_a_fallen_duck_alone():
    reflex = LimpFall(arming=True)
    for _ in range(50):
        reflex.trips(np.array([0., 0., -1.]), np.zeros(3))
    lying, rocking = np.array([.95, 0., -.3]), np.array([0., 1., 0.])
    assert not any(reflex.trips(lying, np.zeros(3)) for _ in range(10))  # Fallen for 0.2 s.
    assert not any(reflex.trips(lying, rocking) for _ in range(20))
    assert not tips(reflex)  # Still off while it gets up.


@pytest.mark.skipif(not Path(evaluate.POLICY).is_file(), reason="no trained policy yet")
def test_released_policy_goes_round_and_gets_up():
    results = [evaluate.run(evaluate.POLICY, "windmill", seed) for seed in range(4)]
    assert sum(result["done"] for result in results) >= 3
    assert sum(result["turns"] >= 2 for result in results) >= 3
    assert all(result["times_limp"] == 0 for result in results)


@pytest.mark.skipif(not Path(evaluate.POLICY).is_file(), reason="no trained policy yet")
def test_released_policy_copes_with_a_slippery_floor_and_bad_timing():
    """On the slippery floor some ducks take a few seconds longer to get up, so they get them."""
    for test, seconds in (("slippery floor", 12.), ("cut short", evaluate.SECONDS), ("runs long", evaluate.SECONDS)):
        results = [evaluate.run(evaluate.POLICY, test, seed, seconds=seconds) for seed in range(3)]
        assert sum(result["done"] and result["turns"] >= 1.5 for result in results) >= 2, test
