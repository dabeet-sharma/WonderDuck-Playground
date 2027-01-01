"""Pirouette: how the turn is counted, the task, and the released policy (CPU only)."""

import math
from pathlib import Path
import shutil

import numpy as np
import pytest

from mjlab_microduck.wonderduck.flip.evaluate import load
from mjlab_microduck.wonderduck.pirouette import evaluate
from mjlab_microduck.wonderduck.pirouette.task import (
    CLOCK, SKILL, TO_GO, Compass, PirouetteTask, commands, gripping_feet, turn_since)
from mjlab_microduck.wonderduck.running.fastsim import CONTROL_DT, light_model
from mjlab_microduck.wonderduck.running.task import world_down

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")


def test_compass_counts_a_whole_turn_while_leaning():
    lean = np.array([math.cos(.1), math.sin(.1), 0., 0.])  # About 11 degrees to the side.
    down = world_down(lean[None])[0]
    compass, steps = Compass(down), 50
    for _ in range(steps):  # Turning about the vertical, as felt by the leaning trunk.
        turned = compass.update(-down * 2 * math.pi / (steps * CONTROL_DT))
    assert turned == pytest.approx(2 * math.pi, abs=.01)
    assert commands(SKILL, turned) == pytest.approx((1., 0.), abs=.01)


def test_turning_past_half_way_does_not_jump_back():
    before, turned = 0., 0.
    for angle in np.linspace(0, 2 * math.pi, 41)[1:]:
        turn, before = turn_since(np.array([[math.cos(angle / 2), 0., 0., math.sin(angle / 2)]]), before)
        turned += turn[0]
    assert turned == pytest.approx(2 * math.pi)


def test_floor_resists_a_twisting_foot():
    assert light_model("ground")[0].geom("left_foot_collision").condim == 3
    assert light_model("ground", gripping_feet)[0].geom("left_foot_collision").condim == 4


def test_only_the_pirouette_policy_sees_the_turn_that_is_left():
    task = PirouetteTask(64, seed=4)
    task.restart(np.arange(64))
    task.age[:] = 15
    seen, _ = task.observe()
    waiting = ~task.in_charge()
    assert waiting.any() and not waiting.all()
    assert not seen[waiting][:, [CLOCK, TO_GO]].any() and not task.seen[:, 48:].any()
    assert np.abs(seen[~waiting, TO_GO] - (task.goal - task.turned)[~waiting]).max() < .25


def test_standing_still_is_not_a_pirouette():
    task = PirouetteTask(8, seed=3)
    task.age[:], task.begin[:], task.end[:] = 0, 5, 5 + SKILL
    ended = np.zeros(8, bool)
    for _ in range(5 + SKILL + 1):
        task.observe()
        reward, failed, _, info = task.step(np.zeros((8, 14)))
        assert np.isfinite(reward).all()
        ended |= failed
    assert ended.all() and info["tracked"]["landed"] == 0


def test_asks_for_more_only_while_it_succeeds():
    task = PirouetteTask(4, seed=1, furthest_goal=1., variety=.2)
    assert task.goal.max() <= 1.
    everyone, upright = np.ones(4, bool), np.tile([0., 0., -1.], (4, 1))
    task.turned[:] = task.alone[:] = 0.
    task._remember(everyone, ~everyone, upright)
    assert task.furthest_goal == 1.
    task.turned[:] = task.alone[:] = task.goal
    for _ in range(400):
        task._remember(~everyone, everyone, upright)
    assert task.furthest_goal > 1. and task.variety == .2
    task.furthest_goal = 2 * math.pi
    task._remember(~everyone, everyone, upright)
    assert task.variety > .2


@pytest.mark.skipif(not Path(evaluate.POLICY).is_file(), reason="no trained policy yet")
def test_released_policy_turns_once_on_one_foot():
    results = [evaluate.run(evaluate.POLICY, "pirouette", seed) for seed in range(4)]
    assert sum(result["done"] for result in results) >= 3


@pytest.mark.skipif(not Path(evaluate.POLICY).is_file(), reason="no trained policy yet")
def test_released_policy_ends_standing_when_the_timing_is_off():
    for test in ("cut short", "runs long"):
        result = evaluate.run(evaluate.POLICY, test, 2)
        assert result["standing"] and result["limp_reflex_s"] is None
    load.cache_clear()
