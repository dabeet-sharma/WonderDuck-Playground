"""Moonwalk: the drawing of the feet, how the slide is measured, the task and the released policy (CPU only)."""

from pathlib import Path
import shutil

import mujoco
import numpy as np
import pytest

from mjlab_microduck.wonderduck.moonwalk import evaluate
from mjlab_microduck.wonderduck.moonwalk.motion import PERIOD, Legs, corrected, feet, poses, soles
from mjlab_microduck.wonderduck.moonwalk.task import MoonwalkTask
from mjlab_microduck.wonderduck.running.fastsim import light_model

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")


@pytest.fixture(scope="module")
def robot():
    model, _ = light_model()
    return model, Legs(model)


def test_legs_agree_with_the_simulator(robot):
    model, legs = robot
    data = mujoco.MjData(model)
    data.qpos[:] = model.key("home").qpos
    data.qpos[7:] += np.random.default_rng(0).uniform(-.3, .3, 14)
    data.qpos[3:7] = [.98, .1, .1, .1] / np.linalg.norm([.98, .1, .1, .1])
    mujoco.mj_forward(model, data)
    toes, heels = soles(legs, data.qpos[None])
    for foot, side in enumerate(("left", "right")):
        mark = data.site_xpos[model.site(f"{side}_foot").id]
        assert np.linalg.norm(toes[0, foot] - mark) == pytest.approx(.031, abs=1e-3)
        assert np.linalg.norm(heels[0, foot] - mark) == pytest.approx(.0165, abs=1e-3)


def test_pushing_toes_stand_still_while_the_other_foot_slides_back():
    speed, step = .1, .001
    for phase, pusher in ((.25, 0), (.75, 1)):
        (now, up), (then, _) = feet(np.array(phase), speed), feet(np.array(phase + step / PERIOD), speed)
        in_the_room = (then - now) / step - speed  # The duck itself goes back.
        assert in_the_room[pusher] == pytest.approx(0, abs=1e-6)
        assert in_the_room[1 - pusher] == pytest.approx(-2 * speed)
        assert up[pusher] > .3 and up[1 - pusher] == 0


def test_right_leg_repeats_the_left_half_a_cycle_later(robot):
    model, legs = robot
    home, limits = model.key("home").qpos[7:21], model.jnt_range[1:15]
    drawn = poses(legs, home, limits, .1)
    changed = corrected(drawn, np.random.default_rng(1).normal(size=(5, 5)) * .1) - drawn
    assert np.allclose(changed[:, 9:14], -np.roll(changed[:, :5], 30, 0))
    assert not changed[:, 5:9].any()


def test_stepping_back_is_not_sliding(robot):
    model, legs = robot
    motion = np.tile(model.key("home").qpos, (100, 1))
    motion[:, 0] -= np.linspace(0, .2, 100)
    assert evaluate.look(legs, motion)["slid_share"] == 1
    motion[:, 2] += .02
    assert evaluate.look(legs, motion)["slid_share"] == 0


def test_task_runs():
    task = MoonwalkTask(16, seed=2)
    for _ in range(30):
        observation, privileged = task.observe()
        assert observation.shape == (16, 61) and np.isfinite(privileged).all()
        assert not observation[:, 51:].any()  # Nothing tells the policy the beat.
        reward, fell, ended, _ = task.step(np.zeros((16, 14)))
        assert np.isfinite(reward).all()
        task.restart(np.flatnonzero(fell | ended))


@pytest.mark.skipif(not Path(evaluate.POLICY).is_file(), reason="no trained policy yet")
def test_released_policy_moonwalks():
    results = [evaluate.run(evaluate.POLICY, "straight", seed, seconds=5.) for seed in range(4)]
    assert sum(result["moonwalk"] for result in results) >= 3


@pytest.mark.skipif(not Path(evaluate.POLICY).is_file(), reason="no trained policy yet")
def test_released_policy_takes_over_from_standing_and_hands_back():
    results = [evaluate.run(evaluate.POLICY, "handover", seed) for seed in range(3)]
    assert all(result["ended_standing"] and result["limp_reflex_s"] is None for result in results)
    assert sum(result["backward_speed"] > .05 for result in results) >= 2
