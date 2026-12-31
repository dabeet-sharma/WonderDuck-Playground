"""Jump rope: the rope's schedule, how near it comes, the task, and the released policy (CPU only)."""

from pathlib import Path
import shutil

import mujoco
import numpy as np
import pytest

from mjlab_microduck.wonderduck.jumprope import evaluate
from mjlab_microduck.wonderduck.jumprope.rope import AXIS_HEIGHT, JOINT, PARK, RADIUS, SHADOW, SPAN, Turner, add_rope, shape
from mjlab_microduck.wonderduck.jumprope.task import LOOK, JumpRopeTask, Lookout

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")


def test_the_rope_passes_as_often_as_asked_and_parks_behind_the_duck():
    turner = Turner(3)
    turner.start([0, 1], np.array([1.4, 1.6]), np.array([1, 5]))
    passes, expected = np.zeros(3, int), turner.before_bottom()[0]
    for step in range(400):
        _, passed = turner.step(.02)
        if passed[0] and not passes[0]:
            assert (step + 1) * .02 == pytest.approx(expected, abs=.03)
        passes += passed
    assert passes.tolist() == [1, 5, 0]
    assert not turner.turning().any()
    assert np.allclose(turner.angle, PARK, atol=.03)


def test_the_rope_is_flat_where_the_feet_are():
    assert shape(np.array([-.07, 0., .07])) == pytest.approx(shape(0.))
    assert shape(np.array([SPAN / 2]))[0] == pytest.approx(0.)


@pytest.mark.parametrize("angle", [.15, -.15])
def test_both_simulators_have_the_rope_in_the_same_place(angle):
    # The axis is 3 cm ahead of the duck, so that the wrong side would be far from the feet.
    feet = JumpRopeTask(1, seed=1).pool
    spec = mujoco.MjSpec()
    add_rope(spec, x=.03)
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[model.joint(JOINT).qposadr[0]] = angle
    mujoco.mj_forward(model, data)
    solid = min((data.geom_xpos[g] for g in range(model.ngeom) if model.geom_bodyid[g]), key=lambda p: abs(p[1]))
    feet.set_rope(np.arange(1), SHADOW, np.array([[1., .03, 0., AXIS_HEIGHT, RADIUS, angle, 0.]]), .3)
    feet.step(np.tile(feet.home, (1, 1)))
    measured, _ = feet.read_rope()
    # The same rope, put where the solid one is: a circle of no radius, with its axis there.
    feet.set_rope(np.arange(1), SHADOW, np.array([[1., solid[0], 0., solid[2], 0., 0., 0.]]), .3)
    feet.step(np.tile(feet.home, (1, 1)))
    assert feet.read_rope()[0] == pytest.approx(measured, abs=2e-3)
    assert np.sign(solid[0] - .03) == -np.sign(angle)  # After the bottom the rope is behind the duck, which faces +x.


def test_a_duck_that_stands_still_is_touched():
    task = JumpRopeTask(16, seed=1, passes=(1, 1))
    ended = np.zeros(16, bool)
    for _ in range(120):
        task.observe()
        reward, failed, _, _ = task.step(np.zeros((16, 14)))
        assert np.isfinite(reward).all()
        ended |= failed
        task.restart(np.flatnonzero(failed))
    assert ended.all()
    assert task.recent["share_cleared"] == 0


def test_the_place_is_told_late_but_nearly_right():
    lookout = Lookout(50, np.random.default_rng(0))
    lookout.restart(np.arange(50), np.zeros(50))
    for _ in range(LOOK + 4):
        seen = lookout.look(np.full(50, .05))
    assert np.abs(seen / 10 - .05).max() < .02


def test_the_helping_hand_and_the_low_rope_are_off_by_default():
    task = JumpRopeTask(2, seed=1)
    assert task.help == 0 and task.sink == 0


@pytest.mark.skipif(not Path(evaluate.POLICY).is_file(), reason="no trained policy yet")
def test_released_policy_skips_over_a_solid_rope():
    trials = [evaluate.run(evaluate.POLICY, "skip", seed, skips=5) for seed in range(4)]
    assert sum(trial["done"] for trial in trials) >= 3
    assert min(trial["airtime_s"] for trial in trials) > .02


@pytest.mark.skipif(not Path(evaluate.POLICY).is_file(), reason="no trained policy yet")
def test_a_badly_timed_hop_is_caught_by_the_rope():
    trial = evaluate.run(evaluate.POLICY, "skip", 0, skips=3, lead=.15)
    assert trial["touched"] and not trial["done"]
