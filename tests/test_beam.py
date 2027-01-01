"""Balance beam: steering, the start pose, beams of different widths, the task and the released policy (CPU only)."""

import shutil

import mujoco
import numpy as np
import pytest

from mjlab_microduck.wonderduck.beam import evaluate
from mjlab_microduck.wonderduck.beam.task import HEIGHT, BeamTask, add_beam, stance, steering
from mjlab_microduck.wonderduck.running.fastsim import light_model

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")


def test_steering_points_back_to_the_middle():
    side, turn = steering(np.array([.02, -.02, 1.]), np.array([.1, -.1, 3.]))
    assert side[0] < 0 < side[1] and turn[0] < 0 < turn[1]
    assert side[2] == pytest.approx(-.3) and turn[2] == pytest.approx(-1)


def test_start_pose_puts_the_feet_closer_together_and_keeps_them_level():
    model, _ = light_model(change=add_beam)
    data = mujoco.MjData(model)
    home = model.key("home").qpos
    marks = [model.site(f"{side}_foot").id for side in ("left", "right")]
    apart, heights = [], []
    for width in (.05, .06, .07, .16):
        data.qpos[:] = home
        data.qpos[7:] = stance(home[7:], width)[0]
        mujoco.mj_kinematics(model, data)
        left, right = data.site_xpos[marks]
        assert left[1] == pytest.approx(-right[1], abs=5e-4) and left[0] == pytest.approx(right[0], abs=5e-4)
        apart.append(left[1])
        heights.append(left[2])
    assert np.allclose(apart, [.025, .025, .03, .0425], atol=1e-3)
    assert np.ptp(heights) < 2e-3


@pytest.fixture(scope="module")
def task():
    return BeamTask(32, width=.16, narrowest=.1, spread=0., seed=3, push=0.)


def test_each_robot_gets_its_own_beam(task):
    """Ducks that stand 6 cm beside the middle are carried by a wide beam and fall beside a narrow one."""
    pool, ids = task.pool, np.arange(32)
    task.restart(ids)
    size = np.tile(pool.model.geom("beam").size, (32, 1))
    size[:, 1] = np.where(ids < 16, .2, .01)
    pool.set_box(ids, "beam", size)
    qpos = np.tile(pool.home_qpos, (32, 1))
    qpos[:, 1], qpos[:, 2] = .1, qpos[:, 2] + HEIGHT
    pool.reset(ids, qpos, np.zeros((32, 20)), task.parameters[ids])
    touched = np.zeros(32, bool)
    for _ in range(15):
        pool.step(qpos[:, 7:])
        touched |= pool.extra[:, 12] > .5
    assert not touched[:16].any() and touched[16:].all()


def test_stepping_off_ends_the_attempt(task):
    ids = np.arange(32)
    task.restart(ids)
    task.pool.qpos[:16, 1] += .3
    ended = np.zeros(32, bool)
    for _ in range(15):
        task.observe()
        ended |= task.step(np.zeros((32, 14)))[1]
    assert ended[:16].all() and not ended[16:].any()


def test_the_beam_narrows_only_while_attempts_succeed(task):
    everyone, nobody = np.ones(32, bool), np.zeros(32, bool)
    task.recent.update(stayed_on=.2)
    task._remember(everyone, nobody)
    assert task.width == .16
    task.recent.update(stayed_on=1.)
    task._remember(nobody, everyone)
    assert .1 <= task.width < .16


@pytest.mark.skipif(not evaluate.POLICY.exists(), reason="no released policy")
def test_released_policy_walks_the_beam_and_stops():
    for seed in (1, 2, 3):
        result = evaluate.run(evaluate.POLICY, "walk", .06, seed)
        assert result["done"], result
        assert result["distance"] < evaluate.LENGTH - evaluate.BEHIND


@pytest.mark.skipif(not evaluate.POLICY.exists(), reason="no released policy")
def test_released_policy_takes_over_from_a_hand_and_stands_for_long():
    placed = evaluate.run(evaluate.POLICY, "placed by hand", .06, 4)
    assert placed["done"] and placed["body_on_beam_n"] == 0, placed
    stood = evaluate.run(evaluate.POLICY, "long stand", .06, 5)
    assert stood["done"] and stood["moved_after_stop_mm"] < 10, stood


def test_walking_policy_falls_off_a_narrow_beam():
    result = evaluate.run(evaluate.WALKING, "walk", .08, 1)
    assert not result["stayed_on"] and not result["done"]
