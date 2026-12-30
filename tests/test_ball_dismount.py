"""Getting off the basketball: the ball in the fast simulator, the task and the released policy."""

import json
from pathlib import Path

import numpy as np
import pytest

from mjlab_microduck.wonderduck.ball_dismount import task as down
from mjlab_microduck.wonderduck.ball_dismount.scene import BALL, ball_pool


def test_ball_weight_is_at_its_centre():
    model = ball_pool(1).model
    ball = model.body(BALL).id
    assert np.allclose(model.body_ipos[ball], 0)
    assert model.body_mass[ball] == pytest.approx(0.62)


def test_starting_states_are_on_the_ball():
    states = np.array(json.loads(down.STATES.read_text())["states"])
    assert states.shape == (600, 68)
    assert (states[:, 2] > 0.3).all()  # The body is above the ball's top.


def test_step_down_then_standing_policy():
    pytest.importorskip("onnx")
    task = down.DismountTask(8, seed=0)
    actor, critic = task.observe()
    assert actor.shape == (8, 61) and np.isfinite(critic).all() and task.in_charge().all()
    reward, failed, ended, _ = task.step(np.zeros((8, 14)))
    assert np.isfinite(reward).all() and not failed.any() and not ended.any()
    assert (task.observe()[0][:, 48] == pytest.approx(0.02))  # Time in charge.
    task.age[:] = down.SKILL
    assert not task.in_charge().any()


def test_released_step_down_policy_loads_as_a_skill():
    import onnx

    path = Path(__file__).resolve().parents[1] / "policies/basketball/down.onnx"
    metadata = {item.key: item.value for item in onnx.load(str(path)).metadata_props}
    assert metadata["task"] == "ball_dismount"
    assert metadata["absolute_position_target_bounds"] == "public_hard_limits"
