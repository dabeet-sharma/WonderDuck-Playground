"""Coming down from the headstand: the training task and its starting states."""

import json

import numpy as np
import pytest

from mjlab_microduck.wonderduck.headstand_down import task as down


def test_starting_states_are_headstands():
    saved = json.loads(down.STATES.read_text())
    states = np.array(saved["states"])
    assert states.shape == (600, 54)
    assert np.allclose(np.linalg.norm(states[:, 1:5], axis=1), 1, atol=1e-3)
    w, x, y, z = states[:, 1:5].T
    assert (-(1 - 2 * (x * x + y * y)) > 0.9).all()  # Upside down.
    assert ((states[:, 53] > 0.45) & (states[:, 53] < 0.55)).all()


def test_three_policies_take_turns():
    pytest.importorskip("onnx")
    task = down.DownTask(8, seed=0)
    actor, critic = task.observe()
    assert actor.shape == (8, 61) and np.isfinite(critic).all()
    assert (actor[:, 49] == 1).all() and not task.in_charge().any()  # The headstand policy holds first.
    task.age[:] = task.begin
    actor, _ = task.observe()
    assert (actor[:, 48:61] == 0).all() and task.in_charge().all()  # The come-down gets no command.
    reward, failed, ended, info = task.step(np.zeros((8, 14)))
    assert np.isfinite(reward).all() and not failed.any() and not ended.any()
    task.age[:] = task.begin + down.SKILL
    assert not task.in_charge().any()


def test_released_come_down_policy_loads_as_a_skill():
    import onnx
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "policies/headstand/down.onnx"
    metadata = {item.key: item.value for item in onnx.load(str(path)).metadata_props}
    assert metadata["task"] == "headstand_down"
    assert metadata["absolute_position_target_bounds"] == "public_hard_limits"


def test_going_on_over_onto_the_back_is_a_failure():
    pytest.importorskip("onnx")
    for same_way, expected in ((True, True), (False, False)):
        task = down.DownTask(4, seed=0, same_way=same_way)
        task.age[:] = task.begin
        task.observe()
        task.turned[:] = 3.9  # Past upside down, on the way onto the back.
        _, failed, _, _ = task.step(np.zeros((4, 14)))
        assert failed.all() == expected and failed.any() == expected
