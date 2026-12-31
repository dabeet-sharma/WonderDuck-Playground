"""Long jump: how leaps are measured, the task, and the released policy (CPU only)."""

from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

from mjlab_microduck.wonderduck.longjump import evaluate
from mjlab_microduck.wonderduck.longjump.search import untouched
from mjlab_microduck.wonderduck.longjump.task import AHEAD, SKILL, LongJumpTask, gap_inputs, load_leap

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")


def test_a_trailing_foot_shortens_the_leap():
    # The first foot lands at 0.5 m, the other one comes down behind it at 0.3 m.
    first = np.array([[.0], [1e9], [.5], [.3]])
    furthest = np.array([[.1], [-1e9], [.6], [.6]])
    length, start = untouched(first, furthest)
    assert length[0] == pytest.approx(.2) and start[0] == pytest.approx(.1)


def touch(task, first, last):
    task.pool.extra[:, 10], task.pool.extra[:, 11] = first, last
    return [value[0] for value in task._measure()]


def test_the_task_measures_the_untouched_part_of_the_gap():
    task = LongJumpTask(2, seed=1)
    task._new_gap(np.arange(2))
    task.edge[:], task.width[:] = 1., .1
    touch(task, .8, .95)
    assert touch(task, 1e9, -1e9) == [0, 0]
    assert touch(task, 1.12, 1.15) == pytest.approx([.1, .17])
    assert touch(task, 1.04, 1.15) == pytest.approx([.04, .09])


def test_running_on_does_not_clear_the_gap():
    task = LongJumpTask(64, seed=2, widest=.14)
    task.age[:] = 0
    charged = np.zeros(64, int)
    for _ in range(200):
        seen, _ = task.observe()
        charged = np.maximum(charged, task.charge)
        reward, _, _, info = task.step(task.runner(torch.from_numpy(seen)).detach().numpy())
        assert np.isfinite(reward).all()
    assert charged.max() == SKILL
    assert info["tracked"]["cleared"] < .1


def test_no_gap_looks_the_same_as_a_far_one():
    assert gap_inputs(np.inf, 0.) == gap_inputs(AHEAD + 1, .1)


def test_the_example_leap_is_mirrored():
    left, right = load_leap()
    assert np.abs(left).max() > .3
    assert np.allclose(np.abs(left).sum(), np.abs(right).sum())


@pytest.mark.skipif(not Path(evaluate.POLICY).is_file(), reason="no trained policy yet")
def test_released_policy_clears_the_trench_and_the_running_policy_does_not():
    cleared = [evaluate.run(evaluate.POLICY, "normal", seed, .1)["cleared"] for seed in range(4)]
    assert sum(cleared) >= 3
    # The running policy gets over by luck now and then: 4 times in 100 at this width.
    assert sum(evaluate.run(evaluate.RUNNING, "normal", seed, .14)["cleared"] for seed in range(3)) <= 1
