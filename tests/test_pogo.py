"""Pogo stick: the stick itself, the task, and the released policy (CPU only)."""

from pathlib import Path
import shutil

import mujoco
import numpy as np
import pytest

from mjlab_microduck.wonderduck.pogo import evaluate
from mjlab_microduck.wonderduck.pogo.stick import FRAME, HEIGHT, JOINT, ROD, STRAPS, STROKE, TIP, Stick
from mjlab_microduck.wonderduck.pogo.still import HOLD, StillTask
from mjlab_microduck.wonderduck.pogo.task import IDLE, SPRING_Q, STICK_Q, PogoTask, rotation, tilted

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")
STILL = np.zeros((8, 14))


@pytest.fixture(scope="module")
def task():
    return PogoTask(8, seed=3)


def test_stick_weighs_what_the_design_does(task):
    model, stick = task.pool.model, Stick()
    assert model.body(FRAME).mass[0] == pytest.approx(stick.frame_mass)
    assert model.body(ROD).mass[0] == pytest.approx(stick.rod_mass)
    assert model.joint(JOINT).range[1] == STROKE
    assert all(model.equality(name).id >= 0 for name in STRAPS)


def test_tilting_turns_everything_about_the_tip(task):
    model, home = task.pool.model, task.pool.home_qpos
    data = mujoco.MjData(model)
    angles = np.radians([[4.], [-7.], [120.]])
    data.qpos[:] = tilted(home, *angles, np.array([.02]))[0]
    mujoco.mj_kinematics(model, data)
    assert np.allclose(data.site(TIP).xpos, [0, 0, .02], atol=1e-6)
    # Duck and stick stay in the same place as seen from each other.
    turn = rotation(data.qpos[None, 3:7])[0]
    apart = turn.T @ (data.qpos[STICK_Q:STICK_Q + 3] - data.qpos[:3])
    assert np.allclose(apart, home[STICK_Q:STICK_Q + 3] - home[:3], atol=1e-9)
    assert home[STICK_Q + 2] == pytest.approx(HEIGHT)


def test_spring_carries_the_duck(task):
    task.restart(np.arange(8))
    squeeze = []
    for _ in range(20):  # Some are let go 2 cm above the floor.
        task.observe()
        task.step(STILL)
        squeeze.append(task.pool.qpos[:, SPRING_Q].copy())
    deepest = np.max(squeeze, axis=0)
    assert (deepest > .007).all() and (deepest < STROKE).all()


def test_standing_still_ends_the_attempt():
    task = PogoTask(8, seed=3, tilt=0., help=1.)
    task.age[:] = 0
    failed, rewards = np.zeros(8, bool), []
    for _ in range(round(2 * IDLE / .02) + 40):
        task.observe()
        reward, fell, _, info = task.step(STILL)
        rewards.append(reward)
        failed |= fell
    assert failed.all() and np.isfinite(rewards).all()


def test_a_fallen_duck_does_not_count_as_bouncing():
    summary = evaluate.summarize([dict(evaluate_row, bounced=False, failure="fell"), evaluate_row])
    assert summary["bounced"] == 1 and summary["fell"] == 1 and summary["trials"] == 2


evaluate_row = dict(bounced=True, failure=None, hit_the_stop=False, seconds=20., hops=60, hop_mm=30.,
                    hops_per_second=3., in_the_air=.5, away_cm=10., largest_lean_deg=9., squeeze_mm=35.,
                    floor_force_n=40., one_foot_force_n=20., mean_watts=5., peak_watts=25.)


@pytest.mark.skipif(not Path(evaluate.POLICY).is_file(), reason="no trained policy yet")
def test_released_policy_keeps_bouncing():
    results = [evaluate.run(evaluate.POLICY, "bounce", seed, seconds=8.) for seed in range(4)]
    assert sum(result["bounced"] for result in results) >= 3
    assert np.median([result["hops"] for result in results]) > 16


def test_it_waits_for_an_upright_moment_to_stop():
    seen = np.zeros((1, 61), np.float32)
    lean = lambda degrees: [np.sin(np.radians(degrees)), 0., -np.cos(np.radians(degrees))]
    seen[0, 3:6] = lean(evaluate.UPRIGHT - 1)
    assert evaluate.upright(seen)
    seen[0, 3:6] = lean(evaluate.UPRIGHT + 1)
    assert not evaluate.upright(seen)
    assert evaluate.upright(seen, waited=1.)  # It gets less picky the longer it has waited.


@pytest.mark.skipif(not Path(evaluate.POLICY).is_file(), reason="no trained policy yet")
def test_stopping_is_practised_from_moments_of_the_bounce():
    task = StillTask(16, seed=3, bounce_seconds=4.)
    moments = task.moments
    assert len(moments["qpos"]) > 100 and len(task.good) and len(task.bad)
    # Moments in the air and on the ground, going up and coming down.
    assert (moments["air"] > 0).any() and (moments["air"] == 0).any()
    assert (moments["qvel"][:, 2] > .2).any() and (moments["qvel"][:, 2] < -.2).any()
    assert (task.age == 0).all()
    for _ in range(60):
        task.observe()
        reward, fell, done, _ = task.step(np.zeros((16, 14)))
        assert np.isfinite(reward).all()
        task.restart(np.flatnonzero(fell | done))
    assert (task.age <= HOLD).all()


@pytest.mark.skipif(not Path(evaluate.STILL).is_file(), reason="no trained policy yet")
def test_released_policies_stand_bounce_and_stop():
    rides = [evaluate.run(evaluate.POLICY, "bounce", seed, seconds=4., still=evaluate.STILL) for seed in range(4)]
    assert sum(ride["bounced"] for ride in rides) >= 3
    done = [ride for ride in rides if ride["bounced"]]
    assert all(ride["hops"] > 8 and ride["stop_seconds"] < 4 and ride["turning_deg_s"] < 30 for ride in done)
