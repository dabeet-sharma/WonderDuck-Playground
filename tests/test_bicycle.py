"""The bicycle: leg geometry, the exported skill, and short simulated rides."""

import math

import numpy as np
import onnxruntime as ort
import pytest

from mjlab_microduck.wonderduck.bicycle import skill
from mjlab_microduck.wonderduck.bicycle.model import CRANK, REAR_HUB, trail
from mjlab_microduck.wonderduck.bicycle.rider import LEFT, RIGHT, YAW, Rider, crank_phase, pedal_position, pose
from mjlab_microduck.wonderduck.bicycle.simulate import CONTROL_DT, BicycleSimulation, home_pose


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    path = tmp_path_factory.mktemp("skill") / "bicycle.onnx"
    skill.build(path)
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


@pytest.fixture(scope="module")
def simulation():
    return BicycleSimulation(side_wheel_gap=0.006)


@pytest.mark.parametrize("phase", np.linspace(-3.1, 3.1, 9))
def test_feet_follow_the_cranks(phase):
    joints = pose(phase)
    arm = CRANK * np.array([math.sin(phase), math.cos(phase)])
    np.testing.assert_allclose(pedal_position(joints[LEFT]), np.array(REAR_HUB) + arm, atol=1e-9)
    np.testing.assert_allclose(pedal_position(-joints[RIGHT]), np.array(REAR_HUB) - arm, atol=1e-9)
    assert crank_phase(joints) == pytest.approx(phase, abs=1e-9)


def test_front_wheel_trails_its_steering_axis():
    assert 0.005 < trail() < 0.015


def test_steers_toward_the_side_it_falls_to():
    rider, upright = Rider(home_pose()), np.zeros(61)
    upright[6:20], upright[48], upright[5] = pose(0.0) - home_pose(), 0.5, -1.0
    left, right = upright.copy(), upright.copy()
    left[3:6], right[3:6] = (0, -math.sin(-0.05), -math.cos(0.05)), (0, -math.sin(0.05), -math.cos(0.05))
    assert rider.act(left)[YAW] > 0.01 > -0.01 > rider.act(right)[YAW]


def test_exported_skill_matches_the_rider(session):
    rider, rng = Rider(home_pose()), np.random.default_rng(0)
    for _ in range(200):
        obs = np.zeros(61, np.float32)
        lean = rng.uniform(-0.3, 0.3)
        obs[:3], obs[3:6] = rng.normal(0, 0.5, 3), (0, -math.sin(lean), -math.cos(lean))
        obs[6:20] = pose(rng.uniform(-3, 3)) - home_pose() + rng.normal(0, 0.02, 14)
        obs[20:34], obs[34:48] = rng.normal(0, 1, 14), rng.normal(0, 1, 14)
        obs[48], obs[50] = rng.uniform(-0.2, 0.9), rng.uniform(-0.8, 0.8)
        actions = session.run(None, {"obs": obs[None]})[0][0]
        np.testing.assert_allclose(actions, rider.act(obs), atol=2e-3)


def test_rides_from_a_standstill_and_stops(simulation, session):
    """The exported skill, not the Python rider, does the riding."""
    class Skill:
        def act(self, obs):
            return session.run(None, {"obs": obs[None]})[0][0]

    rider, simulation.rider = simulation.rider, Skill()
    try:
        simulation.reset(seed=1, speed=0.0)
        simulation.command[0] = 0.5
        distance = 0.0
        for _ in range(250):
            simulation.step()
            distance += simulation.pace() * CONTROL_DT
            assert not simulation.fallen()
        assert distance > 1.8
        simulation.command[0] = 0.0
        for _ in range(150):
            simulation.step()
            assert not simulation.fallen()
        assert abs(simulation.pace()) < 0.05
    finally:
        simulation.rider = rider


def test_side_wheels_catch_a_shove(simulation):
    simulation.reset(seed=2, speed=0.5)
    for step in range(200):
        if step == 50:
            simulation.push(0.2)
        simulation.step()
        assert not simulation.fallen()
