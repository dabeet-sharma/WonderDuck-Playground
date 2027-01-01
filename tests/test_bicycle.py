"""The bicycle: leg geometry, the exported skill, and short simulated rides."""

import math

import mujoco
import numpy as np
import onnxruntime as ort
import pytest

from mjlab_microduck.wonderduck.bicycle import skill
from mjlab_microduck.wonderduck.bicycle.model import CRANK, JOINTS, REAR_HUB, trail
from mjlab_microduck.wonderduck.bicycle.rider import (CREEP, LEFT, RIGHT, YAW, Rider, crank_phase, on_pedals,
                                                      pedal_position, pose)
from mjlab_microduck.wonderduck.bicycle.simulate import CONTROL_DT, BicycleSimulation, home_pose
from mjlab_microduck.wonderduck.picked_up.simulate import PickUpSimulation


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    path = tmp_path_factory.mktemp("skill") / "bicycle.onnx"
    skill.build(path)
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


class Skill:
    """Runs the exported network and keeps its memory, as the robot does."""

    def __init__(self, session):
        self.session = session
        self.reset()

    def reset(self):
        self.memory = {name: np.zeros((1, 1, 2), np.float32) for name in ("h_in", "c_in")}

    def act(self, obs):
        actions, self.memory["h_in"], self.memory["c_in"] = self.session.run(None, {"obs": obs[None], **self.memory})
        return actions[0]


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
    rider, network, rng = Rider(home_pose()), Skill(session), np.random.default_rng(0)
    for step in range(600):
        obs = np.zeros(61, np.float32)
        lean = rng.uniform(-0.3, 0.3) if step % 5 else rng.uniform(-1.5, 1.5)
        obs[:3], obs[3:6] = rng.normal(0, 0.5, 3), (0, -math.sin(lean), -math.cos(lean))
        # Every third time the feet are off the pedals.
        obs[6:20] = pose(rng.uniform(-3, 3)) - home_pose() + rng.normal(0, 0.02 if step % 3 else 0.3, 14)
        obs[20:34] = rng.normal(0, 1 if step % 2 else 0.02, 14)
        obs[34:48] = obs[6:20] + rng.normal(0, 0.2, 14)
        obs[48], obs[50] = rng.choice((0.0, rng.uniform(-0.2, 0.9))), rng.uniform(-1, 1)
        np.testing.assert_allclose(network.act(obs), rider.act(obs), atol=2e-3)
    np.testing.assert_allclose(network.memory["h_in"][0, 0], (rider.heading, rider.trim), atol=1e-4)


def test_wheels_weigh_nothing_off_their_axles(simulation):
    model = simulation.model
    for name in ("bike_rear_wheel", "bike_front_wheel", "bike_left_side_wheel", "bike_right_side_wheel"):
        np.testing.assert_allclose(model.body_ipos[model.body(name).id], 0, atol=1e-9)


@pytest.mark.parametrize("speed", (0.0, 0.5))
def test_legs_only_creep_while_the_feet_are_off_the_pedals(speed):
    rider, obs = Rider(home_pose()), np.zeros(61)
    obs[5], obs[48] = -1.0, speed
    assert not on_pedals(home_pose())
    for _ in range(300):
        action = rider.act(obs)
        assert np.abs(action - obs[34:48]).max() <= CREEP + 1e-9
        obs[6:20] = obs[34:48] = action
        if on_pedals(action + home_pose()):
            return
    pytest.fail("the feet never reached the pedals")


def test_stops_pedalling_and_steering_when_it_lies_on_its_side():
    rider, obs = Rider(home_pose()), np.zeros(61)
    obs[6:20], obs[4], obs[48], obs[50] = pose(0.7) - home_pose(), -1.0, 0.5, 0.5
    np.testing.assert_allclose(rider.act(obs) + home_pose(), pose(0.7), atol=1e-9)


@pytest.mark.parametrize("phase", (0.0, 1.0, math.pi))
def test_waits_rides_and_stops_with_level_pedals(simulation, session, phase):
    """The exported skill, not the Python rider, does the riding."""
    rider, simulation.rider = simulation.rider, Skill(session)
    try:
        simulation.reset(seed=1, speed=0.0, phase=phase)
        for seconds, speed, low, high in ((2, 0.0, -0.1, 0.1), (5, 0.5, 1.8, 2.8), (2, 0.0, -0.1, 0.4),
                                          (2, 0.0, -0.02, 0.02)):
            simulation.command[0] = speed
            distance = 0.0
            for _ in range(round(seconds / CONTROL_DT)):
                simulation.step()
                distance += simulation.pace() * CONTROL_DT
                assert not simulation.fallen()
            assert low < distance < high
            if speed == 0.0:
                assert abs(math.cos(crank_phase(simulation.data.qpos[simulation.q]))) < 0.3
    finally:
        simulation.rider = rider


def test_turns_as_sharply_as_asked(simulation):
    simulation.reset(seed=3, speed=0.5)
    simulation.command[2] = 0.8
    turned = 0.0
    for step in range(500):
        simulation.step()
        assert not simulation.fallen()
        turned += float(simulation.data.qvel[5]) * CONTROL_DT
    assert turned == pytest.approx(8.0, abs=0.8)


def test_side_wheels_catch_a_shove(simulation):
    simulation.reset(seed=2, speed=0.5)
    for step in range(200):
        if step == 50:
            simulation.push(0.2)
        simulation.step()
        assert not simulation.fallen()


def test_stands_up_on_the_floor_after_being_lifted_off():
    """The robot's own standing policy takes over from the riding pose, in a hand and then on the floor."""
    duck = PickUpSimulation()
    joints = [duck.model.joint(name).qposadr[0] for name in JOINTS]
    for seed in range(4):
        duck.restart(seed=seed)
        duck.data.qpos[joints] = pose(math.pi / 2 if seed % 2 else -math.pi / 2)
        duck.data.qpos[2] += 0.05
        mujoco.mj_forward(duck.model, duck.data)
        duck.hand.grab()
        for step in range(400):
            duck.hand.offset[2] = -0.055 * min(max(step / 100 - 1, 0), 1)
            if step == 225:
                duck.hand.release()
            duck.step()
        assert duck.upright() > 0.9
