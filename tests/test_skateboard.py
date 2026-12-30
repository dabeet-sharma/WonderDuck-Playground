"""WonderDuck skateboard: board model, CPU simulation and training task (CPU only)."""

import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab_microduck.wonderduck.skateboard import board
from mjlab_microduck.wonderduck.skateboard.simulate import SkateSimulation
from mjlab_microduck.wonderduck.tasks import skateboard_terms as terms

TASK = "Mjlab-Skateboard-Flat-Wonderduck"


@pytest.fixture(scope="module")
def simulation():
    return SkateSimulation()


def test_board_has_its_stated_mass_and_size():
    model = terms.skateboard_spec().compile()
    assert model.body_subtreemass[1] == pytest.approx(board.MASS)
    # Every part's mass sits in its middle, not somewhere beside it.
    assert np.abs(model.body_ipos).max() == 0.
    lowest = min(model.geom(f"{end}_{side}_wheel").size[0]
                 for end in ("front", "rear") for side in ("left", "right"))
    assert lowest == pytest.approx(board.WHEEL_RADIUS)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.geom("front_left_wheel").xpos[2] == pytest.approx(board.WHEEL_RADIUS)


@pytest.mark.parametrize("lean", (-.1, .1))
def test_leaning_steers_both_axles_into_the_turn(lean):
    model = terms.skateboard_spec().compile()
    data = mujoco.MjData(model)
    # Lean the deck about its long axis while the wheels stay flat on the floor.
    data.qpos[3:7] = math.cos(lean / 2), math.sin(lean / 2), 0., 0.
    for name in ("front_steer", "rear_steer"):
        data.joint(name).qpos[0] = -lean / math.cos(board.PIVOT_TILT)
    mujoco.mj_forward(model, data)
    front, rear = (data.body(f"{end}_truck").xmat.reshape(3, 3)[:, 1] for end in ("front", "rear"))
    assert abs(front[2]) < .01 and abs(rear[2]) < .01  # Both axles level.
    # Leaning right (positive roll) turns the board right, which swings the left end of the front axle forward.
    assert np.sign(front[0]) == np.sign(lean) and np.sign(rear[0]) == -np.sign(lean)


def test_board_coasts_straight_and_slows_down(simulation):
    simulation.reset(speed=.3)
    for _ in range(20):
        simulation.step(simulation.home)
        assert simulation.riding()
    x, y, yaw = simulation.board_pose()
    assert .08 < x < .12 and abs(y) < .03 and abs(yaw) < .15
    assert simulation.board_speed() < .3


def fake_env(robot, board_position, *, gravity=(0., 0., -1.), speed=0., command=0., board_yaw=0.):
    quat = torch.tensor([[math.cos(board_yaw / 2), 0., 0., math.sin(board_yaw / 2)]])
    velocity = speed * torch.tensor([[math.cos(board_yaw), math.sin(board_yaw), 0.]])
    entity = lambda position: SimpleNamespace(data=SimpleNamespace(
        root_link_pos_w=torch.tensor([position], dtype=torch.float32), root_link_quat_w=quat,
        root_link_lin_vel_w=velocity, root_link_ang_vel_w=torch.zeros(1, 3),
        projected_gravity_b=torch.tensor([gravity])))
    return SimpleNamespace(num_envs=1, device="cpu", scene={"robot": entity(robot), "board": entity(board_position)},
                           command_manager=SimpleNamespace(
                               get_command=lambda name: torch.tensor([[0., command, 0.]])))


@pytest.mark.parametrize("yaw", (0., 1., math.pi))
def test_speed_is_measured_along_the_board(yaw):
    env = fake_env((0., 0., .14), (0., 0., .028), speed=-.2, command=-.2, board_yaw=yaw)
    assert terms.ride_speed(env).item() == pytest.approx(-.2, abs=1e-6)
    assert terms.track_ride_speed(env, std=.15).item() == pytest.approx(1.)


def test_falling_is_detected():
    params = load_env_cfg(TASK).terminations["fell"].params
    fell = lambda *args, **kwargs: terms.fell_off(fake_env(*args, **kwargs), **params).item()
    assert not fell((0., 0., .14), (0., 0., .028))
    assert fell((.15, 0., .14), (0., 0., .028))
    assert fell((0., 0., .06), (0., 0., .028))
    assert fell((0., 0., .14), (0., 0., .028), gravity=(.9, 0., -.43))


def test_task_is_consistent():
    cfg = load_env_cfg(TASK)
    assert list(cfg.scene.entities) == ["robot", "board"]
    assert cfg.sim.mujoco.cone == "elliptic"
    # The mirror image of riding left is riding right, so the ranges must be symmetric.
    ranges = cfg.commands["twist"].ranges
    assert ranges.lin_vel_x == (0., 0.) and ranges.lin_vel_y == (-.5, .5)
    assert load_rl_cfg(TASK).algorithm.symmetry_cfg
    for term in cfg.curriculum.values():
        assert term.params.get("command_name", "twist") in cfg.commands
        assert term.params.get("reward_name", "upright") in cfg.rewards
    assert "board_state" not in cfg.observations["actor"].terms
    walking = load_env_cfg("Mjlab-Velocity-Flat-Wonderduck")
    assert "board" not in walking.scene.entities and "track_linear_velocity" in walking.rewards


def test_rider_steers_by_leaning_towards_the_turn(simulation):
    from mjlab_microduck.wonderduck.skateboard.rider import Rider

    level, still = np.array([0., 0., -1.]), np.zeros(3)
    ahead, left = Rider(simulation.home), Rider(simulation.home)
    for _ in range(50):
        straight, turning = ahead.act(level, still), left.act(level, still, heading=.5)
    ankle = 4
    # Riding left means leaning back, so the ankles tip the trunk the other way.
    assert turning[ankle] > straight[ankle]
    assert np.isfinite(turning).all()


@pytest.mark.parametrize("swing", (-.6, .6))
def test_carving_follows_the_requested_heading(simulation, swing):
    from mjlab_microduck.wonderduck.skateboard.evaluate import ride

    headings = []
    held, distance, _ = ride(simulation, None, .6, 1., swing, seconds=2.5,
                             on_step=lambda sim, step: headings.append(sim.board_pose()[2]))
    assert held == 2.5 and distance > 1.
    peak = max(headings, key=abs)
    assert np.sign(peak) == np.sign(swing) and abs(peak) > .15
