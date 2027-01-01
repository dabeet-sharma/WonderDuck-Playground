"""WonderDuck skateboard: board model, CPU simulation and training task (CPU only)."""

import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab_microduck.wonderduck.skateboard import board, session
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


class SceneStandIn(dict):
    pass


ON = ((.0425, 0., .033), (-.0425, 0., .033))


def fake_env(robot, board_position, *, gravity=(0., 0., -1.), speed=0., command=0., board_yaw=0.,
             soles=ON, board_tilt=0., beat=(1., 0.), head=.264, since=1.):
    quat = torch.tensor([[math.cos(board_yaw / 2), 0., 0., math.sin(board_yaw / 2)]])
    velocity = speed * torch.tensor([[math.cos(board_yaw), math.sin(board_yaw), 0.]])
    if board_tilt:
        quat = torch.tensor([[math.cos(board_tilt / 2), math.sin(board_tilt / 2), 0., 0.]])
    entity = lambda position: SimpleNamespace(data=SimpleNamespace(
        root_link_pos_w=torch.tensor([position], dtype=torch.float32), root_link_quat_w=quat,
        root_link_lin_vel_w=velocity, root_link_ang_vel_w=torch.zeros(1, 3),
        body_link_pos_w=torch.tensor([[[0., 0., head]]]), projected_gravity_b=torch.tensor([gravity]), site_pos_w=torch.tensor([soles], dtype=torch.float32)))
    scene = SceneStandIn(robot=entity(robot), board=entity(board_position))
    scene.env_origins = torch.zeros(1, 3)
    twist = torch.tensor([[0., command, 0.]])
    plan = SimpleNamespace(command=twist, extra=torch.tensor([beat]), wanted=twist[:, 1:], since_change=torch.tensor([since]))
    return SimpleNamespace(num_envs=1, device="cpu", scene=scene, command_manager=SimpleNamespace(
        get_command=lambda name: twist, get_term=lambda name: plan))


FEET, HEAD = SimpleNamespace(site_ids=[0, 1]), SimpleNamespace(body_ids=[0])


@pytest.mark.parametrize("yaw", (0., 1., math.pi))
def test_speed_is_measured_along_the_board(yaw):
    env = fake_env((0., 0., .14), (0., 0., .03), speed=-.2, command=-.2, board_yaw=yaw)
    assert terms.ride_speed(env).item() == pytest.approx(-.2, abs=1e-6)
    right = terms.track_ride_speed(env, std=.12).item()
    standing = terms.track_ride_speed(fake_env((0., 0., .14), (0., 0., .03), command=-.2), std=.12).item()
    assert right == pytest.approx(2.) and standing < .1


def test_falling_is_detected():
    params = dict(load_env_cfg(TASK).terminations["fell"].params, asset_cfg=FEET, head_cfg=HEAD)
    fell = lambda robot, **kwargs: terms.fell(fake_env(robot, (0., 0., .03), **kwargs), **params).item()
    assert not fell((0., 0., .14))
    assert not fell((0., .02, .12), soles=(ON[0], (-.0425, .06, 0.)))          # Pushing with one foot.
    assert fell((0., .085, .14))
    assert fell((0., .02, .092), soles=(ON[0], (-.12, .02, 0.)), head=.085)     # Propped up by its head.
    assert fell((0., .045, .105), soles=((.0425, .083, 0.), (-.0425, .083, 0.)))  # Only leaning over the board.
    assert fell((0., 0., .05))
    assert fell((0., 0., .14), gravity=(.9, 0., -.43))
    assert not fell((0., 0., .14), board_tilt=.2) and fell((0., 0., .14), board_tilt=.6)


def test_every_part_of_a_push_pays():
    def paid(y, z, backwards=0.):
        env = fake_env((0., 0., .14), (0., 0., .03), command=.3, soles=(ON[0], (-.0425, y, z)))
        env.scene["robot"].data.site_lin_vel_w = torch.tensor([[[0., 0., 0.], [-backwards, 0., 0.]]])
        return terms.push_with_rear_foot(env, FEET, speed=.3).item()

    assert paid(0., .033) < 1e-6
    assert 0. < paid(.03, .033) < paid(.06, .033) < paid(.06, .01) < paid(.06, 0.) < paid(.06, 0., .3) == pytest.approx(1., abs=.05)


def test_a_push_is_only_asked_for_in_its_part_of_the_beat_and_when_too_slow():
    asked = lambda **kwargs: terms.push_time(fake_env((0., 0., .14), (0., 0., .03), command=.3, **kwargs)).item()
    late = 2 * math.pi * .8
    assert asked() == 1. and asked(speed=.3) == 0. and asked(beat=(math.sin(late), math.cos(late))) == 0.
    assert terms._rear(fake_env((0., 0., .14), (0., 0., .03), command=.3)).tolist() == [[0., 1.]]  # The right foot pushes to the left.


def test_crouching_costs():
    costs = lambda trunk, head: terms.crouching(fake_env((0., 0., trunk), (0., 0., .03), head=head), HEAD,
                                                trunk_height=.12, head_height=.19).item()
    assert costs(.145, .264) == 0. and 1. < costs(.088, .1) < 2.


def test_a_foot_on_the_floor_costs_unless_it_pushes_or_brakes():
    costs = lambda foot, **kwargs: terms.resting_foot(
        fake_env((0., 0., .14), (0., 0., .03), soles=tuple((x, .06, 0.) if i == foot else ON[i] for i, (x, _, _) in enumerate(ON)),
                 **kwargs), FEET, height=.012).item()
    assert costs(None) == 0. and costs(1) == 1. and costs(0, command=.3) == 1.
    assert costs(1, command=.3) == 0. and costs(1, command=.3, speed=.3) == 1.  # The right foot pushes to the left.
    assert costs(1, speed=.3) == 0. and costs(1, speed=.3, since=3.) == 1.  # Braking, but not forever.


def test_the_head_is_found_where_the_simulator_has_it(practice):
    import mujoco
    model, data = practice.pool.model, mujoco.MjData(practice.pool.model)
    data.qpos[:] = practice.pool.qpos[5]
    mujoco.mj_kinematics(model, data)
    assert np.allclose(practice.robot.data.body_link_pos_w[5, 0].numpy(), data.xpos[model.body("head_roll").id], atol=1e-4)
    assert np.allclose(practice.robot.data.site_pos_w[5].numpy(), [data.site(f"{side}_foot").xpos for side in ("left", "right")], atol=1e-4)


def test_task_is_consistent():
    cfg = load_env_cfg(TASK)
    assert list(cfg.scene.entities) == ["robot", "board"]
    assert cfg.sim.mujoco.cone == "elliptic"
    assert cfg.sim.nconmax <= 48  # More does not fit in 12 GB with 4096 robots.
    assert load_rl_cfg(TASK).algorithm.symmetry_cfg
    for term in cfg.curriculum.values():
        assert term.params.get("command_name", "twist") in cfg.commands
        assert term.params.get("reward_name", "upright") in cfg.rewards
    assert "board_state" not in cfg.observations["actor"].terms
    limits = cfg.actions["joint_pos"].clip
    assert len(limits) == 14 and all(low < high for low, high in limits.values())
    assert load_env_cfg(TASK, play=True).events["reset_on_board"].params["pushing"] == 0.
    walking = load_env_cfg("Mjlab-Velocity-Flat-Wonderduck")
    assert "board" not in walking.scene.entities and "track_linear_velocity" in walking.rewards


@pytest.fixture(scope="module")
def practice():
    from mjlab_microduck.wonderduck.skateboard.train import SkateboardTask
    return SkateboardTask(64, seed=3)


def test_training_and_robot_get_the_same_commands(practice):
    plan = practice.plan
    for wait in (0., .5, 1.7):
        plan.since_go[:] = wait
        plan._refresh()
        for robot in range(0, 64, 7):
            speed, turn = plan.wanted[robot].tolist()
            assert plan.inputs[robot].tolist() == pytest.approx(session.command(speed, turn, wait), abs=1e-4)


def test_every_start_is_on_the_board_and_some_are_in_a_push(practice):
    practice.restart(np.arange(64))
    params = dict(load_env_cfg(TASK).terminations["fell"].params, asset_cfg=practice.feet, head_cfg=HEAD)
    assert not terms.fell(practice, **params).any()
    pushing = practice.plan.since_go > 0.
    assert 8 < pushing.sum() < 40 and (practice.plan.wanted[pushing, 0] > 0.).all()
    # The duck stands sideways: its left is where the board rolls to.
    ahead = terms._forward(practice.board.data.root_link_quat_w)
    facing = terms._forward(practice.robot.data.root_link_quat_w)
    left = torch.stack((-facing[:, 1], facing[:, 0]), -1)
    assert ((left * ahead[:, :2]).sum(-1) > .6).all()


def test_it_brakes_before_it_goes_the_other_way(practice):
    plan, ids = practice.plan, torch.arange(64)
    for _ in range(30):
        before = plan.wanted[:, 0].clone()
        plan._draw(ids)
        assert (before * plan.wanted[:, 0] >= 0.).all()


def test_standing_on_the_board_is_safe_but_not_good():
    from mjlab_microduck.wonderduck.skateboard import sessions
    row = dict(test="ordinary", safe=True, rode=False, stopped=True, stood=True, good=False, speed=0., asked=.3, turn=0.,
               asked_turn=0., fell_during=None, why=None)
    lazy, good = sessions.summary([row]), sessions.summary([dict(row, rode=True, good=True, speed=.3)])
    assert sessions.score(lazy) == pytest.approx(1 / 3) and sessions.score(good) == 1.
    fallen = sessions.summary([dict(row, safe=False, fell_during="brake", why="part on the floor")])
    assert fallen["ordinary"]["why"] == {"brake: part on the floor": 1}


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
