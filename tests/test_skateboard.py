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


def fake_env(robot, board_position, *, gravity=(0., 0., -1.), speed=0., command=0., board_yaw=0.,
             stage=terms.RIDE, soles=None, clock=2., board_tilt=0.):
    quat = torch.tensor([[math.cos(board_yaw / 2), 0., 0., math.sin(board_yaw / 2)]])
    velocity = speed * torch.tensor([[math.cos(board_yaw), math.sin(board_yaw), 0.]])
    if board_tilt:
        quat = torch.tensor([[math.cos(board_tilt / 2), math.sin(board_tilt / 2), 0., 0.]])
    entity = lambda position: SimpleNamespace(data=SimpleNamespace(
        root_link_pos_w=torch.tensor([position], dtype=torch.float32), root_link_quat_w=quat,
        root_link_lin_vel_w=velocity, root_link_ang_vel_w=torch.zeros(1, 3),
        projected_gravity_b=torch.tensor([gravity])))
    scene = SceneStandIn(robot=entity(robot), board=entity(board_position))
    scene.env_origins = torch.zeros(1, 3)
    if soles is not None:
        scene["robot"].data.site_pos_w = torch.tensor([soles], dtype=torch.float32)
    twist = torch.tensor([[0., command, 0.]])
    plan = SimpleNamespace(stage=torch.tensor([stage]), command=twist, clock=torch.tensor([clock]))
    return SimpleNamespace(num_envs=1, device="cpu", scene=scene, command_manager=SimpleNamespace(
        get_command=lambda name: twist, get_term=lambda name: plan))


class SceneStandIn(dict):
    pass


@pytest.mark.parametrize("yaw", (0., 1., math.pi))
def test_speed_is_measured_along_the_board(yaw):
    env = fake_env((0., 0., .14), (0., 0., .03), speed=-.2, command=-.2, board_yaw=yaw)
    assert terms.ride_speed(env).item() == pytest.approx(-.2, abs=1e-6)
    right = terms.track_ride_speed(env, std=.12).item()
    standing = terms.track_ride_speed(fake_env((0., 0., .14), (0., 0., .03), command=-.2), std=.12).item()
    assert right == pytest.approx(2.) and standing < .1


def test_falling_is_detected():
    params = dict(load_env_cfg(TASK).terminations["fell"].params, asset_cfg=SimpleNamespace(site_ids=[0, 1]))
    on = ((.0425, 0., .033), (-.0425, 0., .033))
    fell = lambda robot, soles=on, **kwargs: terms.fell(
        fake_env(robot, (0., 0., .03), soles=soles, **kwargs), **params).item()
    assert not fell((0., 0., .14))
    assert not fell((0., .02, .12), soles=(on[0], (-.0425, .06, 0.)))           # Pushing with one foot.
    assert fell((0., .085, .14))                                                # Not on the board when it should be.
    assert fell((0., .045, .105), soles=((.0425, .083, 0.), (-.0425, .083, 0.)))  # Only leaning over it.
    assert not fell((0., .25, .11), stage=terms.STEP_OFF)
    assert fell((0., .25, .11), stage=terms.GET_ON)
    beside = ((.0425, .085, 0.), (-.0425, .085, 0.))
    assert not fell((0., .085, .11), soles=beside, stage=terms.GET_ON, clock=1.)
    assert fell((0., .085, .11), soles=beside, stage=terms.GET_ON, clock=session.WAIT + 2.3)  # Too late.
    assert not fell((0., 0., .14), board_tilt=.2) and fell((0., 0., .14), board_tilt=.6)
    assert fell((0., 0., .05))
    assert fell((0., 0., .14), gravity=(.9, 0., -.43))


def test_only_both_feet_clear_of_the_board_count_as_off():
    feet = SimpleNamespace(site_ids=[0, 1])
    off = lambda y, z=0., other=None: terms.off_the_board(fake_env(
        (0., y, .11), (0., 0., .03), soles=((.04, y, z), (-.04, y if other is None else other, z))), feet).item()
    assert off(.07) == off(-.07) == pytest.approx(1.)
    assert off(0., .033) < .05 and off(.07, other=0.) < .05 and off(.07, z=.03) < .1


def test_task_is_consistent():
    cfg = load_env_cfg(TASK)
    assert list(cfg.scene.entities) == ["robot", "board"]
    assert cfg.sim.mujoco.cone == "elliptic"
    assert cfg.sim.nconmax <= 48  # More does not fit in 12 GB with 4096 robots.
    assert cfg.episode_length_s > session.length(cfg.commands["twist"].ride_s[1])
    assert load_rl_cfg(TASK).algorithm.symmetry_cfg
    for term in cfg.curriculum.values():
        assert term.params.get("command_name", "twist") in cfg.commands
        assert term.params.get("reward_name", "upright") in cfg.rewards
        assert term.params.get("event_name", "reset_session") in cfg.events
    assert "board_state" not in cfg.observations["actor"].terms
    limits = cfg.actions["joint_pos"].clip
    assert len(limits) == 14 and all(low < high for low, high in limits.values())
    play = load_env_cfg(TASK, play=True).events["reset_session"].params
    assert play["getting_on"] == play["riding"] == play["leaving"] == 0.  # Shown from beginning to end.
    walking = load_env_cfg("Mjlab-Velocity-Flat-Wonderduck")
    assert "board" not in walking.scene.entities and "track_linear_velocity" in walking.rewards


@pytest.fixture(scope="module")
def practice():
    from mjlab_microduck.wonderduck.skateboard.train import SkateboardTask
    return SkateboardTask(48, seed=3)


def test_training_and_robot_use_the_same_clock(practice):
    plan = practice.plan
    plan.second[:] = plan.first
    for clock in (0., .7, 1.9, 4.2, 5.4, 8., 10., 12., 14., 17.):
        plan.clock[:] = clock
        plan._refresh()
        for robot in range(0, 48, 7):
            speed, turn = plan.first[robot].tolist()
            expected = session.command(clock, plan.ride_s[robot].item(), speed, turn)
            assert plan.inputs[robot].tolist() == pytest.approx(expected, abs=1e-4)
            assert plan.stage[robot].item() == session.stage(clock, plan.ride_s[robot].item())


def test_a_session_starts_beside_the_board_or_on_it(practice):
    practice.restart(np.arange(48))
    stage = practice.plan.stage
    assert set(stage.tolist()) == {terms.WAITING, terms.GET_ON, terms.RIDE, terms.STEP_OFF}
    away = terms.trunk_offset(practice)[:, :2].norm(dim=-1)
    beside = stage == terms.WAITING
    on = (stage == terms.RIDE) | (stage == terms.STEP_OFF)
    assert (away[beside] > .07).all() and (away[on] < .02).all() and (away < .15).all()
    assert (terms.off_the_board(practice, practice.feet)[beside] > .95).all()
    assert (terms.off_the_board(practice, practice.feet)[on] < .05).all()
    # The duck faces the board: walking forward leads onto it.
    facing = terms._forward(practice.robot.data.root_link_quat_w)
    to_board = practice.board.data.root_link_pos_w - practice.robot.data.root_link_pos_w
    assert ((facing * to_board).sum(-1)[beside] > .07).all()


def test_a_push_is_only_asked_for_when_the_board_is_too_slow(practice):
    plan = practice.plan
    plan.first[:] = plan.second[:] = torch.tensor([.3, 0.])
    plan.clock[:] = session.WAIT + session.GET_ON + .25 * session.BEAT
    plan._refresh()
    board = practice.board.data
    quat = board.root_link_quat_w
    ahead = terms._forward(quat)
    saved = board.root_link_lin_vel_w
    board.root_link_lin_vel_w = 0. * ahead
    assert (terms.push_time(practice) == 1.).all()
    board.root_link_lin_vel_w = .3 * ahead
    assert (terms.push_time(practice) == 0.).all()
    board.root_link_lin_vel_w = saved
    assert (terms._rear(practice) == torch.tensor([0., 1.])).all()  # Rolling left, the right foot pushes.


def test_every_part_of_a_push_pays():
    feet = SimpleNamespace(site_ids=[0, 1])

    def paid(y, z, backwards=0.):
        env = fake_env((0., 0., .14), (0., 0., .03), command=.3, soles=((.0425, 0., .033), (-.0425, y, z)))
        env.scene["robot"].data.site_lin_vel_w = torch.tensor([[[0., 0., 0.], [-backwards, 0., 0.]]])
        env.command_manager.get_term("twist").extra = torch.tensor([[1., 0.]])
        return terms.push_with_rear_foot(env, feet, speed=.3).item()

    assert paid(0., .033) < 1e-6
    assert 0. < paid(.03, .033) < paid(.06, .033) < paid(.06, .01) < paid(.06, 0.) < paid(.06, 0., .3) == pytest.approx(1., abs=.05)


def test_standing_beside_the_board_never_counts_as_getting_on():
    from mjlab_microduck.wonderduck.skateboard.train import SkateboardTask
    task = SkateboardTask(16, seed=5, push=0., getting_on=0., riding=0., leaving=0.)
    for _ in range(round((session.WAIT + session.ONE_FOOT_BY + .2) / .02)):
        _, fell, ended, _ = task.step(np.zeros((16, 14)))
        task.restart(np.flatnonzero(fell | ended))
    good, total = task.plan.record["got_on"]
    assert good == 0 and total >= 5 and task.plan.help == 1.


def test_the_helping_hand_rights_the_duck_and_stops_the_board(practice):
    practice.restart(np.arange(48))
    plan, robot = practice.plan, practice.robot
    plan.stage[:] = terms.GET_ON
    tilt = .2
    practice.pool.qpos[:, robot.q + 3:robot.q + 7] = math.cos(tilt / 2), math.sin(tilt / 2), 0., 0.  # Rolled to its right.
    practice.pool.qvel[:] = 0.
    practice.pool.qvel[:, practice.board.v] = .3
    practice._refresh(False)
    terms.lend_a_hand(practice)
    assert (practice.pool.qvel[:, robot.v + 3] < -.5).all()
    assert (np.abs(practice.pool.qvel[:, practice.board.v]) < 1e-3).all()
    plan.stage[:], before = terms.RIDE, practice.pool.qvel.copy()  # No hand to lean on while riding.
    terms.lend_a_hand(practice)
    assert (practice.pool.qvel == before).all()
    plan.stage[:] = terms.GET_ON
    plan.help, before = 0., practice.pool.qvel.copy()
    terms.lend_a_hand(practice)
    assert (practice.pool.qvel == before).all()
    plan.help = 1.
    practice.restart(np.arange(48))


def test_the_test_drives_whole_sessions():
    """Without any policy the duck just stands beside the board: that must not count as safe."""
    from mjlab_microduck.wonderduck.skateboard import sessions

    class Still:
        get_inputs = staticmethod(lambda: [SimpleNamespace(name="obs")])
        run = staticmethod(lambda _, inputs: [np.zeros((1, 14), np.float32)])

    original, sessions.load = sessions.load, lambda policy: Still
    try:
        result = sessions.run((None, "ordinary", 1))
    finally:
        sessions.load = original
    assert result["fell_during"] == "ride" and not result["safe"] and not result["got_on"]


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
