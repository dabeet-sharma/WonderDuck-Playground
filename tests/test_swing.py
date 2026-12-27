"""The WonderDuck's swing: model, pumping controller and training task (CPU only)."""

from types import SimpleNamespace

import math
import mujoco
import numpy as np
import onnxruntime
import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab_microduck.wonderduck.robot.contact_profiles import training_contact_profile
from mjlab_microduck.wonderduck.swing import model as swing
from mjlab_microduck.wonderduck.swing.evaluate import run
from mjlab_microduck.wonderduck.swing.pump import JOINT_ORDER, Pump
from mjlab_microduck.wonderduck.swing.rehearse import ride
from mjlab_microduck.wonderduck.swing.ride import Ride, swing as swing_on_robot
from mjlab_microduck.wonderduck.swing.simulate import JOINTS, SEATED_POSE, SwingSimulation
from mjlab_microduck.wonderduck.swing.skill import build
from mjlab_microduck.wonderduck.tasks import swing_terms as terms
from mjlab_microduck.wonderduck.tasks.wonderduck_swing_env_cfg import get_swing_spec

TASK = "Mjlab-Swing-Wonderduck"


@pytest.fixture(scope="module")
def sim():
    return SwingSimulation()


def test_seat_has_weight_and_clears_the_seated_duck(sim):
    sim.restart(randomize=False)
    assert 0.19 < sim.model.body("swing_seat").mass[0] < 0.24
    assert sim.data.ncon == 0
    pumping = [sim.model.geom(name).id for name in swing.SEAT_PARTS]
    assert all(sim.model.geom_contype[geom] for geom in pumping)


def test_legs_cannot_pass_through_the_seat(sim):
    sim.restart(randomize=False)
    for name, value in (("left_hip_pitch", 0.7), ("left_knee", -1.2)):
        sim.data.qpos[sim.model.joint(name).qposadr[0]] = value
    mujoco.mj_forward(sim.model, sim.data)
    names = {sim.model.geom(g).name for g in sim.data.contact.geom.ravel()}
    assert names & set(swing.SEAT_PARTS)


def test_cords_only_pull(sim):
    sim.restart(randomize=False)
    sim.data.qpos[2] += 0.05  # Lift the duck: every cord goes slack.
    mujoco.mj_forward(sim.model, sim.data)
    # Passive springs are the only passive force besides damping, and nothing moves.
    assert np.abs(sim.data.qfrc_passive).max() == pytest.approx(0.0, abs=1e-9)


def test_starts_at_rest_and_stays_there_without_pumping():
    assert run(None, 0, 6.0, randomize=False)["late_angle_deg"] < 1.0


def test_let_go_from_the_front_it_starts_at_that_angle(sim):
    sim.restart(randomize=False, start_angle=math.radians(40))
    state = sim.measure()
    assert math.degrees(state["angle"]) == pytest.approx(40, abs=0.1)
    assert state["shortest"] == pytest.approx(swing.CORD_LENGTH + 0.001, abs=1e-3)


def test_pumping_builds_up_a_clean_swing():
    result = run(Pump(), 341, 20.0)
    assert result["late_angle_deg"] > 20
    assert result["sideways_m"] < 0.02 and result["shortest_cord_m"] > swing.CORD_LENGTH - 0.02


def test_pump_moves_both_legs_alike():
    pump = Pump()
    targets = np.array([pump.act((0.0, math.cos(0.092 * i), 0.0)) for i in range(200)])
    legs = [(targets[:, JOINTS.index(f"left_{n}")], targets[:, JOINTS.index(f"right_{n}")])
            for n in ("hip_pitch", "knee", "ankle")]
    assert all(np.allclose(left, -right) for left, right in legs)
    assert np.ptp(targets, axis=0).max() > 0.3


def test_training_uses_the_same_swing_and_pose():
    cfg = load_env_cfg(TASK)
    robot = cfg.scene.entities["robot"]
    assert training_contact_profile(robot.spec_fn) == "full"
    model = get_swing_spec().compile()
    assert model.ntendon == 4 and model.body("trunk_base").pos == pytest.approx(swing.SEATED_POSITION)
    assert [robot.init_state.joint_pos[name] for name in JOINTS] == SEATED_POSE.tolist()
    # World-fixed cord anchors do not follow a grid of robots.
    assert cfg.scene.env_spacing == 0.0


def test_policy_sees_only_what_the_robot_measures():
    actor = load_env_cfg(TASK).observations["actor"].terms
    assert "base_lin_vel" not in actor
    assert actor["command"].func is terms.heading_cue
    assert actor["head_command"].func is actor["body_command"].func is terms.zero_pad
    assert load_rl_cfg(TASK).experiment_name == "wonderduck_swing"


def fake_env(angles, *, sideways=0.0):
    angles = torch.tensor(angles)
    count, half = len(angles), swing.SIDE
    middle = torch.stack((swing.CORD_LENGTH * angles.sin(), torch.full((count,), sideways),
                          -swing.CORD_LENGTH * angles.cos()), dim=1)
    side = torch.tensor([0.0, half, 0.0])
    top = torch.zeros(count, 3)
    points = torch.stack((top + side, top - side, *(middle + side, middle - side) * 2), dim=1)
    robot = SimpleNamespace(
        find_sites=lambda names, preserve_order: (list(range(6)), names),
        find_tendons=lambda names, preserve_order: (list(range(4)), names),
        data=SimpleNamespace(site_pos_w=points, site_lin_vel_w=torch.zeros_like(points),
                             tendon_len=torch.full((count, 4), swing.CORD_LENGTH)))
    return SimpleNamespace(num_envs=count, device="cpu", step_dt=0.02, common_step_counter=5,
                           max_episode_length=1200, episode_length_buf=torch.full((count,), 5),
                           scene={"robot": robot})


def test_height_pays_only_for_a_clean_swing():
    assert terms.height(fake_env([0.0, 1.0])).tolist() == pytest.approx([0.0, 1 - math.cos(1.0)], abs=1e-5)
    assert terms.height(fake_env([1.0], sideways=0.04))[0] < 0.01


def test_new_peaks_pay_once_and_on_both_sides():
    env = fake_env([0.05, -0.05])
    first = terms.new_peak(env)
    assert first[0] > 0 and first[0] == pytest.approx(first[1])
    assert terms.new_peak(env).tolist() == [0.0, 0.0]


@pytest.fixture(scope="module")
def skill_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("swing") / "swing.onnx"
    build(path)
    return path


@pytest.mark.parametrize("command", (1.0, 0.0))
def test_exported_skill_computes_the_same_as_the_pump(skill_path, command):
    session = onnxruntime.InferenceSession(skill_path, providers=["CPUExecutionProvider"])
    notes = session.get_modelmeta().custom_metadata_map
    home = np.array([float(value) for value in notes["default_joint_pos"].split(",")])
    order = [JOINT_ORDER.index(joint) for joint in notes["joint_names"].split(",")]
    shapes = {entry.name: entry.shape for entry in (*session.get_inputs(), *session.get_outputs())}
    assert shapes["obs"] == [1, 61] and shapes["actions"] == [1, 14]
    assert all(shapes[name] == [1, 1, 3] for name in ("h_in", "c_in", "h_out", "c_out"))
    pump, memory, rng = Pump(), np.zeros((2, 1, 1, 3), np.float32), np.random.default_rng(1)
    for step in range(400):
        gyro = np.array([0.3, 5.0, 0.3]) * rng.normal(size=3) * (step / 400)
        obs = np.zeros((1, 61), np.float32)
        obs[0, :3], obs[0, 48] = gyro, command
        actions, *memory = session.run(["actions", "h_out", "c_out"],
                                       dict(obs=obs, h_in=memory[0], c_in=memory[1]))
        np.testing.assert_allclose(actions[0] + home, pump.act(gyro, brake=not command)[order], atol=2e-3)


def test_a_whole_ride_pumps_up_stops_and_lets_go(skill_path):
    result = ride(skill_path, 341, 12.0)
    assert result["ended"] == "done"
    assert result["highest_deg"] > 30
    assert result["left_over_deg"] < 8
    assert result["standing_frames"] <= 2


def frame(t, policy, rate=0.0):
    return dict(t=t, policy=policy, imu=dict(gyro=[0.0, rate, 0.0]))


def test_robot_program_gives_up_when_the_skill_never_starts():
    program, sent = Ride(), []
    for i in range(500):
        sent += [method for method, _ in program.update(frame(i * 0.02, "held"))]
        if program.finished:
            break
    assert program.stage == "failed"
    assert sent[:2] == ["robot.init", "robot.enable"] and set(sent[2:]) == {"robot.do"}


def test_robot_program_ends_when_something_else_takes_over():
    program = Ride()
    program.update(frame(0.0, "swing", 2.0))
    assert program.stage == "swinging"
    program.update(frame(0.02, "stand"))
    assert program.stage == "interrupted" and program.finished


def test_robot_program_relaxes_the_robot_whatever_happens():
    class Robot:
        asked = []

        def ask(self, method, params=None):
            self.asked.append(method)

        tell = ask

        def states(self):
            yield frame(0.0, "swing")
            raise ConnectionError

    with pytest.raises(ConnectionError):
        swing_on_robot(Robot())
    assert Robot.asked[-1] == "robot.relax"
