"""The WonderDuck's swing: model, pumping controller and training task (CPU only)."""

import json
import math
import signal
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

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
from mjlab_microduck.wonderduck.swing.pump import HOME, JOINT_ORDER, Pump
from mjlab_microduck.wonderduck.swing.rehearse import ride
from mjlab_microduck.wonderduck.swing import ride as robot_program
from mjlab_microduck.wonderduck.swing.ride import Ride
from mjlab_microduck.wonderduck.swing.simulate import JOINTS, SEATED_POSE, SwingSimulation
from mjlab_microduck.wonderduck.swing.skill import MEMORY, build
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


# Swinging, braking until the legs are down, starting again; and stopping early with a fresh memory.
@pytest.mark.parametrize("commands", ([1.0] * 400 + [0.0] * 400 + [1.0] * 200, [0.0] * 1500))
def test_exported_skill_computes_the_same_as_the_pump(skill_path, commands):
    session = onnxruntime.InferenceSession(skill_path, providers=["CPUExecutionProvider"])
    notes = session.get_modelmeta().custom_metadata_map
    home = np.array([float(value) for value in notes["default_joint_pos"].split(",")])
    order = [JOINT_ORDER.index(joint) for joint in notes["joint_names"].split(",")]
    shapes = {entry.name: entry.shape for entry in (*session.get_inputs(), *session.get_outputs())}
    assert shapes["obs"] == [1, 61] and shapes["actions"] == [1, 14]
    assert all(shapes[name] == [1, 1, MEMORY] for name in ("h_in", "c_in", "h_out", "c_out"))
    pump, memory, rng = Pump(), np.zeros((2, 1, 1, MEMORY), np.float32), np.random.default_rng(1)
    hanging = rng.normal(0, 0.2, 14)  # Where the joints are at the start, from the home pose, in the robot's order.
    for step, command in enumerate(commands):
        loudness = min(step / 400, 1.0) if command or len(commands) > 1000 else max(0.0, 1 - (step - 400) / 200)
        gyro = np.array([0.3, 5.0, 0.3]) * rng.normal(size=3) * loudness + 0.05
        obs = np.zeros((1, 61), np.float32)
        obs[0, :3], obs[0, 6:20], obs[0, 48] = gyro, hanging, command
        actions, *memory = session.run(["actions", "h_out", "c_out"],
                                       dict(obs=obs, h_in=memory[0], c_in=memory[1]))
        np.testing.assert_allclose(actions[0] + home, pump.act(gyro, not command, (home + hanging)[np.argsort(order)])[order], atol=2e-3)


def test_the_legs_fold_in_slowly_from_where_they_hang():
    pump, hanging = Pump(), HOME + 0.3
    targets = np.array([hanging] + [pump.act(np.zeros(3), joints=hanging) for _ in range(74)])
    assert np.abs(np.diff(targets, axis=0)).max() < 0.05  # 2.5 rad/s.
    assert np.abs(targets[-1] - hanging).max() > 0.5  # Folded, ready for the first kick.


def test_the_legs_go_down_slowly_and_then_ignore_the_gyro():
    pump = Pump()
    swinging = [pump.act((0.0, 3 * math.cos(0.092 * i), 0.0)) for i in range(300)]
    ending = np.array([swinging[-1]] + [pump.act((0.0, 3 * 0.99**i * math.cos(0.092 * i), 0.0), brake=True)
                                        for i in range(1000)])
    down = np.flatnonzero((ending == HOME).all(axis=1))[0]
    assert (ending[down:] == HOME).all()
    assert np.abs(np.diff(ending[down - 75:], axis=0)).max() < 0.08  # 4 rad/s, slower than pumping.
    assert np.allclose(pump.act((2.0, 2.0, 2.0), brake=True), HOME)  # A hand moves the seat.


@pytest.mark.parametrize("stop_at", (None, 5.0))
def test_a_whole_ride_ends_on_the_ducks_own_feet(skill_path, stop_at):
    result = ride(skill_path, 341, 12.0, stop_at=stop_at, early_enter=True)
    assert result["stands"] and not result["fooled"]
    assert stop_at or result["highest_deg"] > 30
    assert result["left_over_deg"] < 5
    assert result["standing_frames"] <= 1


def frame(t, policy="held", rate=0.0, *, up=-1.0, sag=0.0, home=0.0):
    joints = [0.0] * 15
    joints[2], joints[12], joints[3], joints[13] = sag, -sag, sag, -sag
    return dict(t=t, policy=policy, imu=dict(gyro=[0.0, rate, 0.0]), targets=[home] * 15,
                joints=[home + joint for joint in joints], safety=dict(gravity=[0, 0, up], fallen=up > -0.5))


def drive(program, seconds, start=0.0, **state):
    """Feed the same kind of frame for a while and return the commands."""
    sent = []
    moving = state.pop("moving", False)
    for i in range(round(seconds * 50)):
        sent += [method for method, _ in program.update(frame(start + i * 0.02, home=0.01 * i * moving, **state))]
    return sent


def ready_to_swing():
    program = Ride()
    sent = drive(program, 7.5)
    assert sent[:4] == ["robot.enable", "robot.init", "robot.enable", "robot.do"] and set(sent[4:]) == {"robot.do"}
    program.update(frame(7.5, "swing"))
    assert program.stage == "swinging"
    return program


@pytest.mark.parametrize("trouble", (dict(rate=1.0), dict(up=-0.5), dict(sag=0.035)))
def test_does_not_start_unless_the_duck_hangs_upright_and_still(trouble):
    program = Ride()
    assert drive(program, 70.0, **trouble) == ["robot.enable", "robot.init", "robot.enable"]
    assert program.stage == "holding"  # Each "enable" switched the policies off.


def test_holds_still_when_the_skill_never_starts():
    program = Ride()
    drive(program, 12.0)
    assert program.stage == "holding"


def test_holds_still_when_something_else_takes_over():
    program = ready_to_swing()
    assert program.update(frame(7.52, "stand")) == [("robot.enable", {"on": False})]
    assert program.stage == "holding"


def test_ctrl_c_brakes_first_and_then_goes_limp():
    program = ready_to_swing()
    assert program.interrupt() == [("robot.do", {"skill": "swing-stop"})]
    program.update(frame(7.6, "swing-stop", 2.0))
    assert program.stage == "stopping"
    assert program.interrupt() == [("robot.relax", {})] and program.finished


def test_goes_limp_when_it_lies_down_or_cannot_brake():
    program = ready_to_swing()
    assert drive(program, 2.0, 7.52, policy="swing", up=0.0)[0] == "robot.relax"
    program = ready_to_swing()
    program.interrupt()
    assert drive(program, 1.0, 7.52, policy="swing")[-1] == "robot.relax"


def test_stands_up_only_on_its_feet_and_only_when_told():
    program = ready_to_swing()
    program.update(frame(7.6, "swing:unwind", 2.0))
    assert drive(program, 3.0, 7.62, policy="swing:unwind", moving=True) == []  # The legs are not down yet.
    assert drive(program, 1.0, 10.62, policy="swing:unwind") == ["robot.enable"]
    assert program.stage == "holding"
    assert drive(program, 100.0, 11.62) == [] and program.answer("\n") == []  # Still in the seat.
    assert drive(program, 2.0, 111.62, sag=0.035, up=-0.7) == [] and program.answer("\n") == []
    assert drive(program, 2.0, 113.62, sag=0.035) == []
    assert program.answer("\n") == [("robot.enable", {"on": True})]
    drive(program, 3.0, 115.62, policy="stand", sag=0.035)
    assert program.stage == "done"


def test_can_take_off_a_duck_that_was_left_holding_still():
    program = Ride(finish=True)
    assert program.update(frame(0.0, "swing:unwind")) == [("robot.enable", {"on": False})]
    drive(program, 2.0, 0.02, sag=0.035)
    assert program.answer("") == [("robot.enable", {"on": True})]


def test_robot_program_talks_to_the_robot(tmp_path):
    """The real program in its own process, against a small stand-in for the robot's socket."""
    path, heard = str(tmp_path / "robotd.sock"), []
    server = socket.socket(socket.AF_UNIX)
    server.bind(path)
    server.listen()

    def serve(connection):
        for line in connection.makefile("r"):
            message = json.loads(line)
            heard.append(message["method"])
            if message["method"] == "robot.subscribe":
                for i in range(1000):
                    state = dict(jsonrpc="2.0", method="robot.state", params=frame(i * 0.02, up=0.0))
                    try:
                        connection.sendall((json.dumps(state) + "\n").encode())
                    except OSError:
                        return
                    time.sleep(0.02)
            elif "id" in message:
                reply = dict(jsonrpc="2.0", id=message["id"], result=dict(accepted=True))
                connection.sendall((json.dumps(reply) + "\n").encode())

    def accept():
        while True:
            threading.Thread(target=serve, args=(server.accept()[0],), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    process = subprocess.Popen([sys.executable, robot_program.__file__, "--socket", path], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, text=True)
    assert "Servos on" in process.stdout.readline()
    process.send_signal(signal.SIGHUP)  # The terminal goes away. The ride goes on.
    time.sleep(0.5)
    assert process.poll() is None and "robot.relax" not in heard
    process.send_signal(signal.SIGINT)
    assert process.wait(10) == 1
    assert heard == ["robot.subscribe", "robot.enable", "robot.init", "robot.relax"]
