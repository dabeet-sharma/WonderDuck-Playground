import math
from pathlib import Path
import shutil
import subprocess
import threading
import time

import numpy as np
import pytest

from kart_stand_in import KartStandIn, KartWorld
from mjlab_microduck.wonderduck.kart import robot
from mjlab_microduck.wonderduck.kart.driver import Driver
from mjlab_microduck.wonderduck.kart.pose import FootDriver, HOME, JOINTS, build
from mjlab_microduck.wonderduck.kart.simulate import PEDAL_TRAVEL, World, pedal_to_duty
from mjlab_microduck.wonderduck.kart.track import LANE_GAP, follow_line, track

ELECTRONICS = Path(__file__).resolve().parents[1] / "hardware/wonderkart/electronics"


def test_policy_file_presses_the_pedals():
    import onnxruntime

    session = onnxruntime.InferenceSession(build().SerializeToString(), providers=["CPUExecutionProvider"])
    feet, last = FootDriver(), np.zeros(14)
    feet.last = np.zeros(14)       # from standing
    for step in range(120):
        left, right, yaw = (1., .4, .3) if step > 60 else (0., 0., 0.)
        seen = np.random.default_rng(step).normal(size=61).astype(np.float32)
        seen[34:48], seen[48:61] = last, 0.
        seen[48], seen[53], seen[56], seen[57] = 1., yaw, left, right
        last = session.run(None, {"obs": seen[None]})[0][0]
        np.testing.assert_allclose(HOME + last, feet.targets(left, right, (0., 0., yaw, 0.)), atol=1e-5)
    seen[48:61] = 0.               # standing up again
    for _ in range(120):
        seen[34:48] = last = session.run(None, {"obs": seen[None]})[0][0]
    np.testing.assert_allclose(last, 0., atol=1e-5)
    assert abs((HOME + feet.last)[JOINTS.index("head_yaw")] - .3) < 1e-6


def test_follow_line_ignores_the_far_side_of_the_track():
    near = np.stack([np.linspace(.3, 1., 80), .1 * np.linspace(0., 1., 80)], axis=1)
    far = np.stack([np.linspace(.3, 1., 80), np.full(80, .9)], axis=1)
    row = follow_line(np.concatenate([far, near]))
    assert len(row) > 10 and np.all(row[:, 1] < .15)
    assert np.all(np.diff(row[:, 0]) > 0)


def test_track_has_room_for_two_lanes():
    home = track()
    passing = home.beside(LANE_GAP)
    gaps = [abs(home.locate(point)[1]) for point in passing.points]
    assert min(gaps) > LANE_GAP - .01 and max(gaps) < LANE_GAP + .01


def test_each_pedal_drives_its_own_side():
    world = World(looks=False)
    kart = world.karts[0]
    assert all(.3 < full / PEDAL_TRAVEL < .95 for full in kart.full)       # the feet reach, without hitting the stops
    turned = {}
    for name, pedals in dict(left=(1., 0.), right=(0., 1.), both=(1., 1.), none=(0., 0.)).items():
        world.start([(0., 0., 0.)])
        kart.wanted = pedals
        for _ in range(60):
            world.step()
        turned[name] = kart.pose
        assert kart.upright and np.linalg.norm(kart.slip) < .006
    assert turned["left"][2] < -.5 and turned["right"][2] > .5             # pushing the left side turns it right
    assert turned["both"][0] > .4 and abs(turned["both"][2]) < .2
    assert np.linalg.norm(turned["none"]) < .01


def test_firmware_curve_matches_the_simulator():
    assert pedal_to_duty(.05) == 0. and pedal_to_duty(1.) == 1.
    assert "dead = 0.12f, full = 0.95f" in (ELECTRONICS / "wonderkart_drive/pedals.h").read_text()


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a C++ compiler")
def test_firmware(tmp_path):
    program = tmp_path / "test_pedals"
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", ELECTRONICS / "test_pedals.cpp", "-o", program], check=True)
    subprocess.run([program], check=True)


def test_driver_stops_without_a_line():
    driver = Driver()
    for step in range(20):
        driver.feel(step * .02, 0.)
        command = driver.act(step * .02)
    assert command.left == command.right == 0. and command.mode == "looking for the line"


def options(stand_in, folder):
    return ["--robot-socket", str(stand_in.robot_path), "--media-socket", str(stand_in.media_path),
            "--colours", str(folder / "colours.json"), "--policy", str(folder / "drive.onnx"), "--countdown", "0"]


def test_robot_program_from_install_to_drive(tmp_path):
    import onnx

    onnx.save(build(), tmp_path / "drive.onnx")
    world = KartWorld()
    stand_in = KartStandIn(tmp_path, world)
    try:
        extra = options(stand_in, tmp_path)
        assert robot.main(["drive", "--seconds", "1", *extra]) == 1        # not seated yet
        assert robot.main(["seat", *extra]) == 1                           # not installed yet
        assert robot.main(["install", *extra]) == 0 and stand_in.slot == str(tmp_path / "drive.onnx")
        assert robot.main(["seat", *extra]) == 0 and world.seated
        time.sleep(.1)
        assert robot.main(["watch", "--seconds", "1", *extra]) == 0
        assert world.travelled == pytest.approx(0., abs=1e-6)
        assert robot.main(["drive", "--seconds", "9", "--pace", "1", *extra]) == 0
        assert world.travelled > 1.5 and abs(world.offset) < .1
        time.sleep(.1)
        assert stand_in.owner is None and not world.pedals.any()
        assert robot.main(["stand", *extra]) == 0 and not world.seated
        assert robot.main(["uninstall", *extra]) == 0 and stand_in.slot is None
    finally:
        stand_in.close()


@pytest.mark.parametrize("trouble, words", [("tilt", "tilted"), ("fall", "tipped over"), ("stop", "refused control"),
                                            ("camera", "camera")])
def test_robot_program_lets_go_of_the_pedals(tmp_path, capsys, trouble, words):
    world = KartWorld()
    world.seated = True
    stand_in = KartStandIn(tmp_path, world)

    def cause():
        time.sleep(2.)
        if trouble == "tilt":
            world.tilt = math.radians(30)
        elif trouble == "fall":
            world.fallen = True
        elif trouble == "stop":
            stand_in.stop_button()
        else:
            stand_in.camera_works = False

    try:
        threading.Thread(target=cause, daemon=True).start()
        assert robot.main(["drive", "--seconds", "12", *options(stand_in, tmp_path)]) == 1
        assert words in capsys.readouterr().err
        time.sleep(.1)
        assert not world.pedals.any()
    finally:
        stand_in.close()
