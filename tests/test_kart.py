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
from mjlab_microduck.wonderduck.kart.driver import Driver, inside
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


class Ride:
    """A driver on the test track that sees both lines perfectly. The kart does exactly what the driver believes it does."""

    def __init__(self, off=0., turned=0.):
        self.driver, self.track, self.now, self.tick = Driver(), track(), 0., 0
        x, y, yaw = self.track.at(1.)
        self.start = np.array([x - off * math.sin(yaw), y + off * math.cos(yaw), yaw + turned])
        self.lines = [np.array([line.at(s)[:2] for s in np.arange(0., line.length, .01)])
                      for line in (self.track, self.track.beside(LANE_GAP))]
        self.spin, self.sees, self.karts, self.modes = 0., True, (), []

    def pose(self):
        x, y, yaw = self.driver.pose
        c, s = math.cos(self.start[2]), math.sin(self.start[2])
        return np.array([self.start[0] + c * x - s * y, self.start[1] + s * x + c * y, self.start[2] + yaw])

    def run(self, seconds, until=None):
        for _ in range(round(seconds / .02)):
            driver = self.driver
            turn = (driver.wheels[1] - driver.wheels[0]) / 2 / .0682 / driver.cfg.spread + self.spin
            driver.feel(self.now, turn)
            if self.tick % 4 == 0:
                views = [inside(line, self.pose()) for line in self.lines]
                views = [v[(v[:, 0] > .16) & (np.abs(v[:, 1]) < .1 + 1.2 * v[:, 0]) & (np.linalg.norm(v, axis=1) < 1.5)] for v in views]
                driver.see(self.now, views if self.sees else [np.empty((0, 2))] * 2, np.array(self.karts))
            command = driver.act(self.now)
            self.modes.append(command.mode)
            self.now, self.tick = self.now + .02, self.tick + 1
            if until == driver.phase:
                break
        return command


def test_driver_starts_only_when_everything_is_in_order():
    ride = Ride()
    ride.sees = False
    command = ride.run(3.)
    assert command.left == command.right == 0. and command.mode == "waiting to see the line"
    ride.sees, ride.spin = True, .3                            # someone still turns the kart
    ride.run(1.)
    assert ride.driver.phase == "waiting"
    ride.spin = 0.
    command = ride.run(.8)
    assert ride.driver.phase == "waiting" and command.mode == "setting off in 1 s"       # it wants a second of rest
    ride.run(1.)
    assert ride.driver.phase == "driving"

    beside, across, blocked = Ride(off=.2), Ride(turned=1.3), Ride()
    blocked.karts = [(.45, 0.)]
    for ride in (beside, across, blocked):
        command = ride.run(3.)
        assert ride.driver.phase == "waiting" and command.left == command.right == 0.
    assert command.mode == "waiting: a kart is close in front"


def test_driver_pulls_away_gently_stops_and_stays_parked():
    ride = Ride()
    ride.run(3., until="driving")
    ride.run(.3)
    assert ride.driver.wheels.mean() < .25
    ride.run(6.)
    assert ride.driver.speed > .4 and abs(ride.track.locate(ride.pose()[:2])[1]) < .08
    ride.driver.finish()
    before = ride.pose()
    ride.run(5., until="parked")
    assert ride.driver.phase == "parked"
    assert np.linalg.norm(ride.pose()[:2] - before[:2]) < .6 and abs(ride.track.locate(ride.pose()[:2])[1]) < .08
    ride.driver.finish()
    ride.spin = 1.                                             # being lifted out
    command = ride.run(5.)
    assert command.left == command.right == 0. and command.mode == "parked"


def test_driver_that_loses_the_line_stops_and_then_parks():
    ride = Ride()
    ride.run(5.)
    ride.sees = False
    command = ride.run(1.5)
    assert command.left == command.right == 0. and command.mode == "looking for the line"
    ride.sees = True
    ride.run(3.)
    assert ride.driver.phase == "driving" and ride.driver.speed > .3      # it drives on if the line comes back in time
    ride.sees = False
    ride.run(9.)
    ride.sees = True
    command = ride.run(3.)
    assert ride.driver.phase == "parked" and command.left == command.right == 0.


def test_driver_knows_a_lane_that_it_cannot_see_from_the_other():
    ride = Ride()
    ride.run(3.)
    ride.lines[1] = np.empty((0, 2)) + 99.
    ride.run(2.)
    lane = ride.driver.lanes[1]
    assert lane.ready(ride.now) and len(lane.path) >= 6
    points = lane.path @ np.array([[math.cos(a := ride.start[2]), math.sin(a)], [-math.sin(a), math.cos(a)]]) + ride.start[:2]
    assert all(abs(ride.track.locate(point)[1] + LANE_GAP) < .03 for point in points)


def test_driver_does_not_take_the_lines_behind_it_for_the_way_ahead():
    ride = Ride()
    ride.run(3.)
    driver, before = ride.driver, [lane.path.copy() for lane in ride.driver.lanes]
    behind = [inside(line, ride.pose()) for line in ride.lines]
    behind = [view[(view[:, 0] < -.05) & (np.linalg.norm(view, axis=1) < 1.)] for view in behind]
    assert all(len(view) > 20 for view in behind)
    driver.see(ride.now, behind, np.empty((0, 2)))
    for lane, path in zip(driver.lanes, before):
        np.testing.assert_array_equal(lane.path, path)


def test_kart_brakes_and_holds_still():
    world = World(looks=False)
    kart = world.karts[0]
    world.start([(0., 0., 0.)])
    kart.wanted = 1., 1.
    for _ in range(100):
        world.step()
    moving = kart.pose
    kart.wanted = 0., 0.                                       # the hardest stop there is
    for _ in range(50):
        world.step()
    stopped = kart.pose
    assert .02 < np.linalg.norm(stopped[:2] - moving[:2]) < .3
    for _ in range(150):
        world.step()
    assert np.linalg.norm(kart.pose[:2] - stopped[:2]) < .001 and kart.upright and np.linalg.norm(kart.slip) < .006
    assert all(abs(kart.pedal_angle(side)) < .05 * kart.full[side] for side in (0, 1))


def options(stand_in, folder):
    return ["--robot-socket", str(stand_in.robot_path), "--media-socket", str(stand_in.media_path),
            "--colours", str(folder / "colours.json"), "--policy", str(folder / "drive.onnx"), "--countdown", "0"]


def test_robot_program_from_install_to_drive(tmp_path, capsys):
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
        assert "parked, with both feet off the pedals" in capsys.readouterr().out
        assert world.travelled > 1.5 and abs(world.offset) < .1 and world.wheels.max() < .01      # it has stopped
        time.sleep(.1)
        assert stand_in.owner is None and not world.pedals.any()
        assert robot.main(["stand", *extra]) == 0 and not world.seated
        assert robot.main(["uninstall", *extra]) == 0 and stand_in.slot is None
    finally:
        stand_in.close()


def test_robot_program_does_not_set_off_without_a_line(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(robot, "START_LIMIT", 2.)
    world = KartWorld()
    world.seated = True
    world.floor[:] = world.floor[0, 0]
    stand_in = KartStandIn(tmp_path, world)
    try:
        assert robot.main(["drive", "--seconds", "5", *options(stand_in, tmp_path)]) == 1
        assert "never set off: waiting to see the line" in capsys.readouterr().err
        assert world.travelled == pytest.approx(0., abs=1e-6) and not world.pedals.any()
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
