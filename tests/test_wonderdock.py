"""The parts of the docking routine that need neither the simulator nor Hiwonder's policy."""

import math
from pathlib import Path
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hardware/wonderdock/routine"))

from localize import CAMERA_AXES, Localizer, TagFinder, camera_in_trunk, rotate, turn_z, wrap  # noqa: E402
from routine import Stepper  # noqa: E402
from sim_robot import TagPicture  # noqa: E402


@pytest.mark.parametrize("x, y, degrees, head_yaw", [(.25, 0., 180., 0.), (.5, .08, -170., 0.), (.22, 0., 62., 1.9)])
def test_tag_gives_the_pose(x, y, degrees, head_yaw):
    finder = TagFinder()
    picture = TagPicture(finder.camera, np.random.default_rng(0))
    trunk, head = turn_z(math.radians(degrees)), (0., 0., head_yaw, 0.)
    rotation, offset = camera_in_trunk(head)
    gray = picture.draw(trunk @ rotation, np.array([x, y, .12]) + trunk @ offset, 0.)
    assert gray is not None
    found = finder.find(gray, trunk, head)
    assert np.abs(found.pose[:2] - (x, y)).max() < .01
    assert abs(wrap(found.pose[2] - math.radians(degrees))) < math.radians(2.)
    # A different odometry frame must not matter.
    where, odometry = Localizer(), np.array([3., -1., 2.])
    where.add(0., found, odometry)
    moved = np.append(odometry[:2] + rotate(odometry[2], (.1, 0.)), odometry[2])
    pose = where.pose(moved)
    assert np.allclose(pose[:2], found.pose[:2] + rotate(found.pose[2], (.1, 0.)), atol=1e-9)


def test_camera_axes():
    rotation, _ = camera_in_trunk((0., 0., 0., 0.))
    assert np.allclose(rotation, CAMERA_AXES)


def test_stepper_reaches_the_spot_and_learns():
    stepper = Stepper()
    tolerance = np.array([.005, .007, .04])
    for error in ((.05, 0., 0.), (-.05, 0., 0.), (0., .06, 0.), (0., -.06, 0.)):
        left = np.array(error)
        for _ in range(8):
            if (np.abs(left) < tolerance).all():
                break
            left = left - stepper.move[stepper.best(left, tolerance)]
        assert (np.abs(left) < tolerance).all()
    before = stepper.move[0].copy()
    stepper.learn(0, before + (.01, 0., 0.))
    assert before[0] < stepper.move[0][0] < before[0] + .01
