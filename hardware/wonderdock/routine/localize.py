"""Where the duck is relative to the dock: from the dock's AprilTag, carried on by the duck's own odometry.

Dock frame: metres, origin on the floor below the docked duck's trunk, x out of the dock into the room, y to the docked
duck's left, z up. The docked duck is at (0, 0) and faces heading 0.

Needs numpy and OpenCV. It uses nothing from the simulator, so the same code runs on the robot.
"""

from collections import deque
from dataclasses import dataclass, field
import math

import cv2
import numpy as np

TAG_ID = 0
TAG_SIZE = .08                        # side of the black square, m
TAG_POSITION = np.array([-.1895, 0., .179])  # centre of the tag on the sign

# From the trunk to the camera, as in Hiwonder's robot.xml: offset, then the joint that turns what follows.
HEAD_CHAIN = (((.019989344, 0., .03966658), (0., -1., 0.)),     # neck_pitch
              ((0., 0., .049993328), (0., 1., 0.)),             # head_pitch
              ((0., 0., .017581068), (0., 0., 1.)),             # head_yaw
              ((0., 0., .015917104), (-1., 0., 0.)))            # head_roll
CAMERA_OFFSET = (.0605025470762, -8.87425725818e-05, .0125754098033)
PIXEL_ERROR, TILT_ERROR = .2, math.radians(1.5)     # assumed when fitting the tag
CAMERA_AXES = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])   # OpenCV's x right, y down, z forward


@dataclass
class Camera:
    """The camera as its raw picture comes. These are the numbers Hiwonder ships for it; the robot reports its own.

    It is mounted a quarter turn off: raw right is down, and raw down is left. rotate says so, in degrees."""
    width: int = 1280
    height: int = 960
    fx: float = 1061.8
    fy: float = 1062.2
    cx: float = 596.8
    cy: float = 474.6
    distortion: list = field(default_factory=lambda: [-.34695, .14616, -.00074492, -.0022167, -.016437])
    rotate: int = 90

    @classmethod
    def from_video(cls, video):
        """From the robot's answer to media.video."""
        lens = video["intrinsics"]
        return cls(video["width"], video["height"], lens["fx"], lens["fy"], lens["cx"], lens["cy"],
                   list(lens.get("distortion") or [0.] * 5), video["rotate"])

    def matrix(self):
        return np.array([[self.fx, 0., self.cx], [0., self.fy, self.cy], [0., 0., 1.]])

    def upright(self):
        """Turns raw camera directions (x right, y down, z forward) into upright ones."""
        c, s = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}[self.rotate]
        return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def rotate(yaw, xy):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * xy[0] - s * xy[1], s * xy[0] + c * xy[1]])


def turn_z(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def quaternion_matrix(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def camera_in_trunk(head):
    """Rotation and position of the camera in the trunk's frame. head: neck pitch, head pitch, yaw and roll, rad."""
    rotation, position = np.eye(3), np.zeros(3)
    for (offset, axis), angle in zip(HEAD_CHAIN, head):
        position = position + rotation @ np.array(offset)
        rotation = rotation @ cv2.Rodrigues(np.array(axis) * float(angle))[0]
    return rotation @ CAMERA_AXES, position + rotation @ np.array(CAMERA_OFFSET)


@dataclass
class Sighting:
    pose: np.ndarray       # trunk x, y and heading in the dock frame, from this picture alone
    tag: np.ndarray        # tag centre seen from the trunk, on level axes that turn with the trunk, m
    distance: float        # camera to tag, m
    error_px: float        # what is left of the fit


class TagFinder:
    def __init__(self, camera=None):
        self.camera = camera or Camera()
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), parameters)
        half = TAG_SIZE / 2
        # The tag's corners in OpenCV's order, in the dock frame relative to the tag's centre.
        # Facing the sign from the room, left in the picture is the dock's -y side.
        self.corners = np.array([[0, -half, half], [0, half, half], [0, half, -half], [0, -half, -half]])

    def find(self, gray, trunk_rotation, head):
        """The dock's tag in a grey picture, or None. trunk_rotation: trunk to world, from the IMU (only its tilt is
        used). head: the four head joint angles when the picture was taken."""
        found, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return None
        hits = [c.reshape(4, 2).astype(float) for c, i in zip(found, ids.ravel()) if i == TAG_ID]
        if len(hits) != 1:
            return None
        scale = gray.shape[1] / self.camera.width
        pixels = cv2.undistortPoints((hits[0] / scale)[:, None], self.camera.matrix(),
                                     np.array(self.camera.distortion))[:, 0] @ self.camera.upright()[:2, :2].T
        # Level the trunk: keep the IMU's tilt, drop its heading. The tag stands upright, so only its place and turn
        # are unknown. That is far steadier than a free fit of a small tag seen head-on.
        yaw = math.atan2(trunk_rotation[1, 0], trunk_rotation[0, 0])
        level = turn_z(-yaw) @ trunk_rotation
        rotation, position = camera_in_trunk(head)
        to_level, origin = level @ rotation, level @ position
        return self._fit(pixels, to_level, origin)

    def _fit(self, pixels, to_level, origin):
        # The camera never sits quite straight, and 1 degree of roll would read as several degrees of turn. So the fit
        # may also tilt the picture a little, against a weak pull towards zero.
        pull = PIXEL_ERROR / self.camera.fx / TILT_ERROR

        def residual(p):
            points = (p[:3] + self.corners @ turn_z(p[3]).T - origin) @ to_level   # into the camera
            points = points + np.cross((p[5], 0., p[4]), points)
            if (points[:, 2] < .02).any():
                return np.full(10, 1e3)
            return np.append((points[:, :2] / points[:, 2:] - pixels).ravel(), p[4:] * pull)
        side = np.mean([np.linalg.norm(pixels[i] - pixels[i - 1]) for i in range(4)])
        ray = np.append(pixels.mean(0), 1.)
        start = origin + to_level @ ray * TAG_SIZE / side
        facing = math.atan2(*(origin - start)[1::-1])      # the tag looks at the camera, more or less
        best, best_cost = None, np.inf
        for turn in (-.6, 0., .6):                          # both mirror solutions
            p = np.append(start, (facing + turn, 0., 0.))
            damping = 1e-6
            r = residual(p)
            for _ in range(25):
                J = np.stack([(residual(p + e) - r) / 1e-6 for e in np.eye(6) * 1e-6], 1)
                step = np.linalg.solve(J.T @ J + damping * np.eye(6), -J.T @ r)
                new = residual(p + step)
                if new @ new < r @ r:
                    p, r, damping = p + step, new, damping / 5
                    if np.abs(step).max() < 1e-7:
                        break
                else:
                    damping *= 10
            if r @ r < best_cost:
                best, best_cost = p, r @ r
        error = math.sqrt(best_cost / 4) * self.camera.fx
        if error > 4.:
            return None
        heading = wrap(-best[3])                            # the tag faces +x in the dock frame
        xy = TAG_POSITION[:2] - rotate(heading, best[:2])
        return Sighting(np.array([*xy, heading]), best[:3], float(np.linalg.norm(best[:3] - origin)), error)


class Localizer:
    """Keeps the dock's place in the odometry frame, from the recent sightings, the closest ones counting most."""

    def __init__(self, keep=25):
        self.sightings = deque(maxlen=keep)
        self.last_seen = None

    def reset(self):
        self.sightings.clear()
        self.last_seen = None

    def add(self, time, sighting, odometry):
        """odometry: x, y and heading when the picture was taken."""
        odometry = np.asarray(odometry, float)
        tag = odometry[:2] + rotate(odometry[2], sighting.tag[:2])
        turn = wrap(sighting.pose[2] - odometry[2])
        self.sightings.append((time, tag, turn, sighting.distance, odometry))
        self.last_seen = time

    def pose(self, odometry):
        """x, y and heading of the trunk in the dock frame, or None before the first sighting."""
        if not self.sightings:
            return None
        odometry = np.asarray(odometry, float)
        newest = self.sightings[-1]
        weights = []
        for time, _, _, distance, then in self.sightings:
            # Odometry slips with every step and turn, so sightings from further back along the walk count less.
            moved = np.linalg.norm(newest[4][:2] - then[:2]) + .1 * abs(wrap(newest[4][2] - then[2]))
            weights.append((max(distance, .12) / .12) ** -4 * math.exp(-moved / .05 - (newest[0] - time) / 3.))
        weights = np.array(weights) / np.sum(weights)
        tag = sum(w * s[1] for w, s in zip(weights, self.sightings))
        reference = newest[2]
        turn = reference + sum(w * wrap(s[2] - reference) for w, s in zip(weights, self.sightings))
        xy = TAG_POSITION[:2] + rotate(turn, odometry[:2] - tag)
        return np.array([*xy, wrap(odometry[2] + turn)])
