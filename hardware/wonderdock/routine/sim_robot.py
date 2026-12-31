"""The routine's robot in simulation: the duck in MuJoCo, with a drawn camera picture and imperfect senses.

Everything the routine learns comes through what the real robot has: a grey picture, the IMU, joint angles, odometry and
the battery's voltage. The errors below are estimates, to be replaced by measurements on the robot.
"""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from dock_physics import Duck
from localize import CAMERA_AXES, TAG_ID, TAG_POSITION, TAG_SIZE, Camera, TagFinder, rotate, wrap

STICKER = 1.25 * TAG_SIZE      # the printed square with its white border
PLATE = .112                   # side of the sign's square head


@dataclass
class Errors:
    frame_period: float = .125
    latency: tuple = (.08, .2)             # s
    dropped: float = .1                    # share of pictures lost
    focal: float = .02                     # error left after calibration, sd
    centre_px: float = 8.
    camera_angle_deg: float = .7           # how the camera sits in the head, sd per axis
    tilt_deg: float = .4                   # the IMU's idea of upright, sd
    odometry_scale: float = .05            # worst case
    odometry_slip: float = .1              # sideways and forward error, share of each step's length, sd
    heading_drift_deg_per_s: float = .1    # worst case
    volts_noise: float = .015
    volts_rise: tuple = (.12, .3)          # when charging starts


class TagPicture:
    """Draws the sign the way the camera would see it."""

    def __init__(self, camera, rng):
        self.camera, self.rng = camera, rng
        n = 480                            # pixels across the sticker
        marker = cv2.aruco.generateImageMarker(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), TAG_ID, 384)
        self.sticker = np.full((n, n), 225, np.uint8)
        self.sticker[48:432, 48:432] = np.where(marker > 0, 225, 30)
        h = STICKER / 2
        self.corners = np.array([[0, -h, h], [0, h, h], [0, h, -h], [0, -h, -h]]) + TAG_POSITION
        p = PLATE / 2
        self.disc = np.array([[0, -p, p], [0, p, p], [0, p, -p], [0, -p, -p]]) + TAG_POSITION
        room = rng.integers(60, 170, (12, 16)).astype(np.uint8)
        self.room = cv2.resize(room, (camera.width, camera.height), interpolation=cv2.INTER_CUBIC)

    def project(self, points, rotation, position):
        local = (points - position) @ rotation @ self.camera.upright()
        # Far outside the picture the lens model folds back on itself.
        if (local[:, 2] < .03).any() or (np.abs(local[:, :2]) > .85 * local[:, 2:]).any():
            return None
        c = self.camera
        return cv2.projectPoints(local, np.zeros(3), np.zeros(3), c.matrix(), np.array(c.distortion))[0][:, 0]

    def draw(self, rotation, position, blur_px):
        """rotation, position: the camera in the dock frame. None when the sign isn't fully in the picture."""
        c = self.camera
        corners, disc = (self.project(p, rotation, position) for p in (self.corners, self.disc))
        if corners is None or disc is None or position[0] < TAG_POSITION[0] + .02:
            return None
        if (corners < 2).any() or (corners > np.array([c.width, c.height]) - 3).any():
            return None
        image = self.room.copy()
        cv2.fillConvexPoly(image, np.round(disc).astype(int), 205, cv2.LINE_AA)
        side = max(8, int(np.linalg.norm(corners[0] - corners[1]) * 1.5))
        sticker = cv2.resize(self.sticker, (side, side), interpolation=cv2.INTER_AREA) if side < 480 else self.sticker
        m = len(sticker)
        source = np.array([[0, 0], [m, 0], [m, m], [0, m]], np.float32) - .5
        H = cv2.getPerspectiveTransform(source, corners.astype(np.float32))
        size = (c.width, c.height)
        mask = cv2.warpPerspective(np.full_like(sticker, 255), H, size)
        image = np.where(mask > 127, cv2.warpPerspective(sticker, H, size, flags=cv2.INTER_LINEAR), image)
        blur = int(round(blur_px))
        if blur > 1:
            image = cv2.blur(image, (min(blur, 60), 1))
        image = cv2.GaussianBlur(image, (0, 0), .9)
        noise = self.rng.normal(0, 4, (c.height // 2, c.width // 2))
        noise = cv2.resize(noise, size, interpolation=cv2.INTER_NEAREST)
        return np.clip(image * self.light + noise, 0, 255).astype(np.uint8)

    light = 1.


class SimRobot:
    def __init__(self, duck, seed, errors=None, start=None, on_step=None):
        self.duck, self.errors, self.on_step = duck, errors or Errors(), on_step
        e, self.rng = self.errors, np.random.default_rng(seed)
        rng = self.rng
        x, y, heading = start if start is not None else random_start(rng)
        duck.place(x, y, heading, grip=rng.uniform(.6, 1.2), delay=int(rng.integers(duck.delay_steps[0], duck.delay_steps[1] + 1)))
        self.k, self.settled, self.command = 0, True, (0., 0., 0.)
        self.events, self.pending, self.next_frame = [], [], 0.
        true, zoom = Camera(), 1 + rng.normal(0, e.focal)
        true.fx, true.fy = true.fx * zoom, true.fy * zoom
        true.cx, true.cy = true.cx + rng.normal(0, e.centre_px), true.cy + rng.normal(0, e.centre_px)
        true.distortion[0] += rng.normal(0, .02)
        self.picture = TagPicture(true, rng)
        self.picture.light = rng.uniform(.5, 1.05)
        self.finder = TagFinder()
        self.mount = cv2.Rodrigues(np.radians(rng.normal(0, e.camera_angle_deg, 3)))[0]
        self.tilt = cv2.Rodrigues(np.radians(np.append(rng.normal(0, e.tilt_deg, 2), 0.)))[0]
        # Odometry starts anywhere, in its own frame.
        self.before = duck.pose
        self.odometry = np.array([*rng.uniform(-1, 1, 2), rng.uniform(-3, 3)])
        self.scale = 1 + rng.uniform(-1, 1) * e.odometry_scale
        self.drift = math.radians(rng.uniform(-1, 1) * e.heading_drift_deg_per_s)
        self.base_volts, self.rise = rng.uniform(7.2, 7.8), rng.uniform(*e.volts_rise)
        self.connected_ticks = 0
        self.head_joints = [duck.adapter.joint_names.index(n) for n in ("neck_pitch", "head_pitch", "head_yaw", "head_roll")]
        self.camera_body = duck.model.body("camera").id
        self.last_camera = None

    @property
    def time(self):
        return self.k * .02

    def tick(self):
        duck, e = self.duck, self.errors
        duck.step()
        self.k += 1
        pose = duck.pose
        moved = rotate(-self.before[2], pose[:2] - self.before[:2])
        moved = moved * self.scale + self.rng.normal(0, e.odometry_slip * np.linalg.norm(moved), 2)
        self.odometry = np.array([*(self.odometry[:2] + rotate(self.odometry[2], moved)),
                                  self.odometry[2] + wrap(pose[2] - self.before[2]) + self.drift * .02])
        self.before = pose
        self.connected_ticks = self.connected_ticks + 1 if duck.connected else 0
        speed = np.abs(duck.data.qvel[duck.adapter.qvel_indices]).max()
        self.settled = duck.policy != "sit" or (speed < .3 and self.time - self.moved_at > 1.)
        if self.settled and duck.policy == "sit" and not duck.sitting:
            duck.use("walk")
            duck.last_action.fill(0.)
        if self.on_step:
            self.on_step(self)

    def sightings(self):
        e, duck = self.errors, self.duck
        body = duck.data.xmat[self.camera_body].reshape(3, 3) @ self.mount
        axes = body @ CAMERA_AXES
        turned = 0. if self.last_camera is None else math.acos(np.clip(axes[:, 2] @ self.last_camera, -1, 1))
        self.last_camera = axes[:, 2].copy()
        if self.time >= self.next_frame:
            self.next_frame = self.time + e.frame_period
            if self.rng.random() > e.dropped:
                blur = turned / .02 * .008 * self.finder.camera.fx     # 8 ms exposure
                gray = self.picture.draw(axes, duck.data.xpos[self.camera_body], blur)
                if gray is not None:
                    trunk = self.tilt @ duck.data.xmat[duck.trunk].reshape(3, 3)
                    head = duck.adapter.encoder_positions()[self.head_joints]
                    found = self.finder.find(gray, trunk, head)
                    if found is not None:
                        ready = self.time + self.rng.uniform(*e.latency)
                        self.pending.append((ready, (self.time, found, self.odometry.copy())))
        done = [item for ready, item in self.pending if ready <= self.time]
        self.pending = [p for p in self.pending if p[0] > self.time]
        return done

    def walk(self, vx, vy, turn):
        self.command = (vx, vy, turn)
        if self.duck.policy == "walk":
            self.duck.set_velocity(np.clip((vx, vy, turn), (-.3, -.3, -1.), (.3, .3, 1.)))

    def look(self, yaw, pitch):
        self.duck.head_offset[:] = 0., -pitch, yaw, 0.

    def sit(self):
        self.walk(0., 0., 0.)
        self.look(0., 0.)
        self.duck.velocity[:] = 0.
        self.duck.use("sit")
        self.duck.sitting, self.settled, self.moved_at = True, False, self.time

    def stand(self):
        self.duck.sitting, self.settled, self.moved_at = False, False, self.time

    @property
    def volts(self):
        charging = self.connected_ticks > 5
        return round(self.base_volts + self.rise * charging + self.rng.normal(0, self.errors.volts_noise), 2)

    @property
    def fallen(self):
        return self.duck.tilt > math.radians(60)

    def log(self, event, **values):
        values = {k: np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v for k, v in values.items()}
        self.events.append(dict(event=event, time=round(self.time, 2), true=np.round(self.duck.pose, 4).tolist(), **values))


def random_start(rng):
    """0.4 to 1 m from the dock, up to 45 degrees off its axis, facing anywhere."""
    distance, angle = rng.uniform(.4, 1.), rng.uniform(-math.pi / 4, math.pi / 4)
    return distance * math.cos(angle), distance * math.sin(angle), rng.uniform(-math.pi, math.pi)
