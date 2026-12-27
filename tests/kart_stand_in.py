"""A stand-in for the robot's software with the duck in a kart, to test the go-kart program without a robot.

It serves the same sockets as the soccer stand-in, with real-time images through the real lens distortion.
"""

import json
import math

import numpy as np

from mjlab_microduck.wonderduck.kart.driver import DriverCfg, HALF_TRACK
from mjlab_microduck.wonderduck.kart.track import LANE_GAP, track
from soccer_stand_in import FLOOR, HEIGHT, LENS, OPTICAL, RAYS, ROTATE, StandIn, WALL, WIDTH, turn

GREEN, BLUE = (8, 158, 64), (20, 80, 220)
CELL, HALF = .006, 2.6             # the floor as a picture, m per pixel and half its size


def paint_floor(circuit):
    size = int(2 * HALF / CELL)
    floor = np.empty((size, size, 3), dtype=np.uint8)
    floor[:] = FLOOR
    offsets = np.stack(np.meshgrid(np.arange(-2, 3), np.arange(-2, 3)), axis=-1).reshape(-1, 2)
    offsets = offsets[np.linalg.norm(offsets, axis=1) < 2.3]
    for line, colour in ((circuit, GREEN), (circuit.beside(LANE_GAP), BLUE)):
        points = np.array([line.at(s)[:2] for s in np.arange(0., line.length, CELL / 2)])
        cells = ((points + HALF) / CELL).astype(int)
        for offset in offsets:
            floor[cells[:, 0] + offset[0], cells[:, 1] + offset[1]] = colour
    return floor


class KartWorld:
    """A kart that turns exactly as its pedals say, with a short delay."""

    ball, posts = (0., 0.), ()

    def __init__(self):
        self.track = track()
        self.floor = paint_floor(self.track)
        self.pose = np.array(self.track.at(0.))
        self.wheels, self.pedals, self.head, self.seated = np.zeros(2), np.zeros(2), 0., False
        self.travelled, self.last, self.offset, self.fallen, self.rate, self.tilt = 0., 0., 0., False, 0., 0.

    def step(self, _command, head):
        cfg = DriverCfg()
        goal = np.interp(self.pedals if self.seated else (0., 0.), cfg.pedal, cfg.speed)
        self.wheels += (goal - self.wheels) * .02 / .2
        speed, self.rate = self.wheels.mean(), (self.wheels[1] - self.wheels[0]) / 2 / HALF_TRACK / cfg.spread
        self.pose += np.array([speed * math.cos(self.pose[2]), speed * math.sin(self.pose[2]), self.rate]) * .02
        self.head += float(np.clip(head[1] - self.head, -.08, .08))
        along, self.offset = self.track.locate(self.pose[:2])
        self.travelled += (along - self.last + self.track.length / 2) % self.track.length - self.track.length / 2
        self.last = along

    def trunk(self):
        return turn("z", self.pose[2]) @ turn("y", self.tilt), np.array([*self.pose[:2], .0915])

    def camera(self):
        return turn("z", self.head) @ turn("y", .28) @ OPTICAL, np.array([.058, 0., .135])


def draw_track(rotation, position, world, noise):
    directions = RAYS[::2, ::2] @ rotation.T
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = np.where(directions[..., 2] < 0, -position[2] / directions[..., 2], 99.)
    hit = position[:2] + np.minimum(distance, 99.)[..., None] * directions[..., :2]
    cells = np.floor((hit + HALF) / CELL).astype(int)
    on_floor = ((cells >= 0) & (cells < len(world.floor))).all(axis=-1)
    colour = np.empty((*on_floor.shape, 3), dtype=np.float32)
    colour[:] = WALL
    colour[on_floor] = world.floor[tuple(cells[on_floor].T)]
    colour += noise.normal(0, 5, colour.shape)
    red, green, blue = np.moveaxis(np.clip(colour, 0, 255), -1, 0)
    image = np.empty((HEIGHT, WIDTH // 2, 4), dtype=np.uint8)
    image[..., 0] = np.repeat(128 - .148 * red - .291 * green + .439 * blue, 2, axis=0)
    image[..., 2] = np.repeat(128 + .439 * red - .368 * green - .071 * blue, 2, axis=0)
    image[..., 1] = image[..., 3] = np.repeat(16 + .257 * red + .504 * green + .098 * blue, 2, axis=0)
    return image.tobytes()


class KartStandIn(StandIn):
    def __init__(self, folder, world):
        self.slot = None
        super().__init__(folder, world)

    def _snapshot(self):
        snapshot = super()._snapshot()
        snapshot["state"]["imu"]["gyro"] = [0., 0., float(self.world.rate)]
        snapshot["state"]["policy"] = "sit" if self.world.seated else "walk"
        return snapshot

    def _drop_lease(self):
        super()._drop_lease()
        self.world.pedals = np.zeros(2)

    def _other(self, link, method, params):
        if method == "robot.pose":
            assert set(params) == {"z", "roll", "pitch", "active"}
            with self.lock:
                if self.owner is link:
                    self.world.pedals = np.array([params["roll"], params["pitch"]]) * params["active"]
            return None
        if method == "robot.do":
            assert params == {"skill": "sit_toggle"} and self.owner is link
            self.world.seated = not self.world.seated
            return dict(accepted=True, reason=None)
        if method == "robot.loadPolicy":
            assert params["slot"] == "sitstand"
            self.slot = params.get("path")
            return dict(accepted=True, reason=None)
        if method == "robot.policies":
            return dict(mode="wonderduck", enabled=True, slots=[dict(
                slot="sitstand", path=self.slot or "/opt/robot/sitstand.onnx", origin="local",
                overridden=self.slot is not None, error=None)])
        raise ValueError(method)

    def _media(self, link, reader):
        for line in reader:
            message = json.loads(line)
            if message["method"] == "media.video":
                self._reply(link, message["id"], dict(width=WIDTH, height=HEIGHT, rotate=ROTATE, intrinsics=LENS))
                continue
            if not self.camera_works:
                raise OSError("no frame")
            view = self.snapshot
            image = draw_track(view["rotation"], view["position"], self.world, self.noise)
            self._reply(link, message["id"], dict(width=WIDTH, height=HEIGHT, format="UYVY", bytes=len(image),
                                                  rotate=ROTATE, captured_at_unix_us=int(view["time"] * 1e6)))
            link.sendall(image)
