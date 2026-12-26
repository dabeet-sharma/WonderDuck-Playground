"""A stand-in for the robot's software, to test the soccer program without a robot.

It serves the same two sockets as the real one, in real time: state and steering
on one, camera images on the other. The images are ray traced from the simulated
camera with the real lens distortion and quarter-turn mount.

    python tests/soccer_stand_in.py --seed 5000

plays one attempt with the physical simulation and the released walking policy.
"""

import json
import math
from pathlib import Path
import socket
import threading
import time

import numpy as np

# The calibration Hiwonder ships for this camera, at half the image size.
LENS = dict(fx=530.9, fy=531.1, cx=298.4, cy=237.3,
            distortion=[-.34695, .14616, -.00074492, -.0022167, -.016437])
WIDTH, HEIGHT, ROTATE = 640, 480, 90
BALL_RADIUS, POST_RADIUS, POST_HEIGHT = .035, .025, .25
ORANGE, BLUE, FLOOR, WALL = (255, 110, 20), (20, 80, 220), (140, 125, 105), (200, 200, 195)


def distort(x, y):
    k1, k2, p1, p2, k3 = LENS["distortion"]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    return (x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
            y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)


def pixel_rays():
    """Upright camera direction of every raw pixel, found by inverting ``distort`` by Newton steps."""
    column, row = np.meshgrid(np.arange(WIDTH, dtype=float), np.arange(HEIGHT, dtype=float))
    seen = np.stack([(column - LENS["cx"]) / LENS["fx"], (row - LENS["cy"]) / LENS["fy"]])
    guess, h = seen.copy(), 1e-5
    for _ in range(8):
        value = np.stack(distort(*guess))
        dx = (np.stack(distort(guess[0] + h, guess[1])) - value) / h
        dy = (np.stack(distort(guess[0], guess[1] + h)) - value) / h
        error, det = value - seen, dx[0] * dy[1] - dy[0] * dx[1]
        guess -= np.stack([dy[1] * error[0] - dy[0] * error[1],
                           dx[0] * error[1] - dx[1] * error[0]]) / det
    # The upright image is the raw one turned a quarter clockwise:
    # raw right is upright down, raw down is upright left.
    return np.stack([-guess[1], guess[0], np.ones_like(column)], axis=-1)


RAYS = pixel_rays()


def draw(rotation, position, ball, posts, noise=None):
    """Raw UYVY image from a camera pose in world axes. Posts are cylinders on the floor."""
    directions = RAYS @ rotation.T
    nearest = np.full(directions.shape[:2], np.inf)
    colour = np.empty((*nearest.shape, 3))
    colour[:] = WALL
    dz = directions[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        floor = np.where(dz < 0, -position[2] / dz, np.inf)
        colour[np.isfinite(floor)] = FLOOR
        nearest = np.minimum(nearest, floor)
        to_camera = position - np.array([*ball, BALL_RADIUS])
        a = (directions ** 2).sum(-1)
        b = directions @ to_camera
        c = to_camera @ to_camera - BALL_RADIUS ** 2
        root = b * b - a * c
        hit = np.where(root > 0, (-b - np.sqrt(np.maximum(root, 0))) / a, np.inf)
        hit[hit <= 0] = np.inf
        closer = hit < nearest
        normal = (position[2] + hit * dz - BALL_RADIUS) / BALL_RADIUS
        shade = .75 + .25 * np.where(closer, normal, 0.)  # Darker underneath.
        colour[closer] = np.array(ORANGE) * shade[closer][:, None]
        nearest = np.minimum(nearest, hit)
        for post in posts:
            offset = position[:2] - np.asarray(post)
            a = (directions[..., :2] ** 2).sum(-1)
            b = directions[..., :2] @ offset
            root = b * b - a * (offset @ offset - POST_RADIUS ** 2)
            hit = np.where(root > 0, (-b - np.sqrt(np.maximum(root, 0))) / a, np.inf)
            z = position[2] + hit * dz
            closer = (hit > 0) & (hit < nearest) & (z >= 0) & (z <= POST_HEIGHT)
            colour[closer] = BLUE
            nearest = np.where(closer, hit, nearest)
    if noise is not None:
        colour = colour + noise.normal(0, 6, colour.shape)
    red, green, blue = np.moveaxis(np.clip(colour, 0, 255), -1, 0)
    y = 16 + .257 * red + .504 * green + .098 * blue
    u = 128 - .148 * red - .291 * green + .439 * blue
    v = 128 + .439 * red - .368 * green - .071 * blue
    image = np.empty((HEIGHT, WIDTH // 2, 4), dtype=np.uint8)
    image[..., 0], image[..., 2] = u[:, ::2], v[:, ::2]
    image[..., 1], image[..., 3] = y[:, ::2], y[:, 1::2]
    return image.tobytes()


def quaternion(rotation):
    w = math.sqrt(max(1 + np.trace(rotation), 1e-12)) / 2
    if w > 1e-3:
        return [w, (rotation[2, 1] - rotation[1, 2]) / (4 * w),
                (rotation[0, 2] - rotation[2, 0]) / (4 * w),
                (rotation[1, 0] - rotation[0, 1]) / (4 * w)]
    values, vectors = np.linalg.eigh(rotation)  # Half a turn: the axis is the fixed vector.
    return [0., *vectors[:, np.argmax(values)]]


def turn(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array({"y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
                     "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis])


OPTICAL = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])  # Camera axes in head axes.


class KinematicWorld:
    """A duck that follows every command exactly and pushes the ball ahead of it."""

    def __init__(self, pose=(0., 0., 0.), ball=(.45, .05), posts=((1.1, -.25), (1.1, .25))):
        self.pose, self.ball = np.array(pose, dtype=float), np.array(ball, dtype=float)
        self.posts = posts
        self.head = np.zeros(2)
        self.fallen = False

    def step(self, command, head):
        vx, vy, rate = command
        c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
        self.pose += np.array([c * vx - s * vy, s * vx + c * vy, rate]) * .02
        self.head += np.clip(np.asarray(head) - self.head, -.06, .06)
        offset = self.ball - self.pose[:2]
        distance = np.linalg.norm(offset)
        if distance < .1:
            self.ball = self.pose[:2] + offset / distance * .1

    def trunk(self):
        # Leaning a little, as a walking duck does.
        return turn("z", self.pose[2]) @ turn("y", .05), np.array([*self.pose[:2], .12])

    def camera(self):
        """Camera in the trunk frame."""
        return turn("z", self.head[1]) @ turn("y", self.head[0]) @ OPTICAL, np.array([.08, 0., .12])


class WalkerWorld:
    """The physical simulation with the released walking policy."""

    def __init__(self, seed):
        from mjlab_microduck.wonderduck.soccer.arena import POSTS, SoccerSimulation, random_start

        self.sim = SoccerSimulation()
        robot, yaw, ball = random_start(np.random.default_rng(seed))
        self.sim.place(robot, yaw, ball)
        self.posts = POSTS

    @property
    def ball(self):
        return self.sim.ball_xy

    @property
    def fallen(self):
        return self.sim.fallen

    def step(self, command, head):
        self.sim.set_velocity(np.asarray(command))
        self.sim.head_offset[1:3] = head
        self.sim.step()

    def trunk(self):
        data = self.sim.data
        return data.xmat[self.sim.trunk].reshape(3, 3).copy(), data.xpos[self.sim.trunk].copy()

    def camera(self):
        data, (trunk, origin) = self.sim.data, self.trunk()
        rotation = data.xmat[self.sim.camera_body].reshape(3, 3)
        return (trunk.T @ rotation @ OPTICAL,
                trunk.T @ (data.xpos[self.sim.camera_body] - origin))


class StandIn:
    """Serve a world on two Unix sockets, with the real lease and stale-command rules."""

    def __init__(self, folder, world):
        self.world = world
        self.robot_path, self.media_path = Path(folder) / "robotd.sock", Path(folder) / "media.sock"
        self.lock = threading.RLock()
        self.running = True
        self.command, self.head, self.command_time = np.zeros(3), np.zeros(2), -math.inf
        self.owner, self.deadline = None, 0.
        self.camera_works = True
        self.policy = "walk"
        self.log = []              # (time, velocity that reached the legs, lease held)
        self.world.step(np.zeros(3), np.zeros(2))
        self.snapshot = self._snapshot()
        self.noise = np.random.default_rng(0)
        self.listeners = [self._listen(self.robot_path, self._robot),
                          self._listen(self.media_path, self._media)]
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _listen(self, path, serve):
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(path))
        listener.listen()

        def accept():
            while self.running:
                try:
                    link, _ = listener.accept()
                except OSError:
                    return
                threading.Thread(target=self._serve, args=(serve, link), daemon=True).start()

        threading.Thread(target=accept, daemon=True).start()
        return listener

    def _serve(self, serve, link):
        try:
            serve(link, link.makefile("rb"))
        except (OSError, ValueError):
            pass
        finally:
            with self.lock:
                if self.owner is link:
                    self._drop_lease()
            link.close()

    def _drop_lease(self):
        self.owner, self.command = None, np.zeros(3)

    def _snapshot(self):
        rotation, origin = self.world.trunk()
        camera_rotation, camera_position = self.world.camera()
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        return dict(rotation=rotation @ camera_rotation, position=origin + rotation @ camera_position,
                    ball=np.array(self.world.ball), time=time.time(), state=dict(
                        t_ns=time.monotonic_ns(), policy=self.policy,
                        safety=dict(fallen=bool(self.world.fallen), limp=False),
                        odom=dict(position=origin.tolist(), yaw=yaw),
                        imu=dict(gyro=[0.] * 3, quat=quaternion(rotation)),
                        frames=dict(camera=dict(pos=camera_position.tolist(),
                                                quat=quaternion(camera_rotation)))))

    def _loop(self):
        due = time.monotonic()
        while self.running:
            now = time.monotonic()
            with self.lock:
                if self.owner is not None and now > self.deadline:
                    self._drop_lease()
                fresh = now - self.command_time < .5
                command = self.command if fresh else np.zeros(3)
                self.world.step(command, self.head)
                self.log.append((now, command.copy(), self.owner is not None))
                self.snapshot = self._snapshot()
            due += .02
            time.sleep(max(due - time.monotonic(), 0.))

    def stop_button(self):
        with self.lock:
            self._drop_lease()

    def _robot(self, link, reader):
        registered = False
        for line in reader:
            message = json.loads(line)
            method, params = message["method"], message.get("params")
            result = None
            if method == "robot.subscribe":
                threading.Thread(target=self._stream, args=(link,), daemon=True).start()
                result = {}
            elif method == "robot.humanControl":
                assert params["source"] == "web"
                action, reason = params["action"], None
                with self.lock:
                    if action == "register":
                        registered = True
                    elif not registered:
                        reason = "unregistered"
                    elif action == "acquire_if_free":
                        if self.owner not in (None, link):
                            reason = "busy"
                        else:
                            self.owner, self.deadline = link, time.monotonic() + .75
                    elif action == "refresh":
                        if self.owner is not link:
                            reason = "not_owner"
                        else:
                            self.deadline = time.monotonic() + .75
                    else:
                        raise ValueError(action)
                    result = dict(accepted=reason is None, reason=reason,
                                  owner="web" if self.owner else None)
            elif method in ("robot.move", "robot.head"):
                with self.lock:
                    if self.owner is link:
                        if method == "robot.move":
                            assert set(params) == {"vx", "vy", "vyaw"}
                            self.command = np.array([params["vx"], params["vy"], params["vyaw"]])
                            self.command_time = time.monotonic()
                        else:
                            assert set(params) == {"neck_pitch", "head_pitch", "head_yaw", "head_roll"}
                            self.head = np.array([params["head_pitch"], params["head_yaw"]])
            else:
                result = self._other(link, method, params)
            if "id" in message:
                self._reply(link, message["id"], result)

    def _other(self, link, method, params):
        """For stand-ins that serve more than this one."""
        raise ValueError(method)

    @staticmethod
    def _reply(link, number, result):
        link.sendall(json.dumps(dict(jsonrpc="2.0", id=number, result=result)).encode() + b"\n")

    def _stream(self, link):
        try:
            while self.running:
                link.sendall(json.dumps(dict(jsonrpc="2.0", method="robot.state",
                                             params=self.snapshot["state"])).encode() + b"\n")
                time.sleep(.02)
        except OSError:
            pass

    def _media(self, link, reader):
        for line in reader:
            message = json.loads(line)
            if message["method"] == "media.video":
                self._reply(link, message["id"], dict(width=WIDTH, height=HEIGHT, rotate=ROTATE,
                                                      intrinsics=LENS))
                continue
            assert message["method"] == "media.frame"
            if not self.camera_works:
                raise OSError("no frame")
            view = self.snapshot
            image = draw(view["rotation"], view["position"], view["ball"], self.world.posts, self.noise)
            self._reply(link, message["id"], dict(
                width=WIDTH, height=HEIGHT, format="UYVY", bytes=len(image), rotate=ROTATE,
                captured_at_unix_us=int(view["time"] * 1e6)))
            link.sendall(image)

    def close(self):
        self.running = False
        self.thread.join(timeout=2.)
        for listener in self.listeners:
            listener.close()


def main():
    import argparse
    import tempfile

    from mjlab_microduck.wonderduck.soccer import robot

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=5000)
    parser.add_argument("--seconds", type=float, default=60.)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        stand_in = StandIn(folder, WalkerWorld(args.seed))
        robot.main(["play", "--seconds", str(args.seconds), "--colours", f"{folder}/colours.json",
                    "--robot-socket", str(stand_in.robot_path),
                    "--media-socket", str(stand_in.media_path)])
        print("Ball really ended at", stand_in.world.ball.round(3), "with the goal line at 1.5")
        stand_in.close()


if __name__ == "__main__":
    main()
