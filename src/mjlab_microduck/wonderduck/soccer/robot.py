"""Play soccer on the real WonderDuck. Runs on the robot itself.

    python3 -m soccer.robot watch          # Moves nothing. Prints what it sees.
    python3 -m soccer.robot learn-ball     # Learn the ball's colour from the camera.
    python3 -m soccer.robot learn-post     # Same for the goal posts.
    python3 -m soccer.robot play           # Plays until a goal, a miss or the time limit.

It talks to Hiwonder's own services over their local sockets: camera images come
from ``media.frame``, the robot's state from ``robot.state``, and steering goes
out as ``robot.move`` and ``robot.head``. Walking, balance and fall handling stay
with Hiwonder's software. If this program stops for any reason, the robot stops
walking within a second, because the control lease below runs out.

Needs only numpy; see experiments/soccer/README.md for setup and safety.
"""

import argparse
from collections import deque
from dataclasses import asdict
import json
import math
from pathlib import Path
import signal
import socket
import sys
import threading
import time

import numpy as np

from .planner import to_robot, wrap
from .player import GoalCfg, GoalTracker, SoccerPlayer
from .vision import CameraModel, Colour, Colours, SoccerVision, View, learn_colour

ROBOT_SOCKET = "/run/robotd.sock"
MEDIA_SOCKET = "/run/mediad/media.sock"
CONTROL_DT = .02
LEASE_REFRESH = .2                 # The robot drops the lease after .75 s without a refresh.
STATE_TIMEOUT = .3                 # Stop playing when the robot's state is older than this.
BLIND_PAUSE, BLIND_LIMIT = 1., 5.  # Stand still, then give up, without camera images.
IMAGE_PERIOD = 1 / 15


class Stop(Exception):
    """A reason to end the attempt."""


class Connection:
    """Newline-delimited JSON-RPC over a Unix socket. Use from one thread only."""

    def __init__(self, path, timeout=1.):
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.socket.settimeout(timeout)
        try:
            self.socket.connect(str(path))
        except OSError as error:
            raise ConnectionError(f"cannot reach {path}: {error}") from error
        self.reader = self.socket.makefile("rb")
        self.last_id = 0

    def _send(self, message):
        self.socket.sendall(json.dumps(dict(jsonrpc="2.0", **message)).encode() + b"\n")

    def notify(self, method, params):
        self._send(dict(method=method, params=params))

    def read(self):
        line = self.reader.readline()
        if not line:
            raise ConnectionError("the robot closed the connection")
        return json.loads(line)

    def request(self, method, params=None):
        self.last_id += 1
        self._send(dict(id=self.last_id, method=method, **({} if params is None else {"params": params})))
        while True:
            reply = self.read()
            if reply.get("id") == self.last_id:
                if reply.get("error"):
                    raise ConnectionError(f"{method}: {reply['error'].get('message')}")
                return reply["result"]

    def frame(self):
        """One raw camera image: (header, bytes)."""
        header = self.request("media.frame")
        width, height = header["width"], header["height"]
        if header["format"] != "UYVY" or header["bytes"] != width * height * 2:
            raise ConnectionError(f"unexpected camera format {header['format']}")
        image = self.reader.read(header["bytes"])
        if len(image) != header["bytes"]:
            raise ConnectionError("the camera image was cut short")
        return header, image

    def close(self):
        self.reader.close()
        self.socket.close()


def rotation_matrix(quaternion):
    w, x, y, z = np.asarray(quaternion, dtype=float) / np.linalg.norm(quaternion)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def pose_of(state):
    """Floor position and heading, in the frame the robot keeps since it was switched on."""
    odometry = state["odom"]
    return np.array([*odometry["position"][:2], odometry["yaw"]])


def view_of(state):
    """Where the camera is, from the robot's own state message."""
    trunk = rotation_matrix(state["imu"]["quat"])
    yaw = math.atan2(trunk[1, 0], trunk[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    level = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]]) @ trunk
    camera = state["frames"]["camera"]
    position = level @ np.asarray(camera["pos"], dtype=float)
    position[2] += state["odom"]["position"][2]
    return View(level @ rotation_matrix(camera["quat"]), position)


class Senses:
    """Two threads that keep the latest robot state and the latest sightings."""

    vision_type, view_of = SoccerVision, staticmethod(view_of)

    def __init__(self, robot_socket, media_socket, colours):
        self.states = deque(maxlen=100)  # (monotonic seconds, state)
        self.images = deque(maxlen=20)   # (monotonic seconds, ball or None, posts)
        self.image_time = -math.inf
        self.error = None
        self.closing = threading.Event()
        self.state_link = Connection(robot_socket)
        self.state_link.request("robot.subscribe", {"hz": 50})
        self.media_path = media_socket
        camera = Connection(media_socket)
        try:
            self.vision = self.vision_type(CameraModel.from_video(camera.request("media.video")), colours)
        finally:
            camera.close()
        self.threads = [threading.Thread(target=self._guard, args=(work,), daemon=True)
                        for work in (self._read_states, self._read_images)]
        for thread in self.threads:
            thread.start()

    def _guard(self, work):
        try:
            work()
        except Exception as error:  # Reported by the main loop, which then stops the robot.
            if not self.closing.is_set():
                self.error = error

    def _read_states(self):
        while not self.closing.is_set():
            message = self.state_link.read()
            if message.get("method") == "robot.state":
                state = message["params"]
                if not state.get("t_ns"):
                    raise ConnectionError("the robot's software is too old: its state has no clock")
                self.states.append((state["t_ns"] * 1e-9, state))

    def _read_images(self):
        link, last_stamp = None, None
        while not self.closing.is_set():
            started = time.monotonic()
            try:
                link = link or Connection(self.media_path)
                header, image = link.frame()
            except (ConnectionError, OSError):  # The camera may recover; the main loop watches.
                if link:
                    link.close()
                link = None
                self.closing.wait(.25)
                continue
            # Images carry wall-clock time, states the monotonic clock.
            taken = header["captured_at_unix_us"] * 1e-6 + time.monotonic() - time.time()
            if header["captured_at_unix_us"] != last_stamp and self.states:
                last_stamp = header["captured_at_unix_us"]
                state = min(list(self.states), key=lambda item: abs(item[0] - taken))[1]
                self.images.append((taken, *self.vision.find(image, self.view_of(state))))
                self.image_time = taken
            self.closing.wait(max(IMAGE_PERIOD - (time.monotonic() - started), 0.))
        if link:
            link.close()

    def check(self):
        if self.error:
            raise Stop(f"lost the robot: {self.error}")

    def state(self):
        self.check()
        return self.states[-1] if self.states else (-math.inf, None)

    def wait(self, seconds=5.):
        """Block until both state and images arrive."""
        deadline = time.monotonic() + seconds
        while not (self.states and self.image_time > 0):
            self.check()
            if time.monotonic() > deadline:
                raise Stop("no camera images" if self.states else "no state from the robot")
            time.sleep(.02)

    def take_images(self):
        while self.images:
            yield self.images.popleft()

    def close(self):
        self.closing.set()
        try:
            self.state_link.socket.shutdown(socket.SHUT_RDWR)  # Wakes the reading thread.
        except OSError:
            pass
        for thread in self.threads:
            thread.join(timeout=2.)
        self.state_link.close()


class Steering:
    """The robot's control lease. Only its holder can steer; anyone can stop the robot.

    The lease is asked for only when nobody else has it, and never asked for
    again, so pressing Stop in the robot's web page ends the attempt for good.
    """

    def __init__(self, robot_socket):
        self.link = Connection(robot_socket, timeout=.4)
        self._lease("register")
        self._lease("acquire_if_free")
        self.refreshed = time.monotonic()

    def _lease(self, action):
        reply = self.link.request("robot.humanControl", {"action": action, "source": "web"})
        if not reply["accepted"]:
            raise Stop(f"the robot refused control ({action}: {reply.get('reason')}, "
                       f"in use by {reply.get('owner') or 'nobody'})")

    def send(self, action):
        now = time.monotonic()
        if now - self.refreshed > LEASE_REFRESH:
            self._lease("refresh")
            self.refreshed = now
        vx, vy, yaw_rate = map(float, action.velocity)
        self.link.notify("robot.move", dict(vx=vx, vy=vy, vyaw=yaw_rate))
        self.link.notify("robot.head", dict(neck_pitch=0., head_pitch=float(action.head_pitch),
                                            head_yaw=float(action.head_yaw), head_roll=0.))

    def close(self):
        """Closing the connection gives the lease back, and the robot stops walking."""
        try:
            self.link.notify("robot.move", dict(vx=0., vy=0., vyaw=0.))
        except OSError:
            pass
        self.link.close()


def check_robot(state):
    if state["safety"]["fallen"] or state["safety"]["limp"]:
        raise Stop("the duck has fallen or gone limp")
    if state["policy"] == "held":
        raise Stop("the walking policy is off; stand the duck up first")


def describe(player, action, ball, posts):
    position = "not seen" if ball is None else f"{ball[0]:+.2f} {ball[1]:+.2f} m"
    goal = "unknown" if player.goal.posts is None else "{:+.2f} {:+.2f} m".format(
        *to_robot(player.goal.centre, player.pose))
    vx, vy, turn = action.velocity
    return (f"{action.mode:9} ball {position:15} goal {goal:15} posts in view {len(posts)}  "
            f"walk {vx:+.2f} {vy:+.2f} turn {turn:+.2f}")


def play(senses, steering=None, seconds=60., goal_width=.5, goal_ahead=None, max_distance=2.5,
         report=print):
    """Run one attempt and return why it ended. Without ``steering`` nothing moves."""
    player = SoccerPlayer(goal=GoalTracker(GoalCfg(width=goal_width)))
    senses.wait()
    start = pose_of(senses.state()[1])
    if goal_ahead is not None:
        c, s = math.cos(start[2]), math.sin(start[2])
        player.goal.place([start[:2] + goal_ahead * np.array([c, s]) + side * np.array([-s, c])
                           for side in (-goal_width / 2, goal_width / 2)])
    ball, posts, last_state, next_report = None, [], None, 0.
    began = time.monotonic()
    while True:
        now = time.monotonic()
        if now - began > seconds:
            return "out of time"
        state_time, state = senses.state()
        if now - state_time > STATE_TIMEOUT:
            raise Stop("the robot's state stopped arriving")
        if steering:
            check_robot(state)
        pose = pose_of(state)
        if np.linalg.norm(pose[:2] - start[:2]) > max_distance:
            raise Stop(f"walked more than {max_distance} m from the start")
        if state_time != last_state:
            player.add_pose(state_time, pose)
            last_state = state_time
        for taken, ball, posts in senses.take_images():
            if posts:
                player.add_posts(taken, posts)
            if ball is not None:
                player.add_ball(taken, ball)
        blind = now - senses.image_time
        if blind > BLIND_LIMIT:
            raise Stop("no camera images")
        action = player.act(now)
        if blind > BLIND_PAUSE:
            action.velocity[:] = 0.
        if steering:
            steering.send(action)
        if now >= next_report:
            report(describe(player, action, ball, posts))
            next_report = now + .5
        if player.result:
            return player.result
        time.sleep(max(CONTROL_DT - (time.monotonic() - now), 0.))


def load_colours(path):
    colours = Colours()
    if path.exists():
        for name, value in json.loads(path.read_text()).items():
            setattr(colours, name, Colour(**value))
    return colours


def teach(args, what):
    link = Connection(args.media_socket)
    try:
        vision = SoccerVision(CameraModel.from_video(link.request("media.video")))
        _, image = link.frame()
    finally:
        link.close()
    colours = load_colours(args.colours)
    learned = learn_colour(vision, image)
    setattr(colours, what, learned)
    args.colours.write_text(json.dumps(asdict(colours), indent=1) + "\n")
    difference = math.degrees(abs(wrap(math.atan2(colours.ball.v, colours.ball.u)
                                       - math.atan2(colours.post.v, colours.post.u))))
    print(f"Learned the colour of the {what}; saved in {args.colours}.")
    if difference < 45:
        print("Warning: the ball and the posts have similar colours. Use two that differ more.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("watch", "play", "learn-ball", "learn-post"))
    parser.add_argument("--seconds", type=float, default=60.)
    parser.add_argument("--goal-width", type=float, default=.5, help="metres between the posts")
    parser.add_argument("--goal-ahead", type=float, metavar="METRES",
                        help="the duck starts facing the goal from this far away, so it does not "
                             "have to look for it")
    parser.add_argument("--max-distance", type=float, default=2.5,
                        help="stop when this far from the start (metres)")
    parser.add_argument("--colours", type=Path, default=Path("soccer-colours.json"))
    parser.add_argument("--robot-socket", default=ROBOT_SOCKET)
    parser.add_argument("--media-socket", default=MEDIA_SOCKET)
    args = parser.parse_args(argv)

    def quit_(*_):
        raise Stop("stopped by you")

    signal.signal(signal.SIGINT, quit_)
    signal.signal(signal.SIGTERM, quit_)
    senses = steering = None
    try:
        if args.command.startswith("learn-"):
            return teach(args, args.command.removeprefix("learn-"))
        senses = Senses(args.robot_socket, args.media_socket, load_colours(args.colours))
        senses.wait()
        if args.command == "play":
            check_robot(senses.state()[1])
            steering = Steering(args.robot_socket)
        result = play(senses, steering, args.seconds, args.goal_width, args.goal_ahead,
                      args.max_distance)
        print({"goal": "Goal!", "wide": "Missed the goal."}.get(result, "Stopped: " + result))
    except (Stop, OSError, ValueError) as reason:
        print(f"Stopped: {reason}", file=sys.stderr)
        return 1
    finally:
        if steering:
            steering.close()
        if senses:
            senses.close()


if __name__ == "__main__":
    sys.exit(main())
