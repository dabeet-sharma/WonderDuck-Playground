"""The routine's robot on the real WonderDuck, over Hiwonder's own local services (written against their API 63).

It reuses the connection, the control lease and the safety checks of the soccer program, so both folders go onto the
robot. If this program stops for any reason the lease runs out and the duck stops walking within a second.
It has been tested against a stand-in only, never on a robot.
"""

from collections import deque
import json
import math
import threading
import time
from types import SimpleNamespace

import numpy as np

from localize import Camera, TagFinder
from soccer.robot import MEDIA_SOCKET, ROBOT_SOCKET, Connection, Steering, Stop, check_robot, pose_of, rotation_matrix

HEAD = slice(5, 9)          # neck pitch, head pitch, head yaw, head roll among the state's joints
STATE_TIMEOUT = .3
PICTURE_PERIOD = .1


class WonderDuckRobot:
    def __init__(self, robot_socket=ROBOT_SOCKET, media_socket=MEDIA_SOCKET, move=False, log=None):
        self.states, self.found, self.pictures = deque(maxlen=150), deque(maxlen=20), 0
        self.error, self.closing, self.log_file = None, threading.Event(), log
        self.robot_socket, self.media_socket = robot_socket, media_socket
        self.command, self.head = (0., 0., 0.), (0., 0.)
        self.seat_wanted, self.moved_at, self._volts, self._volts_at = None, 0., math.nan, -math.inf
        self.steering = None
        self.state_link, self.calls = Connection(robot_socket), Connection(robot_socket)
        self.state_link.request("robot.subscribe", {"hz": 50})
        media = Connection(media_socket)
        try:
            self.finder = TagFinder(Camera.from_video(media.request("media.video")))
        finally:
            media.close()
        self.threads = [threading.Thread(target=self._guard, args=(work,), daemon=True)
                        for work in (self._read_states, self._read_pictures)]
        for thread in self.threads:
            thread.start()
        deadline = time.monotonic() + 5.
        while not (self.states and self.pictures):
            self._check()
            if time.monotonic() > deadline:
                self.close()
                raise Stop("no state from the robot" if not self.states else "no camera pictures")
            time.sleep(.02)
        if move:
            self.take_control()

    # -- reading
    def _guard(self, work):
        try:
            work()
        except Exception as error:      # raised again in tick(), which ends the routine
            if not self.closing.is_set():
                self.error = error

    def _read_states(self):
        while not self.closing.is_set():
            message = self.state_link.read()
            if message.get("method") == "robot.state":
                state = message["params"]
                if not state.get("t_ns") or not state.get("imu"):
                    raise ConnectionError("the robot's state has no clock or no IMU reading")
                self.states.append((state["t_ns"] * 1e-9, state))

    def _read_pictures(self):
        link, last = Connection(self.media_socket), None
        try:
            while not self.closing.is_set():
                started = time.monotonic()
                header, data = link.frame()
                taken = header["captured_at_unix_us"] * 1e-6 + time.monotonic() - time.time()
                if header["captured_at_unix_us"] != last and self.states:
                    last = header["captured_at_unix_us"]
                    gray = np.frombuffer(data, np.uint8)[1::2].reshape(header["height"], header["width"])   # UYVY's Y
                    at, state = min(list(self.states), key=lambda item: abs(item[0] - taken))
                    if abs(at - taken) < .06:
                        sighting = self.finder.find(gray, rotation_matrix(state["imu"]["quat"]), state["joints"][HEAD])
                        if sighting is not None:
                            self.found.append((taken, sighting, pose_of(state)))
                    self.pictures += 1
                self.closing.wait(max(PICTURE_PERIOD - (time.monotonic() - started), 0.))
        finally:
            link.close()

    def _check(self):
        if self.error:
            raise Stop(f"lost the robot: {self.error}")

    @property
    def state(self):
        return self.states[-1][1]

    @property
    def time(self):
        return time.monotonic()

    @property
    def odometry(self):
        return pose_of(self.state)

    def sightings(self):
        while self.found:
            yield self.found.popleft()

    @property
    def volts(self):
        now = time.monotonic()
        if now - self._volts_at > .2:
            battery = self.calls.request("robot.health").get("battery")
            self._volts, self._volts_at = battery["volts"] if battery else math.nan, now
        return self._volts

    @property
    def fallen(self):
        return bool(self.state["safety"]["fallen"] or self.state["safety"]["limp"])

    @property
    def sitting(self):
        return self.state["policy"] == "sit"

    @property
    def settled(self):
        """Whether the last sit() or stand() is over: the right policy drives and the legs are still."""
        if self.seat_wanted is None:
            return True
        policy = self.state["policy"]
        if time.monotonic() - self.moved_at < 1. or (policy != "sit" if self.seat_wanted else policy in ("sit", "rise")):
            return False
        now = self.states[-1][0]
        recent = [s["joints"] for t, s in list(self.states) if now - t < .3]
        return float(np.ptp(np.array(recent), axis=0).max()) < .03

    # -- moving
    def take_control(self):
        check_robot(self.state)
        self.steering = Steering(self.robot_socket)

    def give_back(self):
        """Hand control back. A seated duck stays seated."""
        if self.steering:
            self.steering.close()
            self.steering = None

    def tick(self):
        time.sleep(.02)
        self._check()
        if time.monotonic() - self.states[-1][0] > STATE_TIMEOUT:
            raise Stop("the robot's state stopped arriving")
        if self.steering:
            if not self.fallen:
                check_robot(self.state)
            yaw, pitch = self.head
            self.steering.send(SimpleNamespace(velocity=self.command, head_yaw=yaw, head_pitch=-pitch))   # its down is +

    def walk(self, vx, vy, turn):
        self.command = (float(vx), float(vy), float(turn))

    def look(self, yaw, pitch):
        self.head = (float(yaw), float(pitch))

    def _toggle_seat(self, sit):
        if self.steering is None:
            raise Stop("this program is not in control of the duck")
        self.walk(0., 0., 0.)
        self.look(0., 0.)
        for _ in range(100):            # it refuses while it still settles
            self.tick()
            if self.sitting == sit:
                break
            reply = self.steering.link.request("robot.do", {"skill": "sit_toggle"})
            if reply["accepted"]:
                break
        else:
            raise Stop(f"the duck did not {'sit down' if sit else 'stand up'}: {reply.get('reason')}")
        self.seat_wanted, self.moved_at = sit, time.monotonic()

    def sit(self):
        self._toggle_seat(True)

    def stand(self):
        self._toggle_seat(False)

    def log(self, event, **values):
        values = {k: np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v for k, v in values.items()}
        volts = None if math.isnan(self._volts) else round(self._volts, 2)
        line = json.dumps(dict(event=event, time=round(time.time(), 2), volts=volts, **values))
        print(line, flush=True)
        if self.log_file:
            with open(self.log_file, "a") as file:
                file.write(line + "\n")

    def close(self):
        self.give_back()
        self.closing.set()
        for link in (self.state_link, self.calls):
            try:
                link.socket.shutdown(2)      # wakes the reading thread
            except OSError:
                pass
        for thread in self.threads:
            thread.join(timeout=2.)
        self.state_link.close()
        self.calls.close()
