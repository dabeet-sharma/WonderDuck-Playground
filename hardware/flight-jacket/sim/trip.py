"""One whole trip with the flight jacket: the duck finds the rig, backs in, sits down, is locked in, flies, lands, is
unlocked, stands up and walks away.

Getting in is the WonderDock's routine with one change: the duck does not sit down when it is badly lined up.
The flight follows a fixed plan from the rig's own flight computer; the duck does not steer yet.
"""

import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "wonderdock/routine"))

from routine import Failed, Routine, Settings     # noqa: E402
from sim_robot import CAMERA_AXES, SimRobot       # noqa: E402

from flight import Flight, wrap                   # noqa: E402
from rig_physics import FANS, FLOOR_FRONT         # noqa: E402


SIT_DEEPER = .008       # the lock needs the tail right at the back of the throat, so the duck aims this much deeper


class GetIn(Routine):
    """The docking routine, for a seat whose side walls the duck must not sit on."""

    def sit_in(self):
        s = self.settings
        error = np.array([s.sit_x + self.aim[0], s.sit_y + self.aim[1], s.sit_heading]) - self.standing_pose()
        if abs(error[0]) > .02 or abs(error[1]) > .02 or abs(wrap(error[2])) > math.radians(12.):
            self.robot.log("not_sitting", error=error)
            return False
        return super().sit_in()

    def step_out(self):
        if self.robot.duck.sitting:
            return super().step_out()
        self.robot.walk(.12, 0., 0.)
        self.wait(1.6)
        self.halt()


class RigRobot(SimRobot):
    """The simulated robot, with the tag on the rig's own sign: when the duck nudges the rig, the tag moves with it.
    SimRobot draws the tag at a fixed place in the room, which is right for a dock that stands against a wall."""

    def sightings(self):
        e, duck = self.errors, self.duck
        rig = duck.data.xmat[duck.rig].reshape(3, 3)
        body = rig.T @ duck.data.xmat[self.camera_body].reshape(3, 3) @ self.mount
        position = rig.T @ (duck.data.xpos[self.camera_body] - duck.data.xpos[duck.rig])
        axes = body @ CAMERA_AXES
        turned = 0. if self.last_camera is None else math.acos(np.clip(axes[:, 2] @ self.last_camera, -1, 1))
        self.last_camera = axes[:, 2].copy()
        if self.time >= self.next_frame:
            self.next_frame = self.time + e.frame_period
            if self.rng.random() > e.dropped:
                blur = turned / .02 * .008 * self.finder.camera.fx     # 8 ms exposure
                gray = self.picture.draw(axes, position, blur)
                if gray is not None:
                    trunk = self.tilt @ rig.T @ duck.data.xmat[duck.trunk].reshape(3, 3)
                    head = duck.adapter.encoder_positions()[self.head_joints]
                    found = self.finder.find(gray, trunk, head)
                    if found is not None:
                        ready = self.time + self.rng.uniform(*e.latency)
                        self.pending.append((ready, (self.time, found, self.odometry.copy())))
        done = [item for ready, item in self.pending if ready <= self.time]
        self.pending = [p for p in self.pending if p[0] > self.time]
        return done


def trip(duck, seed, *, watch=None, height=.8, failed_fan=None, tether=None):
    """Returns what happened. `stage` is the last stage begun; `outcome` is "whole trip" or why it ended early."""
    duck.watch = watch
    robot = RigRobot(duck, seed)
    routine = GetIn(robot, Settings(turn_x=.27, sit_x=Settings.sit_x - SIT_DEEPER))
    result = dict(seed=seed, stage="get in")
    try:
        result["attempts"] = routine.dock()
        result["seated_after_s"] = round(robot.time, 1)

        result["stage"] = "lock"
        result["loop_off_mm"] = (duck.loop_error * 1000).round(1).tolist()
        duck.lock(True)
        routine.wait(1.5)
        if not duck.locked:
            duck.lock(False)
            routine.wait(1.)
            raise Failed("the pin did not go through")

        result["stage"] = "fly"
        robot.look(0., 0.)
        flight = duck.flight = Flight(duck.model, duck.data, duck.rig, duck.mass, duck.balance_point()[0], FANS,
                                      seed + 77, height=height, failed_fan=failed_fan, tether=tether)
        worst_slip = 0.
        while not flight.done and flight.time() < flight.seconds + 7:
            robot.tick()                              # the duck may fall over with the rig here, so no fall check
            worst_slip = max(worst_slip, float(np.abs(duck.loop_error[[0, 2]]).max()))
        duck.flight = None
        duck.data.xfrc_applied[duck.rig] = 0.
        result["flight"] = flight.summary()
        result["loop_slip_mm"] = round(worst_slip * 1000, 1)
        result["locked_after_flight"] = duck.locked
        if "tipped_at" in flight.log or not flight.done or not duck.rig_upright or flight.log["height"] < .75 * height:
            raise Failed("the flight went wrong")
        if not duck.locked:
            raise Failed("the lock let go in flight")
        routine.wait(1.)

        result["stage"] = "unlock"
        duck.lock(False)
        routine.wait(1.2)
        if not duck.pin_out:
            raise Failed("the pin did not come out")

        result["stage"] = "get out"
        robot.stand()
        routine.wait_settled()
        routine.wait(.5)
        robot.walk(.12, 0., 0.)
        routine.wait(4.)
        routine.halt(1.5)
        position, _ = duck.in_rig()
        result["ended_mm_from_seat"] = (position * 1000).round().tolist()
        if position[0] < FLOOR_FRONT + .05:
            raise Failed("the duck did not get clear of the rig")
        if duck.tilt > .3:
            raise Failed("the duck is not standing")
        result["stage"], result["outcome"] = "done", "whole trip"
    except Failed as failure:
        result["outcome"] = str(failure)
    result.update(seconds=round(robot.time, 1), rig_upright=duck.rig_upright, duck_upright=bool(duck.tilt < .5))
    return result
