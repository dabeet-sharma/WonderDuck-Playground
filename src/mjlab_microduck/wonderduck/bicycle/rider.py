"""Ride the bicycle: pedal with the legs, balance by steering with the head.

Nothing here is trained. Pedalling is geometry: the leg joints say where the
cranks are, and the feet are sent to a point a little further round. Balancing
is what a cyclist does: steer toward the side the bicycle is falling to.

A ride starts and ends standing still on the side wheels with the pedals level,
so that a person can strap the feet in and out. The feet only push once both are
on the pedals. Before that, and after the straps come off, the legs move slowly
to where level pedals are and wait there.

The rider only uses what the robot measures, laid out as the 61 values that
Hiwonder's software gives every policy: gyro (3), gravity (3), joint positions
(14, relative to the home pose), joint speeds (14), last action (14), requested
velocity (3), and 10 values it ignores.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .model import CRANK, HEAD_ANGLE, HIP, JOINTS, PEDAL, REAR_HUB, SHIN, THIGH, WHEELBASE, WHEEL_RADIUS

INDEX = {name: i for i, name in enumerate(JOINTS)}
LEG = ("hip_pitch", "knee", "ankle")
LEFT = [INDEX[f"left_{name}"] for name in LEG]
RIGHT = [INDEX[f"right_{name}"] for name in LEG]
YAW = INDEX["head_yaw"]
FOOT_PITCH = 0.0
CONTROL_DT = 0.02
LEARNING = 0.25             # m/s above which it learns how crooked its sensor or load is
STOPPED = 0.35              # m/s below which it holds the pedals instead of braking
TIPPED = math.cos(math.radians(40.0))
HUB_ERROR, ARM_ERROR = 0.006, 0.006  # metres by which feet may miss the pedals' circle
REACHABLE = 0.35            # radians by which those legs' targets may lead the joints
CREEP = 0.012               # radians per step for legs that are not on the pedals
SETTLING = 0.08             # radians per step while standing
MAX_SPEED, MAX_TURN = 0.6, 0.8  # m/s and rad/s; faster requests are cut to these
TURN_LIMIT = 1.0            # rad/s, with the correction for the heading


@dataclass(frozen=True)
class Gains:
    lean: float = 9.5          # steering per radian of lean
    lean_rate: float = 2.5     # steering per rad/s of lean
    turn: float = 0.2          # extra lean, as a share of the lean for the missing turning rate
    delay: float = 0.055       # seconds between measuring the cranks and the legs reacting
    effort: float = 0.09       # push per rad/s of wanted pedalling speed
    pace: float = 0.37         # extra push per rad/s of missing pedalling speed
    max_effort: float = 2.2    # crank lengths; more would push harder than the printed cranks were checked for
    max_steer: float = 0.6
    lead: float = 0.5          # extra aim, per radian that the head is behind, for the soft neck servo
    hold: float = 2.0          # how hard a standing duck pulls the pedals level
    max_hold: float = 1.5      # and the furthest it aims for that, in crank lengths
    settle: float = 0.3        # and how much it resists turning pedals then, per rad/s
    pull_away: float = 0.25    # most speed asked for beyond the present one, in m/s
    slow_down: float = 0.1     # most speed that it takes off at once when stopping, in m/s
    trim: float = 1.2          # how fast it learns that its sensor or load is crooked, per second
    max_trim: float = 0.1      # radians of lean that it corrects for that
    heading: float = 2.0       # turning asked for per radian of heading error
    max_heading: float = 3.0   # radians of heading error that it remembers


def turn_plane(angle, vector):
    """Rotate an (x, z) vector by ``angle`` about y."""
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([vector[..., 0] * c + vector[..., 1] * s, -vector[..., 0] * s + vector[..., 1] * c], -1)


def pedal_position(leg):
    """Pedal axle for left-leg (hip, knee, ankle) angles."""
    hip, knee, ankle = leg
    return (HIP + turn_plane(hip, THIGH) + turn_plane(hip - knee, SHIN)
            + turn_plane(hip - knee + ankle, PEDAL))


def leg_angles(point, pitch=FOOT_PITCH):
    """Left-leg angles that put the pedal axle at ``point`` with the foot at ``pitch``."""
    reach = np.asarray(point) - HIP - turn_plane(pitch, PEDAL)
    a, b = np.hypot(*THIGH), np.hypot(*SHIN)
    bend = np.arccos(np.clip((reach @ reach - a * a - b * b) / (2 * a * b), -1.0, 1.0))
    thigh = np.arctan2(reach[1], reach[0]) - np.arctan2(b * np.sin(bend), a + b * np.cos(bend))
    wrap = lambda angle: (angle + np.pi) % (2 * np.pi) - np.pi
    hip = wrap(math.atan2(THIGH[1], THIGH[0]) - thigh)
    shin = wrap(-np.pi / 2 - thigh - bend)
    knee = wrap(hip - shin)
    return np.array([hip, knee, pitch - hip + knee])


def crank_targets(phase, effort=0.0):
    """Joint angles of both legs with the left pedal at ``phase`` (0 up, growing forward)."""
    ahead = effort * np.array([np.cos(phase), -np.sin(phase)])
    arm = CRANK * (np.array([np.sin(phase), np.cos(phase)]) + ahead)
    return leg_angles(np.array(REAR_HUB) + arm), leg_angles(np.array(REAR_HUB) - arm)


def crank_phase(joints):
    arm = pedal_position(joints[LEFT]) - pedal_position(-joints[RIGHT])
    return math.atan2(arm[0], arm[1])


def pose(phase, steer=0.0, effort=0.0):
    """All 14 joint angles of a duck on the bicycle.

    ``effort`` aims the feet beyond their circle, in the direction of travel, by
    that many crank lengths. The servos are soft springs, so aiming further
    pushes harder.
    """
    target = np.zeros(14)
    left, right = crank_targets(phase, effort)
    target[LEFT], target[RIGHT] = left, -right
    target[YAW] = steer
    return target


def on_pedals(joints):
    """Whether both feet are where the pedals can be."""
    left, right = pedal_position(joints[LEFT]), pedal_position(-joints[RIGHT])
    middle, arm = (left + right) / 2 - REAR_HUB, np.hypot(*(left - right)) / 2
    return bool(np.hypot(*middle) < HUB_ERROR and abs(arm - CRANK) < ARM_ERROR)


def nearest_level(phase):
    """The closest crank angle with both pedals at the same height."""
    return math.copysign(math.pi / 2, math.sin(phase))


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def hold_heading(heading, turn, yaw_rate, speed, gains, step=CONTROL_DT):
    """Return the turn to ask for, and the new heading error.

    ``heading`` is how far the bicycle has turned beyond what was asked, in
    radians, counted from the gyro. Steering against it keeps a straight line
    straight and makes a turn as sharp as requested, even when the tilt sensor
    is a little off.
    """
    if speed <= 0.0:
        return turn, 0.0  # standing still: forget the old line
    heading = float(np.clip(heading + (yaw_rate - turn) * step, -gains.max_heading, gains.max_heading))
    return float(np.clip(turn - gains.heading * heading, -TURN_LIMIT, TURN_LIMIT)), heading


class Rider:
    """Give it the requested speed and turn. Zero speed brakes and then stands still."""

    def __init__(self, home, gains=Gains()):
        self.home, self.gains = np.asarray(home, float), gains
        self.heading = self.trim = 0.0

    def reset(self):
        self.heading = self.trim = 0.0

    def act(self, observation):
        """Return 14 actions: target joint angles relative to the home pose."""
        g = self.gains
        obs = np.asarray(observation, float).reshape(-1)
        gyro, gravity = obs[:3], obs[3:6]
        joints, speeds = obs[6:20] + self.home, obs[20:34]
        speed = float(np.clip(obs[48], 0.0, MAX_SPEED))
        turn = float(np.clip(obs[50], -MAX_TURN, MAX_TURN))
        turn, self.heading = hold_heading(self.heading, turn, gyro[2], speed, g)

        phase = crank_phase(joints)
        if not on_pedals(joints):
            # Never kick at a person's hands: creep from where the legs are to level pedals.
            last = np.clip(obs[34:48] + self.home, joints - REACHABLE, joints + REACHABLE)
            return last + np.clip(pose(nearest_level(phase)) - last, -CREEP, CREEP) - self.home
        if -gravity[2] < TIPPED:
            return pose(phase) - self.home  # fallen over: stop pushing and steering

        cadence = wrap(crank_phase(joints + 0.005 * speeds) - crank_phase(joints - 0.005 * speeds)) / 0.01
        rolling = cadence * WHEEL_RADIUS
        if speed <= 0.0 and abs(rolling) < STOPPED:
            # Go on toward the level that the last step aimed for, or it may dither where both are as far.
            level = nearest_level(crank_phase(obs[34:48] + self.home))
            effort = float(np.clip(g.hold * wrap(level - phase) - g.settle * cadence, -g.max_hold, g.max_hold))
            last = obs[34:48] + self.home
            return last + np.clip(pose(phase, 0.0, effort) - last, -SETTLING, SETTLING) - self.home

        wanted = min(max(speed, rolling - g.slow_down), max(rolling, 0.0) + g.pull_away) / WHEEL_RADIUS
        effort = float(np.clip(g.effort * wanted + g.pace * (wanted - cadence), -g.max_effort, g.max_effort))

        lean = math.atan2(-gravity[1], -gravity[2])  # positive: falling to the right
        pace = max(abs(rolling), 0.25)
        # A steady turn needs a lean toward the inside and a matching steering angle.
        missing = float(np.clip(turn - gyro[2], -1.5, 1.5))
        if rolling > LEARNING:
            # In a steady ride the lean balances the turn. Whatever is left over is a crooked sensor or load.
            crooked = lean + rolling * gyro[2] / 9.81
            self.trim += g.trim * CONTROL_DT * (float(np.clip(crooked, -g.max_trim, g.max_trim)) - self.trim)
        lean_goal = self.trim - pace * (turn + g.turn * missing) / 9.81
        ahead = turn * WHEELBASE / (pace * math.sin(HEAD_ANGLE))
        scale = (0.5 / pace) ** 2  # steering is weaker at low speed
        steer = ahead - scale * (g.lean * (lean - lean_goal) + g.lean_rate * gyro[0])
        steer = float(np.clip(steer, -g.max_steer, g.max_steer))
        if speed <= 0.0:  # coming to rest: the side wheels take over from the steering
            steer *= float(np.clip((abs(rolling) - STOPPED) / 0.15, 0.0, 1.0))
        steer += g.lead * (steer - joints[YAW])
        return pose(phase + g.delay * cadence, steer, effort) - self.home
