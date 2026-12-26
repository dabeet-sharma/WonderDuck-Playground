"""Ride the bicycle: pedal with the legs, balance by steering with the head.

Nothing here is trained. Pedalling is geometry: the leg joints say where the
cranks are, and the feet are sent to a point a little further round. Balancing
is what a cyclist does: steer toward the side the bicycle is falling to.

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
MAX_SPEED, MAX_TURN = 0.6, 0.5  # m/s and rad/s; faster requests are cut to these


@dataclass(frozen=True)
class Gains:
    lean: float = 9.5          # steering per radian of lean
    lean_rate: float = 2.2     # steering per rad/s of lean
    turn: float = 0.2          # extra lean, as a share of the lean for the missing turning rate
    delay: float = 0.055       # seconds between measuring the cranks and the legs reacting
    effort: float = 0.09       # push per rad/s of wanted pedalling speed
    pace: float = 0.37         # extra push per rad/s of missing pedalling speed
    max_effort: float = 3.0
    max_steer: float = 0.6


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


def crank_targets(phase):
    """Joint angles of both legs with the left pedal at ``phase`` (0 up, growing forward)."""
    arm = CRANK * np.array([np.sin(phase), np.cos(phase)])
    return leg_angles(np.array(REAR_HUB) + arm), leg_angles(np.array(REAR_HUB) - arm)


def crank_phase(joints):
    arm = pedal_position(joints[LEFT]) - pedal_position(-joints[RIGHT])
    return math.atan2(arm[0], arm[1])


def pose(phase, steer=0.0, effort=0.0):
    """All 14 joint angles of a duck on the bicycle.

    ``effort`` aims the feet beyond their circle, along the direction of travel.
    The servos are soft springs, so aiming further pushes harder.
    """
    target = np.zeros(14)
    left, right = crank_targets(phase)
    ahead, behind = crank_targets(phase + 0.05), crank_targets(phase - 0.05)
    left, right = (now + effort * (a - b) / 0.1 for now, a, b in zip((left, right), ahead, behind))
    target[LEFT], target[RIGHT] = left, -right
    target[YAW] = steer
    return target


class Rider:
    def __init__(self, home, gains=Gains()):
        self.home, self.gains = np.asarray(home, float), gains

    def act(self, observation):
        """Return 14 actions: target joint angles relative to the home pose."""
        g = self.gains
        obs = np.asarray(observation, float).reshape(-1)
        gyro, gravity = obs[:3], obs[3:6]
        joints, speeds = obs[6:20] + self.home, obs[20:34]
        speed = float(np.clip(obs[48], 0.0, MAX_SPEED))
        turn = float(np.clip(obs[50], -MAX_TURN, MAX_TURN))

        phase = crank_phase(joints)
        cadence = (crank_phase(joints + 0.005 * speeds) - crank_phase(joints - 0.005 * speeds))
        cadence = ((cadence + np.pi) % (2 * np.pi) - np.pi) / 0.01
        wanted = speed / WHEEL_RADIUS
        effort = float(np.clip(g.effort * wanted + g.pace * (wanted - cadence), -g.max_effort, g.max_effort))

        lean = math.atan2(-gravity[1], -gravity[2])  # positive: falling to the right
        pace = max(abs(cadence) * WHEEL_RADIUS, 0.25)
        # A steady turn needs a lean toward the inside and a matching steering angle.
        missing = float(np.clip(turn - gyro[2], -1.5, 1.5))
        lean_goal = -pace * (turn + g.turn * missing) / 9.81
        ahead = turn * WHEELBASE / (pace * math.sin(HEAD_ANGLE))
        scale = (0.5 / pace) ** 2  # steering is weaker at low speed
        steer = ahead - scale * (g.lean * (lean - lean_goal) + g.lean_rate * gyro[0])
        steer = float(np.clip(steer, -g.max_steer, g.max_steer))
        return pose(phase + g.delay * cadence, steer, effort) - self.home

