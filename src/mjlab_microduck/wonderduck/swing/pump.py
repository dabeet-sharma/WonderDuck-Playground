"""Pump the swing from the gyroscope alone.

The controller tracks where the duck is in the swing cycle: the pitch rate is
one coordinate and its leaky integral, an angle that cannot drift, the other.
Each point of the cycle has a pose, so the legs and head move in time with the
swing however long the cords are. Turning and tipping are damped with the head
and hips. No clock, camera or cord sensor is needed. Moving against the swing
in the same way brings it to rest.
"""

import json
import math
from pathlib import Path

import numpy as np

from .model import seated_joint_positions

PARAMETERS = Path(__file__).with_name("pump.json")
DT = 0.02
# Joints that pump. The leg values apply to both legs, mirrored.
PUMP_JOINTS = ("hip_pitch", "knee", "ankle", "neck_pitch", "head_pitch")
POSE_LIMITS = np.array([(-1.75, 0.65), (-1.1, 1.15), (-1.1, 1.1), (-1.4, 0.45), (-0.9, 0.9)])
SWING_RATE = 4.6  # Natural rate in rad/s, used only to scale the two coordinates.
LEAK_S = 1.0
BRAKE_SIZE = 0.2  # Radians below which braking fades out.
# Braking moves the neck and head less, or the head would knock against the body.
BRAKE_SHARE = np.array([1.0, 1.0, 1.0, 0.6, 0.6])
KICK_S = 0.69  # A first leg kick sets the still swing moving. Between two steps, so rounding cannot matter.
JOINT_ORDER = tuple(seated_joint_positions())
_SEATED = np.array(list(seated_joint_positions().values()))
_SIDES = ("left_", "right_")


def _indices(name):
    return [JOINT_ORDER.index(joint) for joint in (name, *(side + name for side in _SIDES))
            if joint in JOINT_ORDER]


def _column(name, right):
    """How one shared value moves the 14 joints; ``right`` is the right leg's sign."""
    column = np.zeros(14)
    indices = _indices(name)
    column[indices] = (1.0, right)[:len(indices)]
    return column


_PUMP_MAP = np.stack([_column(name, -1.0) for name in PUMP_JOINTS], axis=1)
_PUMPED = _PUMP_MAP.any(axis=1)
# Lopsided movements that turn or tip the body. With equal signs, both hips
# turn the same way and one leg goes forward as the other goes back.
STEADY_JOINTS = ("head_yaw", "head_roll", "hip_yaw", "hip_roll", "hip_pitch")
_STEADY_MAP = np.stack([_column(name, 1.0) for name in STEADY_JOINTS], axis=1)
STEADY_LIMITS = np.array([1.0, 0.25, 0.3, 0.3, 0.4])


class Pump:
    """``movement`` has a row per pumping joint: mean, then the cosine and sine
    parts at one and two cycles per swing.
    ``steady`` has a row per lopsided movement: gains on the roll rate, yaw rate
    and turned angle."""

    def __init__(self, parameters=None, amplitude=0.85):
        parameters = parameters or json.loads(PARAMETERS.read_text())
        self.movement, self.steady = (
            np.array(parameters[name], dtype=float) for name in ("movement", "steady"))
        self.amplitude = amplitude  # Swing size in radians where pumping eases off, or None.
        self.reset()

    def reset(self):
        self.time = self.angle = self.turned = 0.0

    def act(self, gyro, brake=False):
        """Take the gyro's three body rates in rad/s and return 14 joint targets."""
        roll_rate, pitch_rate, yaw_rate = gyro
        self.angle += DT * (pitch_rate - self.angle / LEAK_S)
        self.turned += DT * (yaw_rate - self.turned / LEAK_S)
        size = math.hypot(self.angle, pitch_rate / SWING_RATE)
        phase = math.atan2(-pitch_rate / SWING_RATE, self.angle)
        if self.time < KICK_S and not brake:
            phase = SWING_RATE * self.time
        self.time += DT
        effort = 1.0
        if self.amplitude:
            effort = min(max((self.amplitude - size) / (0.15 * self.amplitude), 0.0), 1.0)
        if brake:
            effort = -min(size / BRAKE_SIZE, 1.0) * BRAKE_SHARE
        cycle = np.array([math.cos(phase), math.sin(phase), math.cos(2 * phase), math.sin(2 * phase)])
        values = np.clip(self.movement[:, 0] + effort * (self.movement[:, 1:] @ cycle), *POSE_LIMITS.T)
        steady = np.clip(self.steady @ (roll_rate, yaw_rate, self.turned), -STEADY_LIMITS, STEADY_LIMITS)
        return _SEATED * ~_PUMPED + _PUMP_MAP @ values + _STEADY_MAP @ steady
