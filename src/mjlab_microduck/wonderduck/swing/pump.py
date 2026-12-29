"""Pump the swing from the gyroscope alone.

The controller tracks where the duck is in the swing cycle: the pitch rate is
one coordinate and its leaky integral, an angle that cannot drift, the other.
Each point of the cycle has a pose, so the legs and head move in time with the
swing however long the cords are. Turning and tipping are damped with the head
and hips. No clock, camera or cord sensor is needed. Moving against the swing
in the same way brings it to rest.

A ride starts from whatever pose the legs hang in and ends in the robot's home
pose. The duck folds into the seat slowly before the first kick. Once the swing is nearly still it lets its legs
down slowly and then holds them there, whatever the gyroscope says, so that
hands can undo the strap and lift it off.
"""

import json
import math
from pathlib import Path

import numpy as np

from ..robot.resources import home_joint_positions
from .model import seated_joint_positions

PARAMETERS = Path(__file__).with_name("pump.json")
DT = 0.02
# Joints that pump. The leg values apply to both legs, mirrored.
PUMP_JOINTS = ("hip_pitch", "knee", "ankle", "neck_pitch", "head_pitch")
POSE_LIMITS = np.array([(-1.75, 0.65), (-1.1, 1.15), (-1.1, 1.1), (-1.4, 0.45), (-0.9, 0.9)])
SWING_RATE = 4.6  # Natural rate in rad/s, used only to scale the two coordinates.
LEAK_S = 1.0
BIAS_S = 4.0  # A swing's turning rates average zero, so their slow average is the gyro's own error.
BRAKE_SIZE = 0.1  # Radians below which braking fades out.
# Braking moves the neck and head less, or the head would knock against the body.
BRAKE_SHARE = np.array([1.0, 1.0, 1.0, 0.6, 0.6])
KICK_S = 0.69  # A first leg kick sets the still swing moving.
# The odd times below fall between two steps, so rounding cannot matter.
EASE_S = 1.49  # Time to fold into the seat, and to let the legs down at the end.
CALM_SIZE, CALM_S = 0.12, 1.49  # The swing counts as stopped below this size for this long.
BRAKE_S = 24.99  # Longest braking. After that the legs go down whatever is left of the swing.
JOINT_ORDER = tuple(seated_joint_positions())
_SEATED = np.array(list(seated_joint_positions().values()))
HOME = np.array([home_joint_positions()[joint] for joint in JOINT_ORDER])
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
        self.bias = np.zeros(3)
        self.share = 0.0  # 0 in the home pose, 1 on the swing.
        self.calm = self.braked = 0.0
        self.start = None  # Where the joints were at the first step, measured from the home pose.
        self.entering = True

    def act(self, gyro, brake=False, joints=None):
        """Take the gyro's three body rates in rad/s and return 14 joint targets.

        ``joints`` are the 14 measured angles. Without them the ride starts from the home pose."""
        if self.start is None:
            self.start = np.zeros(14) if joints is None or brake else np.asarray(joints, dtype=float) - HOME
            if brake:
                self.share, self.entering = 1.0, False  # Told to stop in the middle of a ride.
        self.bias += DT / BIAS_S * (np.asarray(gyro, dtype=float) - self.bias)
        roll_rate, pitch_rate, yaw_rate = gyro - self.bias
        self.angle += DT * (pitch_rate - self.angle / LEAK_S)
        self.turned += DT * (yaw_rate - self.turned / LEAK_S)
        size = math.hypot(self.angle, pitch_rate / SWING_RATE)
        if brake:
            self.braked += DT
            if self.braked >= BRAKE_S:
                self.calm = CALM_S
            elif self.calm < CALM_S:  # Once calm, it stays calm.
                self.calm = min(self.calm + DT, CALM_S) if size < CALM_SIZE else 0.0
        else:
            self.calm = self.braked = 0.0
            if self.share == 0.0:
                self.time = 0.0  # Start again with a kick.
        down = self.calm >= CALM_S
        self.share = min(max(self.share + (-DT if down else DT) / EASE_S, 0.0), 1.0)
        phase = math.atan2(-pitch_rate / SWING_RATE, self.angle)
        if self.time < KICK_S and not brake:
            phase = SWING_RATE * self.time
        if self.share >= 1.0:
            self.time += DT
            self.entering = False
        effort = 1.0
        if self.amplitude:
            effort = min(max((self.amplitude - size) / (0.15 * self.amplitude), 0.0), 1.0)
        if brake:
            effort = -min(size / BRAKE_SIZE, 1.0) * BRAKE_SHARE
        cycle = np.array([math.cos(phase), math.sin(phase), math.cos(2 * phase), math.sin(2 * phase)])
        values = np.clip(self.movement[:, 0] + effort * (self.movement[:, 1:] @ cycle), *POSE_LIMITS.T)
        steady = np.clip(self.steady @ (roll_rate, yaw_rate, self.turned), -STEADY_LIMITS, STEADY_LIMITS)
        pose = _SEATED * ~_PUMPED + _PUMP_MAP @ values + _STEADY_MAP @ steady
        return HOME + self.share * (pose - HOME) + self.entering * (1 - self.share) * self.start
