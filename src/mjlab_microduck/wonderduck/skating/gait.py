"""Skating by a rule: a swizzle, with balance and steering on top. Depends on numpy only.

In a swizzle both skates stay on the floor. The toes point out while the legs
spread and in while they close, and every sideways push also rolls the duck
forward. The numbers in ``GaitCfg`` were found by ``tune.py`` in simulation.
"""

from dataclasses import dataclass
import math

import numpy as np

# The knee sits behind the hip-ankle line. Lengths from the robot model, in metres.
THIGH = np.array([-.035782862, -.022004439])
SHANK = np.array([0., -.042000005])
THIGH_LENGTH, SHANK_LENGTH = np.linalg.norm(THIGH), np.linalg.norm(SHANK)
HOME_ANKLE = (-.0091, -.0728)      # Ankle below the hip in the home pose, forward and up.
HOME_HEAD = (.411106851153, .349747619638, 0., 0.)
# Toe in and out, close and spread: within the room of both hips, see skates.fit_hips.
TOE_LIMITS = (-.49, .31)
SPREAD_LIMITS = (-.60, .31)

# Left leg, head, right leg: the order of the released policies.
JOINTS = tuple(f"left_{part}" for part in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")) + (
    "neck_pitch", "head_pitch", "head_yaw", "head_roll") + tuple(
    f"right_{part}" for part in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"))


def leg_angles(forward, up, foot_pitch):
    """Hip pitch, knee and ankle that put the ankle at a point below the hip."""
    distance = min(math.hypot(forward, up), .999 * (THIGH_LENGTH + SHANK_LENGTH))
    distance = max(distance, .05)
    # Angles are measured from straight down, positive when the leg swings back.
    line = math.atan2(-forward, -up)
    bend = math.acos((THIGH_LENGTH**2 + distance**2 - SHANK_LENGTH**2)
                     / (2 * THIGH_LENGTH * distance))
    knee = math.acos((SHANK_LENGTH**2 + distance**2 - THIGH_LENGTH**2)
                     / (2 * SHANK_LENGTH * distance))
    hip = line + bend - math.atan2(-THIGH[0], -THIGH[1])
    shank = line - knee
    return hip, hip - shank, foot_pitch - shank


@dataclass
class GaitCfg:
    frequency: float = 2.98        # Strokes per second.
    spread: float = -.101          # Mean and size of the sideways leg movement, in radians.
    spread_size: float = .406
    toe: float = .18               # Mean toe-out, its size, and its lead over the spreading speed.
    toe_size: float = .365
    toe_lead: float = .238
    # The servos are soft: under load a leg stops well short of its target. These use the
    # measured angles to ask for more, and to close legs that have slid too far apart.
    toe_boost: float = 1.84
    spread_boost: float = 2.6
    toe_fix: float = 1.31          # Toe-out per radian of missing spread.
    height: float = -.0209         # Hip height against the home pose, in metres.
    bob: float = -.00701           # Extra height in step with the stroke.
    bob_lead: float = .455
    forward: float = -.00796       # Feet against the hips, in metres.
    lean: float = -.0371           # Trunk pitch that the balance aims for.
    sway: float = .012             # Fore-aft foot movement in step with the stroke.
    sway_lead: float = 1.77
    # Balance: forward foot movement and foot pitch, from trunk pitch and its rate.
    foot_p: float = .101
    foot_d: float = .0024
    ankle_p: float = 1.01
    ankle_d: float = .15
    roll_p: float = -.308          # Both legs sideways, from trunk roll and its rate.
    roll_d: float = .00854
    # Steering, each multiplied by the turn command (-1 right to 1 left).
    stagger: float = .0217         # One foot ahead of the other, in metres.
    stagger_stroke: float = .0199
    turn_yaw: float = -.3          # Both toes towards the turn.
    # Skates in line resist turning, so the duck shifts its weight from foot to foot and
    # each foot turns while it carries less: one leg pushes longer, and the hips rock.
    turn_shift: float = .00625     # Leg length, in metres.
    turn_shift_lead: float = 3.11
    turn_rock: float = -.188       # Both legs sideways, in radians.
    turn_rock_lead: float = 2.11
    turn_toe: float = -.0516       # Extra toe-out while turning, either way.
    turn_push: float = .0429       # Outer leg strokes harder.
    turn_lean: float = -.0813      # Both legs sideways, to lean into the turn.
    yaw_d: float = .378            # Turn-command correction from the measured turn rate.
    turn_rate: float = .784        # Turn rate that a full command asks for, in rad/s.


class Skater:
    """Joint targets, 50 times a second, from the gyro and the gravity direction."""

    def __init__(self, cfg=None, dt=.02):
        self.cfg, self.dt = cfg or GaitCfg(), dt
        self.reset()

    def reset(self, phase=0.):
        self.phase = phase
        self.push = 0.
        self.turn = 0.

    def step(self, gyro, gravity, joints, push, turn, head=(0., 0., 0., 0.)):
        """``push`` runs from 0 (glide) to 1 (full strokes), ``turn`` from -1 to 1.

        ``gravity`` is the unit vector pointing down, in the trunk frame.
        ``joints`` are the measured angles, in the order of ``JOINTS``.
        """
        c = self.cfg
        # Ease the commands in: a sudden stroke or turn knocks the duck over.
        self.push += np.clip(np.clip(push, 0., 1.) - self.push, -2. * self.dt, 1. * self.dt)
        self.turn += .15 * (float(np.clip(turn, -1., 1.)) - self.turn)
        self.phase = (self.phase + 2 * math.pi * c.frequency * self.dt) % (2 * math.pi)
        s, a = self.phase, self.push
        steer = self.turn + c.yaw_d * (self.turn * c.turn_rate - gyro[2])

        pitch = math.atan2(gravity[0], -gravity[2])   # Nose down is positive.
        roll = math.atan2(-gravity[1], -gravity[2])   # Leaning right is positive.
        pitch_error = pitch - c.lean
        foot_x = c.foot_p * pitch_error + c.foot_d * gyro[1]
        foot_pitch = c.ankle_p * pitch_error + c.ankle_d * gyro[1] - c.lean
        lean = c.roll_p * roll + c.roll_d * gyro[0] + c.turn_lean * steer

        targets = np.empty(14)
        for start, side in ((0, 1.), (9, -1.)):
            outer = 1. - side * c.turn_push * steer
            spread = (c.spread + a * outer * c.spread_size * (1 - math.cos(s)) / 2
                      - side * lean + side * steer * a * c.turn_rock * math.sin(s + c.turn_rock_lead))
            toe = (c.toe + a * outer * c.toe_size * math.sin(s + c.toe_lead)
                   + c.turn_toe * abs(steer) + side * c.turn_yaw * steer)
            x = (HOME_ANKLE[0] + c.forward + foot_x + a * c.sway * math.sin(s + c.sway_lead)
                 + side * steer * (c.stagger + a * c.stagger_stroke * math.sin(s)))
            z = HOME_ANKLE[1] - c.height - a * c.bob * math.sin(s + c.bob_lead)
            z -= side * steer * a * c.turn_shift * math.sin(s + c.turn_shift_lead)
            spread_now, toe_now = side * joints[start + 1], -side * joints[start]
            toe += c.toe_fix * (spread - spread_now)
            toe += c.toe_boost * (toe - toe_now)
            spread += c.spread_boost * (spread - spread_now)
            toe, spread = np.clip(toe, *TOE_LIMITS), np.clip(spread, *SPREAD_LIMITS)
            hip, knee, ankle = leg_angles(x, z, foot_pitch)
            targets[start:start + 5] = (-side * toe, side * spread, side * hip, side * knee, side * ankle)
        targets[5:9] = np.asarray(HOME_HEAD) + head
        return targets


def leg_angles_of_many(forward, up, foot_pitch):
    """``leg_angles`` for arrays."""
    distance = np.clip(np.hypot(forward, up), .05, .999 * (THIGH_LENGTH + SHANK_LENGTH))
    line = np.arctan2(-forward, -up)
    bend = np.arccos((THIGH_LENGTH**2 + distance**2 - SHANK_LENGTH**2) / (2 * THIGH_LENGTH * distance))
    knee = np.arccos((SHANK_LENGTH**2 + distance**2 - THIGH_LENGTH**2) / (2 * SHANK_LENGTH * distance))
    hip = line + bend - math.atan2(-THIGH[0], -THIGH[1])
    shank = line - knee
    return hip, hip - shank, foot_pitch - shank


class Skaters:
    """Many ``Skater`` objects at once, for training: every argument has one row per duck."""

    def __init__(self, count, cfg=None, dt=.02):
        self.cfg, self.dt = cfg or GaitCfg(), dt
        self.phase, self.push, self.turn = np.zeros(count), np.zeros(count), np.zeros(count)
        self.rest_phase = None

    def reset(self, ids, phase):
        self.phase[ids], self.push[ids], self.turn[ids] = phase, 0., 0.

    def step(self, gyro, gravity, joints, push, turn):
        c = self.cfg
        self.push += np.clip(np.clip(push, 0., 1.) - self.push, -2. * self.dt, 1. * self.dt)
        self.turn += .15 * (np.clip(turn, -1., 1.) - self.turn)
        self.phase = (self.phase + 2 * math.pi * c.frequency * self.dt) % (2 * math.pi)
        if self.rest_phase is not None:  # Every push-off from a glide begins the same way.
            self.phase = np.where(self.push > 0, self.phase, self.rest_phase)
        s, a = self.phase, self.push
        steer = self.turn + c.yaw_d * (self.turn * c.turn_rate - gyro[:, 2])
        pitch = np.arctan2(gravity[:, 0], -gravity[:, 2])
        roll = np.arctan2(-gravity[:, 1], -gravity[:, 2])
        pitch_error = pitch - c.lean
        foot_x = c.foot_p * pitch_error + c.foot_d * gyro[:, 1]
        foot_pitch = c.ankle_p * pitch_error + c.ankle_d * gyro[:, 1] - c.lean
        lean = c.roll_p * roll + c.roll_d * gyro[:, 0] + c.turn_lean * steer
        targets = np.empty((len(s), 14))
        for start, side in ((0, 1.), (9, -1.)):
            outer = 1. - side * c.turn_push * steer
            spread = (c.spread + a * outer * c.spread_size * (1 - np.cos(s)) / 2
                      - side * lean + side * steer * a * c.turn_rock * np.sin(s + c.turn_rock_lead))
            toe = (c.toe + a * outer * c.toe_size * np.sin(s + c.toe_lead)
                   + c.turn_toe * np.abs(steer) + side * c.turn_yaw * steer)
            x = (HOME_ANKLE[0] + c.forward + foot_x + a * c.sway * np.sin(s + c.sway_lead)
                 + side * steer * (c.stagger + a * c.stagger_stroke * np.sin(s)))
            z = HOME_ANKLE[1] - c.height - a * c.bob * np.sin(s + c.bob_lead)
            z = z - side * steer * a * c.turn_shift * np.sin(s + c.turn_shift_lead)
            spread_now, toe_now = side * joints[:, start + 1], -side * joints[:, start]
            toe = toe + c.toe_fix * (spread - spread_now)
            toe = toe + c.toe_boost * (toe - toe_now)
            spread = spread + c.spread_boost * (spread - spread_now)
            toe, spread = np.clip(toe, *TOE_LIMITS), np.clip(spread, *SPREAD_LIMITS)
            hip, knee, ankle = leg_angles_of_many(x, z, foot_pitch)
            targets[:, start:start + 5] = np.stack(
                (-side * toe, side * spread, side * hip, side * knee, side * ankle), 1)
        targets[:, 5:9] = HOME_HEAD
        return targets
