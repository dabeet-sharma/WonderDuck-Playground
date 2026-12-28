"""A simple bounce to start the training from: pump the legs to a beat and steer with the stick.

The legs push in time with a clock. Feedback from the gyro and from which way is down
swings the stick under the duck, with a strength that depends on where in the bounce
it is. ``search.py`` finds the numbers. The trained policy only copies this at first.
"""

import json
from pathlib import Path

import numpy as np

from ..running.fastsim import CONTROL_DT

THIGH, SHANK = .0424, .0415
HIP_X, ANKLE_X = -.0002, -.0091
HIP_GAP = .110               # Between the two hip pitch joints.
LEG = .0722                  # Hip to ankle, straight down, in the home pose.
FOUND = Path(__file__).with_name("pump.json")

# Name: start value, search width.
NUMBERS = dict(
    beat=(4.1, .25), push=(.016, .003), push_late=(0., .003), crouch=(.006, .003), shift=(0., .006), lean=(0., .04),
    pitch=(1.2, .8), pitch_c=(0., .5), pitch_s=(0., .5), pitch_rate=(.08, .06), pitch_rate_c=(0., .05),
    pitch_rate_s=(0., .05), slide=(0., .04), slide_rate=(0., .004),
    roll=(.4, .6), roll_c=(0., .5), roll_s=(0., .5), roll_rate=(.04, .06), roll_rate_c=(0., .05), roll_rate_s=(0., .05),
    nod=(0., .5), nod_rate=(0., .06), tip=(0., .5), tip_rate=(0., .06))


def legs(home, length, shift, pitch, roll):
    """Joint targets that put both feet, tied to one stick, ``length`` below the hips.

    ``shift`` moves the stick forward, and ``pitch`` and ``roll`` turn it against the trunk.
    """
    targets = np.tile(home, (len(length), 1))
    for start, side in ((0, 1.), (9, -1.)):
        drop = length - side * HIP_GAP / 2 * np.sin(roll)
        x0 = ANKLE_X - HIP_X + shift
        x, z = x0 * np.cos(pitch) - drop * np.sin(pitch), -x0 * np.sin(pitch) - drop * np.cos(pitch)
        reach = np.clip(np.hypot(x, z), .03, THIGH + SHANK - .0005)
        bend = np.arccos(np.clip((THIGH**2 + SHANK**2 - reach**2) / (2 * THIGH * SHANK), -1, 1))
        inner = np.arccos(np.clip((THIGH**2 + reach**2 - SHANK**2) / (2 * THIGH * reach), -1, 1))
        line = np.arctan2(-x, -z)       # Turn of the hip-to-ankle line about y.
        thigh = line + inner            # Knees point backwards.
        shank = thigh - (np.pi - bend)
        hip = thigh - THIGH_HOME + home[2]
        knee = (thigh - shank) - (THIGH_HOME - SHANK_HOME)
        # Left and right joints turn opposite ways.
        targets[:, start + 1] = home[start + 1] + roll
        targets[:, start + 2] = side * hip
        targets[:, start + 3] = side * knee
        targets[:, start + 4] = side * (home[4] + pitch - (shank - SHANK_HOME))
    return targets


THIGH_HOME = float(np.arctan2(.0249, .034))
SHANK_HOME = float(-np.arctan2(.016, .0382))


class Pump:
    def __init__(self, home, numbers=None):
        """``numbers`` maps the names in NUMBERS to one value, or to one for each robot."""
        self.home, self.numbers = home, numbers or json.loads(FOUND.read_text())

    def act(self, age, down, gyro):
        """Joint targets for robots that have bounced for ``age`` steps."""
        k = self.numbers
        beat = 2 * np.pi * k["beat"] * age * CONTROL_DT
        c, s = np.cos(beat), np.sin(beat)
        now = lambda name: k[name] + k[name + "_c"] * c + k[name + "_s"] * s
        forward, side = down[:, 0] - k["lean"], -down[:, 1]
        length = LEG - k["crouch"] + k["push"] * s + k["push_late"] * np.sin(2 * beat)
        pitch = np.clip(now("pitch") * forward + now("pitch_rate") * gyro[:, 1], -.45, .45)
        roll = np.clip(now("roll") * side + now("roll_rate") * gyro[:, 0], -.35, .35)
        shift = np.clip(k["shift"] + k["slide"] * forward + k["slide_rate"] * gyro[:, 1], -.025, .025)
        targets = legs(self.home, length, shift, pitch, roll)
        targets[:, 6] += np.clip(k["nod"] * forward + k["nod_rate"] * gyro[:, 1], -.5, .5)
        targets[:, 8] += np.clip(k["tip"] * side + k["tip_rate"] * gyro[:, 0], -.3, .3)
        return targets
