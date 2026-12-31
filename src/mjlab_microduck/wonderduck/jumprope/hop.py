"""A simple skip to start the training from: one hop, begun a fixed time before the rope comes.

Joint targets every 40 ms, the same for both legs, and feedback from the gyro and from
which way is down to keep the duck upright. ``search.py`` finds the numbers. The trained
policy only copies this at first.
"""

import json
from pathlib import Path

import numpy as np

FOUND = Path(__file__).with_name("hop.json")
KNOTS, KNOT = 10, .04          # How many, and seconds for each.
LEGS, MIRROR = [2, 3, 4, 5, 6], [11, 12, 13]  # Left hip pitch, knee, ankle, neck and head; the right leg.
GAINS = ("hip_tilt", "hip_rate", "ankle_tilt", "ankle_rate", "roll_tilt", "roll_rate")
SIZE = 1 + len(GAINS) + 5 * KNOTS  # The lead, the gains, the knots.


class Hop:
    def __init__(self, home, numbers=None):
        """``numbers`` has one row of SIZE values, or one for each robot."""
        self.home = home
        self.numbers = np.atleast_2d(numbers if numbers is not None else json.loads(FOUND.read_text()))

    def act(self, before, down, gyro):
        """Joint targets with the rope ``before`` seconds from the bottom."""
        n, k = len(before), np.broadcast_to(self.numbers, (len(before), SIZE))
        lead, gain, knots = k[:, 0], k[:, 1:1 + len(GAINS)].T, k[:, 1 + len(GAINS):].reshape(n, KNOTS, 5)
        at = np.floor((lead - before) / KNOT + 1e-6).astype(int)
        on = (at >= 0) & (at < KNOTS)
        targets = np.tile(self.home, (n, 1))
        bend = knots[np.arange(n), np.clip(at, 0, KNOTS - 1)] * on[:, None]
        targets[:, LEGS] += bend
        targets[:, MIRROR] -= bend[:, :3]
        hip = np.clip(gain[0] * down[:, 0] + gain[1] * gyro[:, 1], -.4, .4)
        ankle = np.clip(gain[2] * down[:, 0] + gain[3] * gyro[:, 1], -.4, .4)
        roll = np.clip(gain[4] * down[:, 1] + gain[5] * gyro[:, 0], -.3, .3)
        targets[:, 2] += hip
        targets[:, 11] -= hip
        targets[:, 4] += ankle
        targets[:, 13] -= ankle
        targets[:, [1, 10]] += roll[:, None]
        return targets
