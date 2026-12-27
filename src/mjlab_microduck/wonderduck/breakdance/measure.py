"""How far round a windmill has gone.

In a windmill the duck does two things at once: it turns on the spot, seen from above,
and it rolls over its back, side and chest. The score is the smaller of the two, so
neither a spin on the back nor a log roll counts as a windmill.
"""

import math

import numpy as np

from ..running.task import world_down

TURN = 2 * math.pi


def lying_side(down):
    """Which side of the trunk faces the floor: 0 for the chest, pi / 2 for the left, pi for the back."""
    return np.arctan2(down[:, 1], down[:, 0])


def turns_since(before, now):
    """The spin and the roll between two sets of trunk quaternions, in radians.

    Both are positive in the direction this duck goes: clockwise seen from above. The spin
    counts while the trunk is tipped well over, the roll while the trunk lies down.
    """
    down, earlier = np.nan_to_num(world_down(now)), np.nan_to_num(world_down(before))
    # The world's vertical part of the small rotation from ``before`` to ``now``.
    w0, x0, y0, z0 = before.T
    w1, x1, y1, z1 = now.T
    w = w1 * w0 + x1 * x0 + y1 * y0 + z1 * z0
    z = -w1 * z0 - x1 * y0 + y1 * x0 + z1 * w0
    spin = -np.nan_to_num(2 * z * np.sign(w)) * np.clip((down[:, 2] + .5) / .3, 0, 1)
    roll = -((lying_side(down) - lying_side(earlier) + math.pi) % TURN - math.pi)
    return spin, roll * np.clip((.7 - down[:, 2] ** 2) / .4, 0, 1)
