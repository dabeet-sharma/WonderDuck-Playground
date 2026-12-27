"""An oval race track, driven anticlockwise. Depends on numpy only.

Positions on it are ``s``, metres along the middle line from the start line, and
``offset``, metres to the left of that line, which is towards the inside.
"""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Oval:
    straight: float = 2.4
    radius: float = 1.0           # Of the middle line in the two turns.
    half_width: float = .5

    @property
    def length(self):
        return 2 * self.straight + 2 * math.pi * self.radius

    def point(self, s, offset=0.):
        """World x, y and direction of travel. The start line is halfway down the lower straight."""
        half, arc, r = self.straight / 2, math.pi * self.radius, self.radius
        s = (s + half) % self.length
        if s < self.straight:
            return np.array([s - half, -r + offset, 0.])
        s -= self.straight
        if s < arc:
            angle = s / r
            return np.array([half + (r - offset) * math.sin(angle),
                             -(r - offset) * math.cos(angle), angle])
        s -= arc
        if s < self.straight:
            return np.array([half - s, r - offset, math.pi])
        angle = (s - self.straight) / r
        return np.array([-half - (r - offset) * math.sin(angle),
                         (r - offset) * math.cos(angle), angle - math.pi])

    def locate(self, xy):
        """(s, offset) of a point, measured from the nearest part of the middle line."""
        x, y = xy
        half, arc, r = self.straight / 2, math.pi * self.radius, self.radius
        if abs(x) <= half:
            s, offset = (x, y + r) if y < 0 else (self.straight + arc - x, r - y)
        elif x > half:
            s = half + r * (math.atan2(y, x - half) + math.pi / 2)
            offset = r - math.hypot(x - half, y)
        else:
            s = self.length - half - r * (math.pi / 2 - math.atan2(-y, -half - x))
            offset = r - math.hypot(x + half, y)
        return s % self.length, offset

    def gap(self, s, other):
        """How far ``other`` is ahead of ``s``, between minus and plus half a lap."""
        return (other - s + self.length / 2) % self.length - self.length / 2

    def curve(self, s):
        """1 inside a turn, 0 on a straight."""
        s = (s + self.straight / 2) % (self.length / 2)
        return float(s > self.straight)
