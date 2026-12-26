"""See the race: a line of coloured tape along each lane, and the coloured plate on the back of the kart in front."""

from dataclasses import dataclass, field
import math

import numpy as np

from ..soccer.vision import Colour, SoccerVision, VisionCfg, find_blobs

LANE_GAP = .30                              # the passing lane runs this far outside the home lane
PLATE_HEIGHT, PLATE_REAR = .108, -.070      # centre of a kart's plate above the floor, and behind the duck's hips


@dataclass
class TrackColours:
    """The duck's own body is a darker blue, so the blue line has to be the stronger colour."""
    home: Colour = field(default_factory=lambda: Colour.of_rgb(8, 158, 64))         # green
    passing: Colour = field(default_factory=lambda: Colour.of_rgb(20, 80, 220))     # blue
    plate: Colour = field(default_factory=lambda: Colour.of_rgb(214, 36, 158))      # magenta

    def __post_init__(self):
        self.passing.min_strength = .6


def follow_line(points, start=None, heading=(1., 0.), step=.05, reach=1.3):
    """Order floor points of a line outwards from the kart, as a row of positions `step` apart.

    Other parts of the track can be in view as well, so each position must join on to the one before it. `start` is where
    the line is expected, to choose the right piece when there are several, and `heading` which way it runs there.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(points) < 4:
        return np.empty((0, 2))
    away = np.linalg.norm(points, axis=1)
    if start is None:
        seed = points[np.argmin(away)]
    else:
        near = np.linalg.norm(points - start, axis=1)
        if near.min() > .20:
            return np.empty((0, 2))
        close = near < near.min() + .03
        seed = points[close][np.argmin(away[close])]
    here, row = points[np.linalg.norm(points - seed, axis=1) < step].mean(axis=0), []
    heading = np.asarray(heading, dtype=float)
    while len(row) * step < reach:
        row.append(here)
        offset = points - here
        distance = np.linalg.norm(offset, axis=1)
        ahead = (distance > .6 * step) & (distance < 1.9 * step) & (offset @ heading > .55 * distance)
        if ahead.sum() < 2:
            break
        direction = (offset[ahead] / distance[ahead, None]).mean(axis=0)
        direction /= np.linalg.norm(direction)
        guess = here + step * direction
        near = points[np.linalg.norm(points - guess, axis=1) < .7 * step]
        if len(near) < 2:
            break
        new = near.mean(axis=0)
        # The middle of the tape, one step on.
        move = new - here
        if np.linalg.norm(move) < .3 * step:
            break
        heading = move / np.linalg.norm(move)
        here = here + step * heading
    return np.array(row)


class KartVision(SoccerVision):
    """Line and plates from the robot's raw camera images."""

    def __init__(self, camera, colours=None, step=8, max_range=1.6):
        super().__init__(camera, colours or TrackColours(), VisionCfg(step=step, max_range=max_range))
        self.rays = None

    def _ray_table(self, shape):
        if self.rays is None or self.rays.shape[:2] != shape:
            rows, columns = np.mgrid[:shape[0], :shape[1]]
            height, width = shape
            column, row = {0: (columns, rows), 90: (rows, width - 1 - columns),
                           180: (width - 1 - columns, height - 1 - rows),
                           270: (height - 1 - rows, columns)}[self.camera.rotate]
            step = self.cfg.step
            rays = [self.camera.ray(c * step + .5, r * step) for c, r in zip(column.ravel(), row.ravel())]
            self.rays = np.array(rays).reshape(*shape, 3)
        return self.rays

    def find(self, image, view):
        return self.find_uv(*self.sample(image), view)

    def find_uv(self, u, v, view):
        """(floor points of the home and the passing line, positions of the karts ahead), all in the robot frame."""
        rays, lines = self._ray_table(u.shape), []
        for colour in (self.colours.home, self.colours.passing):
            directions = rays[colour.mask(u, v)] @ view.rotation.T
            directions = directions[directions[:, 2] < -.05 * np.linalg.norm(directions, axis=1)]
            points = view.position[:2] - view.position[2] / directions[:, 2:3] * directions[:, :2]
            lines.append(points[np.linalg.norm(points, axis=1) < self.cfg.max_range])
        karts = []
        for blob in find_blobs(self.colours.plate.mask(u, v), min_area=5):
            point = view.to_floor(self.ray(blob.x, blob.y, u.shape), PLATE_HEIGHT)
            if point is not None and np.linalg.norm(point[:2]) < 2.:
                karts.append(point[:2])
        return lines, karts


@dataclass
class Track:
    """A closed line on the floor, driven anticlockwise, for the simulator and for scoring."""
    points: np.ndarray

    def __post_init__(self):
        ends = np.roll(self.points, -1, axis=0)
        self.lengths = np.linalg.norm(ends - self.points, axis=1)
        self.along = np.concatenate([[0.], np.cumsum(self.lengths)])

    @property
    def length(self):
        return float(self.along[-1])

    def beside(self, distance):
        """The line that runs this far to the right."""
        step = np.roll(self.points, -1, axis=0) - np.roll(self.points, 1, axis=0)
        step /= np.linalg.norm(step, axis=1, keepdims=True)
        return Track(self.points + distance * np.stack([step[:, 1], -step[:, 0]], axis=1))

    def locate(self, position):
        """(distance along the line, distance to its left) of a position."""
        a, b = self.points, np.roll(self.points, -1, axis=0)
        t = np.clip(((position - a) * (b - a)).sum(1) / self.lengths ** 2, 0., 1.)
        offset = position - (a + t[:, None] * (b - a))
        i = int(np.argmin((offset ** 2).sum(1)))
        d = (b[i] - a[i]) / self.lengths[i]
        return float(self.along[i] + t[i] * self.lengths[i]), float(d[0] * offset[i][1] - d[1] * offset[i][0])

    def at(self, along):
        """(x, y, heading) on the line."""
        along %= self.length
        i = int(np.searchsorted(self.along, along, side="right")) - 1
        i = min(i, len(self.points) - 1)
        step = np.roll(self.points, -1, axis=0)[i] - self.points[i]
        x, y = self.points[i] + step * (along - self.along[i]) / self.lengths[i]
        return float(x), float(y), math.atan2(step[1], step[0])


def track(name="circuit", count=140):
    """Two test tracks. The circuit is 9.4 m round, 3.4 by 2.0 m, with corners to both sides as tight as 46 cm radius."""
    t = np.linspace(0., 2 * math.pi, count, endpoint=False)
    if name == "oval":
        return Track(np.stack([1.3 * np.cos(t), .75 * np.sin(t)], axis=1))
    if name != "circuit":
        raise ValueError(f"unknown track {name}")
    x = 1.6 * np.cos(t) - .04 * np.cos(2 * t) + .15 * np.sin(2 * t) + .06 * np.cos(3 * t)
    y = 1.09 * np.sin(t) - .08 * np.cos(2 * t) + .27 * np.sin(3 * t) - .01 * np.cos(3 * t)
    return Track(np.stack([x, y], axis=1))
