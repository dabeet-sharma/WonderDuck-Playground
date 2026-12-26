"""Find a coloured ball and two coloured goal posts in the robot's camera images.

The robot delivers raw UYVY images from a camera mounted a quarter turn off.
Colours are matched in the image's own U and V channels, so nothing needs to be
converted, and every fourth pixel is enough. Numpy only.
"""

from dataclasses import dataclass, field
import math

import numpy as np

BALL_RADIUS = .035


def uv_of_rgb(red, green, blue):
    """U and V, centred on zero, of an 8-bit RGB colour (BT.601)."""
    return np.array([-.148 * red - .291 * green + .439 * blue,
                     .439 * red - .368 * green - .071 * blue])


@dataclass
class Colour:
    """A hue in the UV plane. Grey, white and black never match any colour."""

    u: float
    v: float
    hue_tolerance: float = math.radians(14)
    min_strength: float = .35      # Fraction of the reference's colour strength.

    @classmethod
    def of_rgb(cls, red, green, blue):
        return cls(*map(float, uv_of_rgb(red, green, blue)))

    def mask(self, u, v):
        strength = math.hypot(self.u, self.v)
        along = (u * self.u + v * self.v) / strength
        across = (v * self.u - u * self.v) / strength
        return (along > self.min_strength * strength) & (
            np.abs(across) < math.tan(self.hue_tolerance) * along)


@dataclass
class Colours:
    ball: Colour = field(default_factory=lambda: Colour.of_rgb(255, 110, 20))
    post: Colour = field(default_factory=lambda: Colour.of_rgb(20, 80, 220))


class CameraModel:
    """Pixels of the raw image to directions in the upright camera frame.

    That frame is x right, y down, z forward, as in the runtime's ``frames.camera``.
    """

    def __init__(self, width, height, rotate, fx, fy, cx, cy, distortion=()):
        if rotate not in (0, 90, 180, 270):
            raise ValueError(f"unsupported camera rotation {rotate}")
        self.width, self.height, self.rotate = width, height, rotate
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
        self.distortion = tuple(distortion) or (0.,) * 5

    @classmethod
    def from_video(cls, video):
        """From the robot's answer to ``media.video``."""
        lens = video.get("intrinsics")
        if not lens:
            raise ValueError("the robot does not report the geometry of its camera")
        return cls(video["width"], video["height"], video["rotate"], lens["fx"], lens["fy"],
                   lens["cx"], lens["cy"], lens.get("distortion", ()))

    def ray(self, column, row):
        """Direction of a raw pixel, scaled so that its forward part is 1."""
        seen_x, seen_y = (column - self.cx) / self.fx, (row - self.cy) / self.fy
        k1, k2, p1, p2, k3 = self.distortion
        x, y = seen_x, seen_y
        for _ in range(20):  # Undo the lens distortion (OpenCV's model).
            r2 = x * x + y * y
            radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
            x = (seen_x - 2 * p1 * x * y - p2 * (r2 + 2 * x * x)) / radial
            y = (seen_y - p1 * (r2 + 2 * y * y) - 2 * p2 * x * y) / radial
        x, y = {0: (x, y), 90: (-y, x), 180: (-x, -y), 270: (y, -x)}[self.rotate]
        return np.array([x, y, 1.])


@dataclass
class Blob:
    """A connected patch of one colour, in sampled pixels of the upright image."""

    area: int
    x: float                       # Centre.
    y: float
    left: int
    right: int                     # Inclusive.
    top: int
    bottom: int
    foot_x: float                  # Centre of the lowest row.

    @property
    def width(self):
        return self.right - self.left + 1

    @property
    def height(self):
        return self.bottom - self.top + 1

    def touches_edge(self, shape):
        return (self.left == 0 or self.top == 0
                or self.right == shape[1] - 1 or self.bottom == shape[0] - 1)


def find_blobs(mask, min_area=6, max_runs=4000):
    """Connected patches of a mask, largest first, by merging horizontal runs."""
    padded = np.zeros((mask.shape[0], mask.shape[1] + 2), dtype=np.int8)
    padded[:, 1:-1] = mask
    change = np.diff(padded, axis=1)
    rows, starts = np.nonzero(change == 1)
    ends = np.nonzero(change == -1)[1]  # Exclusive, in the same order as the starts.
    if not 0 < len(rows) <= max_runs:
        return []                  # Nothing there, or the colour matches half the room.
    parent = list(range(len(rows)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    runs = list(zip(rows.tolist(), starts.tolist(), ends.tolist()))
    above = 0
    for index, (row, start, end) in enumerate(runs):
        while runs[above][0] < row - 1 or (runs[above][0] == row - 1 and runs[above][2] <= start):
            above += 1
        other = above
        while other < index and runs[other][0] == row - 1 and runs[other][1] < end:
            parent[root(other)] = root(index)
            other += 1
    groups = {}
    for index, run in enumerate(runs):
        groups.setdefault(root(index), []).append(run)
    blobs = []
    for group in groups.values():
        row, start, end = np.array(group).T
        length = end - start
        area = int(length.sum())
        if area < min_area:
            continue
        lowest = row == row.max()
        blobs.append(Blob(
            area=area, x=float((length * (start + end - 1) / 2).sum() / area),
            y=float((length * row).sum() / area), left=int(start.min()), right=int(end.max()) - 1,
            top=int(row.min()), bottom=int(row.max()),
            foot_x=float((start[lowest].min() + end[lowest].max() - 1) / 2)))
    return sorted(blobs, key=lambda blob: -blob.area)


@dataclass
class View:
    """Where the camera was when an image was taken.

    ``rotation`` turns upright camera axes into level robot axes (x forward,
    y left, z up), and ``position`` is the camera in that frame, with its origin
    on the floor under the trunk.
    """

    rotation: np.ndarray
    position: np.ndarray

    def to_floor(self, ray, height=0.):
        """Where a camera ray meets the horizontal plane at ``height``, or None."""
        direction = self.rotation @ ray
        if direction[2] > -.02 * np.linalg.norm(direction):
            return None            # At or above the horizon.
        distance = (height - self.position[2]) / direction[2]
        return None if distance <= 0 else self.position + distance * direction


@dataclass
class VisionCfg:
    step: int = 4                  # Look at every fourth pixel.
    max_range: float = 2.5
    ball_radius: float = BALL_RADIUS
    # Seen area against the area expected from where the ball touches the floor.
    # This drops orange things that are not at floor level or not ball sized.
    ball_area: tuple = (.4, 2.2)
    min_fill: float = .5           # Of the bounding box. A disc fills .79.
    post_height: tuple = (.12, .5)
    post_slimness: float = 1.8     # Height over width.


class SoccerVision:
    def __init__(self, camera, colours=None, cfg=None):
        self.camera, self.colours, self.cfg = camera, colours or Colours(), cfg or VisionCfg()

    def sample(self, image):
        """U and V of an upright, thinned image. ``image`` is the raw UYVY bytes."""
        camera, step = self.camera, self.cfg.step
        raw = np.frombuffer(image, dtype=np.uint8).reshape(camera.height, camera.width // 2, 4)
        thin = raw[::step, ::step // 2]
        return tuple(np.rot90(thin[..., channel].astype(np.float32) - 128., -(camera.rotate // 90))
                     for channel in (0, 2))

    def ray(self, x, y, shape):
        """Camera direction of a position in the sampled upright image."""
        height, width = shape
        column, row = {0: (x, y), 90: (y, width - 1 - x),
                       180: (width - 1 - x, height - 1 - y),
                       270: (height - 1 - y, x)}[self.camera.rotate]
        step = self.cfg.step
        # A sample stands for a two-pixel colour pair, whose centre is half a pixel on.
        return self.camera.ray(column * step + .5, row * step)

    def find(self, image, view):
        """Return (ball or None, posts) as positions on the floor in the robot frame."""
        u, v = self.sample(image)
        return (self._ball(find_blobs(self.colours.ball.mask(u, v)), view, u.shape),
                self._posts(find_blobs(self.colours.post.mask(u, v)), view, u.shape))

    def _ball(self, blobs, view, shape):
        cfg = self.cfg
        focal = (self.camera.fx + self.camera.fy) / 2 / cfg.step
        for blob in blobs:
            if blob.area < cfg.min_fill * blob.width * blob.height:
                continue
            ray = self.ray(blob.x, blob.y, shape)
            point = view.to_floor(ray, cfg.ball_radius)
            if point is None or np.linalg.norm(point[:2]) > cfg.max_range:
                continue
            depth = np.linalg.norm(point - view.position) / np.linalg.norm(ray)
            ratio = blob.area / (math.pi * (focal * cfg.ball_radius / depth) ** 2)
            low, high = cfg.ball_area
            # A ball cut off by the image edge looks smaller, never larger.
            if (.1 if blob.touches_edge(shape) else low) < ratio < high:
                return point[:2]
        return None

    def _posts(self, blobs, view, shape):
        cfg, posts = self.cfg, []
        for blob in blobs:
            # The foot must be in the image, because it is what gives the position.
            if blob.bottom >= shape[0] - 1 or blob.height < cfg.post_slimness * blob.width:
                continue
            foot = view.to_floor(self.ray(blob.foot_x, blob.bottom + .5, shape))
            if foot is None or np.linalg.norm(foot[:2]) > cfg.max_range:
                continue
            top = view.rotation @ self.ray(blob.x, blob.top - .5, shape)
            away = np.linalg.norm(foot[:2] - view.position[:2]) / np.linalg.norm(top[:2])
            height = view.position[2] + away * top[2]
            low, high = cfg.post_height
            if (low if blob.top > 0 else 0.) < height < high:
                posts.append(foot[:2])
        return posts


def learn_colour(vision, image, size=.06):
    """The colour in the middle of an image, for teaching a ball or post by example."""
    u, v = vision.sample(image)
    rows, columns = (slice(int(n * (.5 - size / 2)), int(n * (.5 + size / 2)) + 1) for n in u.shape)
    u, v = float(np.median(u[rows, columns])), float(np.median(v[rows, columns]))
    if math.hypot(u, v) < 20:
        raise ValueError("the middle of the image is nearly grey; use a stronger colour")
    return Colour(u, v)
