"""Laps and races in the simulator, through the ducks' own cameras.

    uv run python -m mjlab_microduck.wonderduck.kart.race --laps 2
    uv run python -m mjlab_microduck.wonderduck.kart.race --rival --seeds 20
"""

import argparse
from collections import deque
from dataclasses import dataclass
import json
import math

import mujoco
import numpy as np

from ..soccer.vision import CameraModel, View
from .driver import Driver, DriverCfg
from .simulate import KartSetup, Motor, SEAT_HEIGHT, World
from .track import KartVision, LANE_GAP, track

WIDTH, HEIGHT = 120, 160           # the upright view, at an eighth of the robot's camera
FOCAL = HEIGHT / 2 / math.tan(math.radians(62.2) / 2)
FPS, LATENCY = 12.5, .08
OPTICAL = np.array([[1., 0., 0.], [0., -1., 0.], [0., 0., -1.]])     # upright camera axes in MuJoCo's camera axes


@dataclass
class Noise:
    tilt: float = math.radians(1.)         # error of the camera's assumed direction, fixed for a run
    pixel: float = 4.                      # of 255
    gyro: float = .02                      # rad/s, each reading
    bias: float = .01                      # rad/s, fixed for a run


def random_setup(rng):
    """A kart that isn't quite as designed: uneven motors, battery, grip and servo voltage."""
    volts = rng.uniform(4.4, 5.)
    motors = tuple(Motor(volts=volts, stall=.167 * rng.uniform(.88, 1.12), free=32.5 * rng.uniform(.93, 1.07),
                         friction=rng.uniform(.005, .012)) for _ in range(2))
    return KartSetup(motors, grip=rng.uniform(.6, 1.), seat_grip=rng.uniform(.4, .8), servo_volts=rng.uniform(7.2, 8.2),
                     delay=int(rng.integers(3, 6)))


class Eyes:
    """The camera of one duck in the simulator."""

    def __init__(self, renderer, kart, rng, noise):
        self.renderer, self.kart, self.rng, self.noise = renderer, kart, rng, noise
        camera = CameraModel(WIDTH, HEIGHT, 0, FOCAL, FOCAL, WIDTH / 2 - .5, HEIGHT / 2 - .5)
        self.vision = KartVision(camera, step=1)
        self.shown = mujoco.MjvOption()
        self.shown.geomgroup[1] = 0        # the ducks' many triangles are slow to draw and hide nothing that matters
        self.vision.ray = lambda x, y, shape: camera.ray(x, y)
        rows, columns = np.mgrid[:HEIGHT, :WIDTH]
        self.vision.rays = np.stack([(columns - camera.cx) / FOCAL, (rows - camera.cy) / FOCAL, np.ones(rows.shape)], axis=-1)
        roll, pitch = rng.normal(0., noise.tilt, 2)
        self.error = np.array([[1., 0., pitch], [0., 1., -roll], [-pitch, roll, 1.]])

    def look(self):
        data = self.kart.world.data
        self.renderer.update_scene(data, self.kart.eye, self.shown)
        image = self.renderer.render().astype(np.float32)
        image += self.rng.normal(0., self.noise.pixel, image.shape)
        red, green, blue = np.moveaxis(np.clip(image, 0, 255), -1, 0)
        u = -.148 * red - .291 * green + .439 * blue
        v = .439 * red - .368 * green - .071 * blue
        trunk = data.xmat[self.kart.trunk].reshape(3, 3)
        yaw = math.atan2(trunk[1, 0], trunk[0, 0])
        c, s = math.cos(yaw), math.sin(yaw)
        level = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
        rotation = self.error @ level @ data.cam_xmat[self.kart.eye].reshape(3, 3) @ OPTICAL
        position = level @ (data.cam_xpos[self.kart.eye] - data.xpos[self.kart.trunk]) + (0., 0., SEAT_HEIGHT)
        return self.vision.find_uv(u, v, View(rotation, position))


class Race:
    def __init__(self, seed=0, name="circuit", paces=(1.,), gap=.8, exact=False, looks=False, rival_corner=.55,
                 placed=(.03, .06)):
        """`placed`: how far beside the line, in m, and how far turned from it, in rad (one standard deviation), each kart
        is set down."""
        self.rng = np.random.default_rng(seed)
        self.track = track(name)
        noise = Noise(0., 0., 0., 0.) if exact else Noise()
        setups = [KartSetup() if exact else random_setup(self.rng) for _ in paces]
        self.world = World(setups, [self.track.points, self.track.beside(LANE_GAP).points], size=(WIDTH, HEIGHT), looks=looks)
        self.renderer = mujoco.Renderer(self.world.model, HEIGHT, WIDTH)
        start = self.rng.uniform(0., self.track.length)
        poses = []
        for i in range(len(paces)):
            x, y, yaw = self.track.at(start + i * gap)
            side = 0. if exact else self.rng.uniform(-placed[0], placed[0])
            poses.append((x - side * math.sin(yaw), y + side * math.cos(yaw),
                          yaw + (0. if exact else self.rng.normal(0., placed[1]))))
        self.world.start(poses)
        # The duck to overtake also takes corners more slowly, unless told otherwise.
        self.drivers = [Driver(DriverCfg(pace=pace, **(dict(corner=rival_corner) if i else {}))) for i, pace in enumerate(paces)]
        self.eyes = [Eyes(self.renderer, kart, self.rng, noise) for kart in self.world.karts]
        self.bias = self.rng.normal(0., noise.bias, len(paces))
        self.noise = noise
        self.pending = [deque() for _ in paces]
        self.last = [self.track.locate(np.array(p[:2]))[0] for p in poses]
        self.travelled = np.array([i * gap for i in range(len(paces))])
        self.start = self.travelled.copy()
        self.offsets, self.commands = [[] for _ in paces], [None] * len(paces)
        self.lane_time = np.zeros(2)
        self.contact_time, self.tick, self.laps = 0., 0, [[] for _ in paces]
        self.slip = 0.
        self.pulled_away, self.stop = None, {}

    def step(self):
        world, now = self.world, self.world.time
        every = round(1 / FPS / .02)
        for i, (kart, driver) in enumerate(zip(world.karts, self.drivers)):
            driver.feel(now, kart.yaw_rate + self.bias[i] + self.rng.normal(0., self.noise.gyro))
            if (self.tick + 2 * i) % every == 0:
                self.pending[i].append((now, *self.eyes[i].look()))
            while self.pending[i] and now - self.pending[i][0][0] >= LATENCY - 1e-6:
                driver.see(*self.pending[i].popleft())
            command = self.commands[i] = driver.act(now)
            kart.wanted, kart.head = (command.left, command.right), (0., command.head_pitch, command.head_yaw, command.head_roll)
            if i == 0 and self.pulled_away is None and max(kart.wanted) > 0.:
                self.pulled_away = now
        world.step()
        self.tick += 1
        self.lane_time[self.drivers[0].lane] += .02
        for i, kart in enumerate(world.karts):
            along, left = self.track.locate(kart.pose[:2])
            move = (along - self.last[i] + self.track.length / 2) % self.track.length - self.track.length / 2
            self.travelled[i] += move
            if self.travelled[i] - self.start[i] > self.track.length * (len(self.laps[i]) + 1):
                self.laps[i].append(world.time)
            self.last[i] = along
            self.offsets[i].append(left + LANE_GAP * self.drivers[i].lane)
            self.slip = max(self.slip, float(np.linalg.norm(kart.slip)))
        if world.touching():
            self.contact_time += .02

    @property
    def crashed(self):
        return any(not kart.upright or (offset and abs(offset[-1]) > .6) for kart, offset in zip(self.world.karts, self.offsets))

    def finish(self, watch=None, hold=3.):
        """Every duck stops and parks, and the karts are then watched for `hold` seconds."""
        began, from_ = self.world.time, [kart.pose for kart in self.world.karts]
        for driver in self.drivers:
            driver.finish()
        while self.world.time - began < 8. and not self.crashed and any(d.phase != "parked" for d in self.drivers):
            self.step()
            if watch:
                watch(self)
        seconds, parked = self.world.time - began, [kart.pose for kart in self.world.karts]
        pedals, still = 0., all(d.phase == "parked" for d in self.drivers)
        while still and self.world.time - began < seconds + hold and not self.crashed:
            self.step()
            pedals = max(pedals, *(kart.pedal_angle(side) / kart.full[side] for kart in self.world.karts for side in (0, 1)))
            if watch:
                watch(self)
        moved = max(float(np.linalg.norm(kart.pose[:2] - at[:2])) for kart, at in zip(self.world.karts, parked))
        self.stop = dict(parked=still and not self.crashed, stop_seconds=round(seconds, 2),
                         stop_distance=round(max(float(np.linalg.norm(b[:2] - a[:2])) for a, b in zip(from_, parked)), 3),
                         crept=round(moved, 4), pedal_when_parked=round(float(pedals), 3))
        return self.stop

    def run(self, laps=2, limit=95., watch=None):
        """From sitting still until the first duck has done its laps and parked. Returns what happened."""
        while self.world.time < limit and not self.crashed and len(self.laps[0]) < laps and self.drivers[0].phase != "parked":
            self.step()
            if watch:
                watch(self)
        done, seconds = len(self.laps[0]) >= laps, self.world.time
        overtook = bool(len(self.travelled) > 1 and self.travelled[0] > self.travelled[1] + .25)
        self.finish(watch)
        times = np.diff([self.pulled_away or 0., *self.laps[0]])
        return dict(finished=done, crashed=bool(self.crashed), seconds=round(seconds, 2),
                    waited=None if self.pulled_away is None else round(self.pulled_away, 2),
                    lap_times=[round(float(t), 2) for t in times],
                    line_error=round(float(np.sqrt(np.mean(np.square(self.offsets[0])))), 4),
                    furthest=round(float(np.max(np.abs(self.offsets[0]))), 3), slip=round(self.slip, 4),
                    overtook=overtook, contact=round(self.contact_time, 2),
                    passing_lane=round(float(self.lane_time[1]), 1), **self.stop)

    def close(self):
        self.renderer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--laps", type=int, default=2)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--track", choices=("circuit", "oval"), default="circuit")
    parser.add_argument("--rival", action="store_true", help="start behind a slower duck")
    parser.add_argument("--detailed", action="store_true", help="let the duck see the full look of the other one (slow)")
    parser.add_argument("--rival-pace", type=float, default=.65)
    parser.add_argument("--placed", type=float, nargs=2, default=(.03, .06), metavar=("M", "RAD"),
                        help="how far beside the line and how far turned the karts are set down")
    parser.add_argument("--rival-corner", type=float, default=.55, help="sideways acceleration it allows itself in corners, m/s^2")
    args = parser.parse_args()
    results = []
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        race = Race(seed, args.track, (1., args.rival_pace) if args.rival else (1.,), looks=args.detailed,
                    rival_corner=args.rival_corner, placed=args.placed)
        results.append(dict(seed=seed, **race.run(args.laps)))
        race.close()
        print(json.dumps(results[-1]), flush=True)
    done, parked = sum(r["finished"] for r in results), sum(r["parked"] for r in results)
    print(f"finished {done}/{len(results)}, parked {parked}" + (f", overtook {sum(r['overtook'] for r in results)}, "
          f"touched {sum(r['contact'] > 0 for r in results)}" if args.rival else ""))


if __name__ == "__main__":
    main()
