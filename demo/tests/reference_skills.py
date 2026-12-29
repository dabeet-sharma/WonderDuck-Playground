"""Record the rides that demo/tests/compare-skills.mjs expects from the browser code.

    uv run python demo/tests/reference_skills.py skills-reference.json
"""

import json
import math
from pathlib import Path
import sys

import numpy as np

from mjlab_microduck.wonderduck.bicycle.simulate import BicycleSimulation
from mjlab_microduck.wonderduck.skateboard.rider import Rider
from mjlab_microduck.wonderduck.skateboard.simulate import SkateSimulation
from mjlab_microduck.wonderduck.skating import gait, rink
from mjlab_microduck.wonderduck.swing import pump, simulate as swing


class NoNoise:
    def normal(self, *_):
        return 0.


def ride_swing():
    sim, controller = swing.SwingSimulation(), pump.Pump()
    sim.restart(randomize=False, pose=pump.HOME)
    for step in range(1500):
        sim.step(controller.act(sim.gyro(), brake=step >= 1000))
        yield sim.data.qpos


def ride_bicycle():
    sim = BicycleSimulation().reset(randomize=False, phase=0.)
    for step in range(1000):
        sim.command[:] = .5, 0., (0., .3, -.3)[step // 200 % 3]
        sim.step()
        yield sim.data.qpos


def ride_skateboard():
    sim = SkateSimulation()
    sim.reset(speed=.6, slope=math.radians(1))
    rider = Rider(sim.home)
    for step in range(500):
        sim.step(rider.act(sim.gravity(), sim.gyro(), .4 * math.sin(2 * math.pi * step * .02 / 6)))
        yield sim.data.qpos


def ride_skating():
    world, skaters = rink.Rink(3), [gait.Skater() for _ in range(3)]
    world.reset([(0., 1. * i, 0.) for i in range(3)], [rink.Conditions(gyro_noise=0., gravity_noise=0.)] * 3, NoNoise())
    for skater, phase in zip(skaters, range(3)):
        skater.reset(phase)
    for step in range(500):
        world.step([skater.step(*world.senses(i), 1., (0., .6, -.6)[i] * (step > 150)) for i, skater in enumerate(skaters)])
        yield world.data.qpos


def main():
    rides = dict(swing=ride_swing, bicycle=ride_bicycle, skateboard=ride_skateboard, skating=ride_skating)
    Path(sys.argv[1]).write_text(json.dumps(
        {name: [np.round(qpos[:3], 6).tolist() if name != "skating" else np.round(qpos, 6).tolist() for qpos in ride()]
         for name, ride in rides.items()}))


if __name__ == "__main__":
    main()
