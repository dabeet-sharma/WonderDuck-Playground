"""Record the motion that demo/tests/compare-kart.mjs expects from the browser code.

    uv run python demo/tests/reference_kart.py kart-reference.json
"""

import json
from pathlib import Path
import sys

import numpy as np

from mjlab_microduck.wonderduck.kart.simulate import KartSetup, World

# From step, left and right pedal of both karts. The first two stretches run side by side, then the karts turn and touch.
PLAN = {0: (0., 0., 0., 0.), 25: (1., 1., .7, .7), 150: (.9, .6, .6, .9), 250: (.4, 1., 1., .5), 400: (0., 0., 0., 0.)}


def main():
    world = World([KartSetup(), KartSetup()], looks=False)
    world.start([(0., .15, 0.), (.1, -.15, 0.)])
    frames = []
    for step in range(450):
        if step in PLAN:
            a, b, c, d = PLAN[step]
            world.karts[0].wanted, world.karts[1].wanted = (a, b), (c, d)
            world.karts[0].head = 0., .1, .3 * a, 0.
        world.step()
        frames.append(np.round(world.data.qpos, 7).tolist())
    Path(sys.argv[1]).write_text(json.dumps({"plan": PLAN, "frames": frames}))
    print("ended at", *(np.round(kart.pose, 3) for kart in world.karts))


if __name__ == "__main__":
    main()
