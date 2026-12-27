"""Record the motion that demo/tests/compare.mjs expects from the browser code.

    uv run python demo/tests/reference.py reference.json
"""

import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnx

from mjlab_microduck.wonderduck.picked_up.evaluate import DETECTOR
from mjlab_microduck.wonderduck.picked_up.reaction import AngryDuck
from mjlab_microduck.wonderduck.picked_up.simulate import PickUpSimulation
from mjlab_microduck.wonderduck.picked_up.tantrum import build

# Walk, stop, get lifted and tilted for 2.5 s, get put down.
WALK, STOP, LIFT, LOWER, RELEASE, END = 25, 200, 275, 400, 460, 550


def main():
    with tempfile.TemporaryDirectory() as folder:
        skill = Path(folder) / "tantrum.onnx"
        onnx.save(build(), skill)
        sim = PickUpSimulation(randomize=False, skill=str(skill))
    duck = AngryDuck(json.loads(DETECTOR.read_text()), seed=0)
    frames = []
    for step in range(END):
        if step == WALK:
            sim.set_velocity((.25, .05, .4))
        if step == STOP:
            sim.set_velocity((0., 0., 0.))
        if step == LIFT:
            sim.hand.grab()
        if LIFT <= step < RELEASE:
            share = min(1., (step - LIFT) / 30) * min(1., max(0., (RELEASE - 10 - step) / 50))
            sim.hand.offset[:] = [.03 * share, 0., .15 * share]
            sim.hand.tilt[:] = [.1 * share, -.15 * share, .3 * share]
        if step == RELEASE:
            sim.hand.release()
        sim.step()
        sim.request(duck.update(sim.telemetry()))
        frames.append({"qpos": np.round(sim.data.qpos, 7).tolist(), "policy": sim.label, "mood": duck.mood})
    Path(sys.argv[1]).write_text(json.dumps(frames))
    print({name: sum(f["policy"] == name for f in frames) for name in ("stand", "walk", "tantrum")},
          "fell" if sim.fallen() else "upright")


if __name__ == "__main__":
    main()
