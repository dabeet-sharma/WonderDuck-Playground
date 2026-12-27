"""Film a whole ride: the WonderDuck pumps its swing and brakes until it is nearly still.

    MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.swing.video swing.mp4

Without a GPU, use MUJOCO_GL=osmesa. It then takes several minutes.
"""

import argparse
from pathlib import Path
import tempfile

import mujoco
import numpy as np

from . import skill
from .rehearse import FIRST_SEED, ride
from .simulate import build_swing_spec
from ..robot.resources import VISUAL_SCENE_XML


def render(motion, width, height):
    spec = build_swing_spec(VISUAL_SCENE_XML, display=True)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    model = spec.compile()
    data, camera, option = mujoco.MjData(model), mujoco.MjvCamera(), mujoco.MjvOption()
    option.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    option.sitegroup[:] = 0
    camera.lookat[:] = [0, 0, 0.42]
    camera.distance, camera.elevation, camera.azimuth = 1.3, -6, 140
    with mujoco.Renderer(model, height, width) as renderer:
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        for qpos in motion:
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera, option)
            yield renderer.render()


def main():
    import mediapy

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--seconds", type=float, default=22.0, help="how long to pump before braking")
    parser.add_argument("--size", type=int, nargs=2, default=(960, 720))
    args = parser.parse_args()
    motion = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "swing.onnx"
        skill.build(path)
        print(ride(path, args.seed, args.seconds, record=motion))
    motion = np.array(motion)[::2]  # 50 Hz control, 25 frames per second.
    args.path.parent.mkdir(parents=True, exist_ok=True)
    with mediapy.VideoWriter(str(args.path), shape=(args.size[1], args.size[0]), fps=25) as writer:
        for frame in render(motion, *args.size):
            writer.add_image(frame)


if __name__ == "__main__":
    main()
