"""Film a whole ride: the WonderDuck pumps, brakes, is lifted off and stands by itself.

    MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.swing.video swing.mp4

Without a GPU, use MUJOCO_GL=osmesa. It then takes several minutes.
"""

import argparse
from pathlib import Path
import tempfile

import mujoco
import numpy as np

from . import skill
from .model import ANCHOR_HEIGHT, CORDS, RAIL_HEIGHT, SEAT_PARTS, SIDE
from .rehearse import FIRST_SEED, ride
from .simulate import build_swing_spec
from ..robot.resources import VISUAL_SCENE_XML


def _add_empty_seat(spec):
    """A second seat with its cords, to leave behind when the duck is lifted off."""
    seat = spec.worldbody.add_body(name="empty_seat", mocap=True)
    look = dict(contype=0, conaffinity=0, group=5)
    for part in SEAT_PARTS.values():
        seat.add_geom(rgba=(0.95, 0.35, 0.2, 1), **look, **part)
    height = ANCHOR_HEIGHT - spec.body("trunk_base").pos[2]
    for x, y in CORDS.values():
        top = (-spec.body("trunk_base").pos[0], SIDE if y > 0 else -SIDE, height)
        seat.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=(0.0014,), rgba=(0.92, 0.87, 0.7, 1),
                      fromto=(x, y, RAIL_HEIGHT, *top), **look)


def render(motion, width, height):
    """``motion`` has a row per frame: qpos, then whether the duck is off the seat."""
    spec = build_swing_spec(VISUAL_SCENE_XML, display=True)
    _add_empty_seat(spec)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    model = spec.compile()
    data, camera, option = mujoco.MjData(model), mujoco.MjvCamera(), mujoco.MjvOption()
    option.sitegroup[:] = 0
    worn = [model.geom(name).id for name in SEAT_PARTS]
    camera.lookat[:] = [0.15, 0, 0.40]
    camera.distance, camera.elevation, camera.azimuth = 1.45, -8, 140
    last_seated = motion[np.flatnonzero(motion[:, -1] == 0)[-1]]
    with mujoco.Renderer(model, height, width) as renderer:
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        for *qpos, off in motion:
            option.geomgroup[:] = [1, 1, 1, 0, 0, off]
            option.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = not off
            model.geom_rgba[worn, 3] = 1 - off
            data.mocap_pos[0], data.mocap_quat[0] = last_seated[:3], last_seated[3:7]
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera, option)
            yield renderer.render()


def main():
    import mediapy

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--seconds", type=float, default=14.0, help="how long to pump before braking")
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
