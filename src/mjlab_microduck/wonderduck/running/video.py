"""Film the WonderDuck running, with its walk beside it.

    MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.running.video running.mp4

Without a GPU, use MUJOCO_GL=osmesa. Needs ffmpeg and about 5 GB of memory.
"""

import argparse
from pathlib import Path
import subprocess

import mujoco
import numpy as np

from ..robot.resources import VISUAL_SCENE_XML
from .evaluate import FIRST_SEED, POLICY, run
from .fastsim import WALKING

FPS = 50  # One frame per control step.
LANE = 0.45  # Metres between the two ducks.


def coarsen(spec, cell=.001):
    """Merge mesh points closer than ``cell`` metres. It looks the same and draws many times faster."""
    model = spec.compile()
    for mesh in list(spec.meshes):
        index = model.mesh(mesh.name).id
        start, first = model.mesh_vertadr[index], model.mesh_faceadr[index]
        points = model.mesh_vert[start:start + model.mesh_vertnum[index]]
        faces = model.mesh_face[first:first + model.mesh_facenum[index]]
        turn = np.zeros(9)
        mujoco.mju_quat2Mat(turn, model.mesh_quat[index])
        points = points @ turn.reshape(3, 3).T + model.mesh_pos[index]
        _, keep, group = np.unique(np.round(points / cell).astype(int), axis=0,
                                   return_index=True, return_inverse=True)
        faces = group.ravel()[faces]
        whole = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
        if whole.sum() < 20:
            continue
        name = f"{mesh.name}_coarse"
        spec.add_mesh(name=name, uservert=points[keep].ravel(), userface=faces[whole].ravel(),
                      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        for geom in spec.geoms:
            if geom.meshname == mesh.name:
                geom.meshname = name
        spec.delete(mesh)


def stage(width, height, metres):
    """The detailed robot, a distance mark every half metre and a finish line."""
    spec = mujoco.MjSpec.from_file(str(VISUAL_SCENE_XML))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    coarsen(spec)
    for index in range(int(metres * 2) + 1):
        whole = index % 2 == 0
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX, pos=[index / 2, LANE / 2, .0004],
            size=[.008 if whole else .003, LANE * 1.2, .0004], contype=0, conaffinity=0,
            rgba=[1, .8, .1, 1] if whole else [.9, .9, .9, 1])
    return spec.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--speed", type=float, default=1.6)
    parser.add_argument("--seconds", type=float, default=7.)
    parser.add_argument("--slow", type=float, default=1., help="seconds to repeat four times slower; 0 for none")
    parser.add_argument("--size", type=int, nargs=2, default=(960, 540), metavar=("W", "H"))
    args = parser.parse_args()
    width, height = args.size
    runner, walker = [], []
    # It stops for the last three seconds.
    print("run ", run(args.policy, "stop", args.seed, speed=args.speed, seconds=args.seconds, record=runner))
    print("walk", run(WALKING, "straight", args.seed, speed=.4, seconds=args.seconds, record=walker))
    count = min(len(runner), len(walker))
    # Film both ducks with one model: draw it twice and keep the second duck's shapes.
    model = stage(width, height, runner[-1][0] + 2)
    data, other = mujoco.MjData(model), mujoco.MjData(model)
    option = mujoco.MjvOption()
    option.sitegroup[:] = 0
    camera = mujoco.MjvCamera()
    order = [(index, False) for index in range(count)]
    if args.slow:
        first = round(1.5 * FPS)
        order += [(index / 4, True) for index in range(4 * first, 4 * first + round(4 * args.slow * FPS))]
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "21", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(args.output)], stdin=subprocess.PIPE)

    def pose(motion, at):
        low = min(int(at), len(motion) - 2)
        part, a, b = at - low, motion[low], motion[low + 1]
        value = (1 - part) * a + part * b
        value[3:7] /= np.linalg.norm(value[3:7])
        return value

    with mujoco.Renderer(model, height, width, max_geom=4000) as renderer:
        for at, slow in order:
            data.qpos[:] = pose(runner, at)
            mujoco.mj_forward(model, data)
            other.qpos[:] = pose(walker, at)
            other.qpos[1] += LANE
            mujoco.mj_forward(model, other)
            x = data.qpos[0]
            if slow:
                camera.lookat[:] = [x + .02, data.qpos[1], .1]
                camera.distance, camera.elevation, camera.azimuth = .62, -8, 90
            else:
                camera.lookat[:] = [x - .05, LANE / 3, .08]
                camera.distance, camera.elevation, camera.azimuth = 1.25, -17, 62
            renderer.update_scene(data, camera, option)
            if not slow:
                mujoco.mjv_addGeoms(model, other, option, mujoco.MjvPerturb(),
                                    mujoco.mjtCatBit.mjCAT_DYNAMIC, renderer.scene)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            ffmpeg.stdin.write(renderer.render().tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main()
