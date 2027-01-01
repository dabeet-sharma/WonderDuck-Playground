"""Film one whole trip with the flight jacket, drawn with the robot's detailed appearance and the rig as designed.

    python hardware/flight-jacket/sim/video.py sitstand.onnx trip.mp4 --seed 3002 --poses trip.npz

The trip is simulated first and its poses saved to --poses; when that file exists already, it is only drawn. Simulating
needs about 3 GB of memory and drawing about 5 GB, so on a small machine run it twice. Needs ffmpeg, and MUJOCO_GL=egl
or osmesa on a machine without a screen. rig_mesh.npz holds the drawn parts, exported from ../source.
"""

import argparse
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

FPS, EVERY = 25, 16                 # one picture for every 16th physics step of 2.5 ms
GIF_FASTER = 2                      # the GIF runs this much faster than the film, to stay short
GIF_LEAD = 10.                      # seconds of the walk to the rig that the GIF keeps
MESH = Path(__file__).resolve().parent / "rig_mesh.npz"
CAPTIONS = ("Finds the rig with its camera and backs in", "Sits down into the seat",
            "A pin through its tail locks it in", "Flies on three fans", "Lands, and the lock opens",
            "Stands up and walks away")


def record(sit_policy, seed, path):
    from rig_physics import Duck
    from trip import trip
    duck, poses, fans = Duck(sit_policy), [], []

    def watch(duck):
        if round(duck.data.time / duck.model.opt.timestep) % EVERY == 0:
            poses.append(duck.data.qpos.copy())
            fans.append(np.zeros(3) if duck.flight is None else duck.flight.thrust / duck.flight.mass / 9.81)

    result = trip(duck, seed, watch=watch)
    print(result)
    names = [duck.model.joint(i).name for i in range(duck.model.njnt)]
    np.savez_compressed(path, poses=np.array(poses), fans=np.array(fans), names=np.array(names),
                        address=duck.model.jnt_qposadr.copy(), step=duck.model.opt.timestep)


def visual_model(width, height):
    import mujoco
    from rig_physics import FAN_Z, FANS, FLOOR, PIN_TRAVEL, PIN_X, PIN_Z, SEATED_X, dock
    from mjlab_microduck.wonderduck.robot.resources import ROBOT_DIRECTORY

    spec = mujoco.MjSpec.from_file(str(ROBOT_DIRECTORY / "mujoco/scene_visual.xml"))
    rig = spec.worldbody.add_body(name="rig")
    rig.add_freejoint(name="rig_free")
    pin = rig.add_body(name="pin", pos=[PIN_X, 0, PIN_Z])
    pin.add_joint(name="pin", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, -1, 0])
    for body in (rig, pin):
        body.mass, body.inertia, body.explicitinertial = .1, [1e-4] * 3, True
    trunk = spec.body("trunk_base")
    drawn = dict(type=mujoco.mjtGeom.mjGEOM_MESH, contype=0, conaffinity=0, mass=0)
    parts = np.load(MESH)
    for i, (name, colour) in enumerate(zip(parts["names"], parts["colours"])):
        points, host = parts[f"v{i}"].astype(float), rig
        if "prop" in name:
            continue                                    # spinning propellers are drawn as discs below
        if name == "pin":                               # drawn locked; the joint's zero is the open position
            points, host = points - (PIN_X, -PIN_TRAVEL, PIN_Z), pin
        if name == "loop":                              # drawn where it is when the duck sits; it belongs to the duck
            points, host = points - (SEATED_X, 0, FLOOR + dock.SEAT_Z), trunk
        spec.add_mesh(name=f"part_{i}", uservert=points.ravel(), userface=parts[f"f{i}"].ravel())
        host.add_geom(meshname=f"part_{i}", rgba=[int(colour[k:k + 2], 16) / 255 for k in (1, 3, 5)] + [1], **drawn)
    for name, points in dock.tail_solids().items():
        spec.add_mesh(name=f"tail_{name}", uservert=np.asarray(points, float).ravel())
        trunk.add_geom(meshname=f"tail_{name}", rgba=(.88, .48, .12, 1), **drawn)
    for i, radius in enumerate((.089, .089, .064)):
        rig.add_geom(name=f"disc_{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[FANS[i][0], FANS[i][1], FAN_Z + .001],
                     size=[radius, .002, 0], rgba=(.95, .6, .15, 0), contype=0, conaffinity=0, mass=0)
    # Shadows drawn by hand: the scene's own came out striped with a camera this far back.
    for light in spec.lights:
        light.castshadow = False
    for name, size in (("shade_rig", (.17, .42, .0004)), ("shade_tail", (.09, .09, .0004)), ("shade_duck", (.07, .06, .0004))):
        spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=size, rgba=(0, 0, 0, .3),
                                contype=0, conaffinity=0)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    return spec.compile()


def captions(poses, fans, pin, trunk_z):
    """The index of the caption for every picture, from what the recording shows."""
    stage, flown, out = 0, False, []
    for pose, fan in zip(poses, fans):
        flying, locked, low = fan.any(), pose[pin] > .002, pose[trunk_z] < .09
        flown = flown or flying
        if flying:
            stage = 3
        elif flown:
            stage = 5 if stage == 5 or not (locked or low) else 4
        else:
            stage = 2 if locked else 1 if low else 0
        out.append(stage)
    return out


def draw(path, output, width, height, gif, still):
    import cv2
    import mujoco

    saved = np.load(path)
    poses, fans = saved["poses"], saved["fans"]
    source = dict(zip(saved["names"], saved["address"]))
    model = visual_model(width, height)
    data = mujoco.MjData(model)
    span = lambda i: np.arange(7 if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE else 1)      # noqa: E731
    take = np.concatenate([source[model.joint(i).name] + span(i) for i in range(model.njnt)])
    put = np.concatenate([model.jnt_qposadr[i] + span(i) for i in range(model.njnt)])
    rig, trunk = source["rig_free"], source[model.joint(0).name]
    stages = np.array(captions(poses, fans, source["pin"], trunk + 2))
    discs = [model.geom(f"disc_{i}").id for i in range(3)]
    speed = EVERY * float(saved["step"]) * FPS
    note = f"simulation, {speed:g}x speed"

    # Three shots from a camera that stands still, so that the rig is seen to leave the ground: getting in, the
    # flight, and getting out. Each looks at the middle of what happens in it, from far enough to hold all of it.
    shots, shot_of = [], np.digitize(stages, [3, 5])           # 0: up to the lock, 1: flight and unlocking, 2: leaving
    for shot in range(3):
        rows = poses[shot_of == shot] if (shot_of == shot).any() else poses[-1:]
        points = np.vstack([rows[:, rig:rig + 3], rows[:, trunk:trunk + 3]])
        low, high = points.min(0), points.max(0)
        view = mujoco.MjvCamera()
        view.azimuth, view.elevation = 128., -14.
        view.lookat[:] = (low + high) / 2 + (0, 0, .05)
        view.distance = 1.15 + .62 * float(np.linalg.norm((high - low)[:2]))
        if shot == 1:                                           # the rig flies toward the camera
            way = rows[-1, rig:rig + 2] - rows[0, rig:rig + 2]
            view.azimuth, view.elevation = math.degrees(math.atan2(way[1], way[0])) + 160., -12.
            view.lookat[2] = .35
            view.distance = 1.55 + .75 * float(np.linalg.norm(way))
        shots.append(view)
    close = mujoco.MjvCamera()                                  # for the one picture of the flight
    close.azimuth, close.elevation, close.distance = 128., -10., 1.45

    shades = {name: model.geom(name).id for name in ("shade_rig", "shade_tail", "shade_duck")}

    def picture(i, renderer, view):
        data.qpos[put] = poses[i][take]
        mujoco.mj_forward(model, data)
        rig_at, rig_turn = data.xpos[model.body("rig").id], data.xmat[model.body("rig").id].reshape(3, 3)
        yaw = math.atan2(rig_turn[1, 0], rig_turn[0, 0])
        for name, at in (("shade_rig", rig_at + rig_turn @ (-.03, 0, 0)), ("shade_tail", rig_at + rig_turn @ (-.335, 0, 0)),
                         ("shade_duck", data.xpos[model.body("trunk_base").id])):
            geom = shades[name]
            model.geom_pos[geom] = at[0], at[1], .003
            model.geom_quat[geom] = math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)
            model.geom_rgba[geom][3] = max(.25, .5 - .25 * float(at[2]))      # fainter the higher it flies
        for geom, throttle in zip(discs, fans[i]):
            model.geom_rgba[geom][3] = float(np.clip(throttle * 1.5, 0, .55))
        renderer.update_scene(data, view)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        return renderer.render().copy()

    def ffmpeg(size, extra):
        return subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                 f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "-", *extra], stdin=subprocess.PIPE)

    film = ffmpeg((width, height), ["-c:v", "libx264", "-crf", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                                    str(output)])
    small = gif and ffmpeg((300, 200), [
        "-filter_complex", f"setpts=PTS/{GIF_FASTER},fps=10,split[a][b];[a]palettegen=max_colors=80[p];"
        "[b][p]paletteuse=dither=bayer:bayer_scale=4", str(gif)])
    # The GIF leaves out most of the walk to the rig, to stay small.
    seated = int(np.argmax(stages >= 1)) if (stages >= 1).any() else 0
    gif_from = max(0, seated - round(GIF_LEAD * FPS / speed))
    scale = height / 720
    with mujoco.Renderer(model, height, width) as renderer:
        for i in range(len(poses)):
            image = picture(i, renderer, shots[shot_of[i]])
            if small and i >= gif_from:
                side = round(height * 1.5)                      # the middle of the picture, 3 : 2
                crop = cv2.resize(image[:, (width - side) // 2:(width + side) // 2], (300, 200),
                                  interpolation=cv2.INTER_AREA)
                cv2.rectangle(crop, (0, 178), (300, 200), (20, 22, 26), -1)
                cv2.putText(crop, f"simulation, {speed * GIF_FASTER:g}x speed", (6, 193), cv2.FONT_HERSHEY_SIMPLEX,
                            .42, (245, 245, 245), 1, cv2.LINE_AA)
                small.stdin.write(np.ascontiguousarray(crop).tobytes())
            cv2.rectangle(image, (0, height - round(64 * scale)), (width, height), (20, 22, 26), -1)
            cv2.putText(image, CAPTIONS[stages[i]], (round(28 * scale), height - round(22 * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, .95 * scale, (245, 245, 245), max(1, round(2 * scale)), cv2.LINE_AA)
            cv2.putText(image, note, (width - round(330 * scale), height - round(24 * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, .7 * scale, (170, 175, 180), 1, cv2.LINE_AA)
            film.stdin.write(image.tobytes())
            if still and stages[i] == 3 and fans[i].sum() > .9 and poses[i][rig + 2] > .6:
                close.lookat[:] = .5 * (poses[i][rig:rig + 3] + poses[i][trunk:trunk + 3]) + (0, 0, -.12)
                cv2.imwrite(str(still), picture(i, renderer, close)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
                still = None
    for process in (film, small):
        if process:
            process.stdin.close()
            if process.wait():
                raise SystemExit("ffmpeg failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sit_policy", type=Path, help="Hiwonder's sitstand.onnx")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=3002)
    parser.add_argument("--poses", type=Path, default=Path("flight_jacket_trip.npz"))
    parser.add_argument("--size", type=int, nargs=2, default=(1280, 720), metavar=("W", "H"))
    parser.add_argument("--gif", type=Path, help="also save a 300 x 200 GIF")
    parser.add_argument("--still", type=Path, help="also save one picture from the flight")
    args = parser.parse_args()
    if not args.poses.exists():
        record(args.sit_policy, args.seed, args.poses)
    draw(args.poses, args.output, *args.size, args.gif, args.still)


if __name__ == "__main__":
    main()
