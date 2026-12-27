"""Film a race with the robot's detailed appearance and the kart's printed parts.

    MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.kart.video race.mp4 --rival --seed 0 --seconds 24

Needs ffmpeg and about 2 GB of memory. Use MUJOCO_GL=osmesa on a machine without a GPU.
"""

import argparse
import math
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .race import LANE_GAP, Race
from .simulate import World

FPS, INSET = 25, (150, 200)


def chase(second):
    """(distance, elevation, degrees round from behind the kart) of the camera: from the front first, then behind."""
    share = np.clip((second - 3.) / 2.5, 0., 1.)
    share = share * share * (3 - 2 * share)
    return .75 + .75 * share, -16. - 12. * share, 205. - 180. * share


def draw(frame, eye, pedals, mode):
    picture = Image.fromarray(frame)
    pen = ImageDraw.Draw(picture)
    width, height = picture.size
    x, y = width - INSET[0] - 20, 20
    for box in ((x - 10, y - 10, width - 10, y + INSET[1] + 34), (12, height - 196, 212, height - 14)):
        pen.rounded_rectangle(box, 8, fill="#262a30")
    pen.rectangle((x - 3, y - 3, x + INSET[0] + 2, y + INSET[1] + 2), fill="white")
    picture.paste(Image.fromarray(eye), (x, y))
    pen.text((x, y + INSET[1] + 8), "what the duck sees", fill="white", font_size=15)
    for i, (name, value) in enumerate(zip(("left foot", "right foot"), pedals)):
        left, top = 24 + 92 * i, height - 150
        pen.rectangle((left, top, left + 66, top + 100), outline="white", width=2)
        pen.rectangle((left + 5, top + 5 + round(90 * (1 - value)), left + 61, top + 95), fill="#f5c518")
        pen.text((left, top + 106), name, fill="white", font_size=15)
    pen.text((24, height - 184), mode, fill="white", font_size=20)
    return np.asarray(picture)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=24.)
    parser.add_argument("--rival", action="store_true")
    parser.add_argument("--still", type=float, action="append", help="write only the picture at this second, as OUTPUT-N.png")
    parser.add_argument("--size", type=int, nargs=2, default=(1280, 720), metavar=("W", "H"))
    args = parser.parse_args()
    width, height = args.size
    race, poses, notes = Race(args.seed, paces=(1., .65) if args.rival else (1.,)), [], []

    def record(race):
        if race.tick % 2 == 0:
            command = race.commands[0]
            poses.append(race.world.data.qpos.copy())
            notes.append((race.world.karts[0].pose, (command.left, command.right), command.mode))

    print(race.run(99, args.seconds, record))
    lines = [race.track.points, race.track.beside(LANE_GAP).points]
    setups = [kart.setup for kart in race.world.karts]
    race.close()
    world = World(setups, lines, size=(width, height), looks=True, learn=False)
    model, data, kart = world.model, world.data, world.karts[0]
    if model.nq != len(poses[0]):
        raise ValueError("the shown and the simulated model have different joints")
    big, small = mujoco.Renderer(model, height, width), mujoco.Renderer(model, INSET[1], INSET[0])
    small.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    camera, focus, heading, seen = mujoco.MjvCamera(), None, None, None
    ffmpeg = None if args.still else subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output)],
        stdin=subprocess.PIPE)
    wanted = {round(second * FPS) for second in args.still or ()}
    for i, (pose, (place, pedals, mode)) in enumerate(zip(poses, notes)):
        target, yaw = np.array([*place[:2], .10]), place[2]
        focus = target if focus is None else focus + .15 * (target - focus)
        heading = yaw if heading is None else heading + .06 * ((yaw - heading + math.pi) % (2 * math.pi) - math.pi)
        if args.still and i not in wanted:
            continue
        camera.distance, camera.elevation, round_ = chase(i / FPS)
        camera.azimuth, camera.lookat[:] = math.degrees(heading) + round_, focus
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        big.update_scene(data, camera)
        frame = big.render()
        if seen is None or i % 2 == 0 or args.still:
            small.update_scene(data, kart.eye)
            seen = small.render()
        frame = draw(frame, seen, pedals, mode)
        if args.still:
            Image.fromarray(frame).save(args.output.with_name(f"{args.output.stem}-{i / FPS:g}.png"))
        else:
            ffmpeg.stdin.write(frame.tobytes())
    if ffmpeg:
        ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main()
