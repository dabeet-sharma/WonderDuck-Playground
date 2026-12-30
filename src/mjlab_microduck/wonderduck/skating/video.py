"""Film a race, or one duck skating laps.

    uv run python -m mjlab_microduck.wonderduck.skating.video race.mp4 --seed 5011
"""

import argparse
from functools import lru_cache
import math
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .gait import JOINTS
from .race import RaceCfg, draw_places, race
from .rink import Rink, build_world
from .skates import wheel_names

FPS = 25  # Every second control step.
NAMES = ("Blue", "Pink", "Green", "Orange")
COLOURS = ((.13, .42, .95), (.95, .28, .55), (.15, .68, .35), (.98, .55, .08))
PIXELS_PER_METRE = 200
MARGIN = 3.5


def floor_image(track):
    """The painted rink, drawn once and used as the floor's texture."""
    half_x = track.straight / 2 + track.radius + track.half_width + MARGIN
    half_y = track.radius + track.half_width + MARGIN
    scale = PIXELS_PER_METRE
    size = round(2 * half_x * scale), round(2 * half_y * scale)
    image = Image.new("RGB", size, (52, 122, 104))
    draw = ImageDraw.Draw(image)

    def pixel(xy):
        return ((xy[0] + half_x) * scale, (half_y - xy[1]) * scale)

    def ring(offset, steps=720):
        return [pixel(track.point(s, offset)) for s in np.linspace(0, track.length, steps)]

    draw.polygon(ring(-track.half_width), fill=(196, 158, 116))
    # Planks, for a sense of speed.
    for index, x in enumerate(np.arange(-half_x, half_x, .12)):
        left, right = pixel((x, 0))[0], pixel((x + .12, 0))[0]
        shade = (204, 167, 124) if index % 2 else (190, 151, 109)
        draw.rectangle((left, 0, right, size[1]), fill=shade)
    outside = Image.new("L", size, 255)
    mask = ImageDraw.Draw(outside)
    mask.polygon(ring(-track.half_width), fill=0)
    mask.polygon(ring(track.half_width), fill=255)
    image.paste((52, 122, 104), mask=outside)
    for edge in (-track.half_width, track.half_width):  # Red and white kerbs.
        points = [pixel(track.point(s, edge)) for s in np.linspace(0, track.length, 121)]
        for index, (a, b) in enumerate(zip(points, points[1:])):
            draw.line((a, b), fill=(214, 52, 48) if index % 2 else (248, 248, 244), width=8)
    square = .05
    for row in range(3):  # Start line.
        for column in range(round(2 * track.half_width / square)):
            x, y = (row - 1.5) * square, -track.radius - track.half_width + column * square
            draw.rectangle((*pixel((x, y + square)), *pixel((x + square, y))),
                           fill=(20, 20, 20) if (row + column) % 2 else (250, 250, 250))
    return image, (half_x, half_y)


def add_scenery(spec, track):
    image, half = floor_image(track)
    pixels = np.asarray(image, dtype=np.uint8)
    texture = spec.add_texture(name="rink", type=mujoco.mjtTexture.mjTEXTURE_2D)
    texture.height, texture.width, texture.nchannel = pixels.shape
    texture.data = pixels.tobytes()
    material = spec.add_material(name="rink", reflectance=0., specular=.1, shininess=.1)
    layers = list(material.textures)
    layers[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = "rink"
    material.textures = layers
    ground = spec.geom("ground")
    ground.size, ground.material = (*half, .1), "rink"
    # The shadow area covers the whole rink: near its edge the floor gets speckles.
    spec.stat.extent, spec.visual.map.shadowclip = 2., 4.
    spec.visual.map.znear, spec.visual.map.zfar = .02, 12.
    spec.visual.rgba.haze = (.8, .9, .96, 1.)
    spec.worldbody.add_light(name="sun", pos=(-1.05, -1.5, 3), dir=(.35, .5, -1),
                             type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=(.75, .73, .7), castshadow=True)
    spec.visual.headlight.ambient = (.42, .42, .42)
    spec.visual.headlight.diffuse = (.35, .35, .35)
    spec.visual.quality.shadowsize = 8192
    for texture in list(spec.textures):  # The robot file brings a grey one.
        if texture.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            spec.delete(texture)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                           builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                           rgb1=(.55, .78, .95), rgb2=(.85, .94, 1.), width=256, height=1536)


class Stage:
    """Draws all ducks with one detailed robot model, which saves gigabytes of memory."""

    def __init__(self, track, width, height):
        spec = build_world(1, visual=True, customize=lambda s: add_scenery(s, track))
        spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
        self.model = spec.compile()
        self.renderer = mujoco.Renderer(self.model, height, width, max_geom=4000)
        self.option, self.perturb = mujoco.MjvOption(), mujoco.MjvPerturb()
        self.camera = mujoco.MjvCamera()
        joints = ["root_freejoint", *JOINTS, *wheel_names()]
        self.address = [int(self.model.joint("duck0_" + name).qposadr[0]) for name in joints]
        self.data = mujoco.MjData(self.model)
        self.sun = self.model.light("sun").id
        self.painted = frozenset(
            index for index in range(self.model.ngeom)
                        if "_skate_" in self.model.geom(index).name or "spoke" in self.model.geom(index).name
                        or self._is_blue(index))

    def _is_blue(self, index):
        material = self.model.geom_matid[index]
        return material >= 0 and "deep_blue" in self.model.material(int(material)).name

    def _pose(self, pose):
        self.data.qpos[self.address[0]:self.address[0] + 7] = pose[:7]
        self.data.qpos[self.address[1:]] = pose[7:]
        mujoco.mj_forward(self.model, self.data)
        self.data.light_xpos[self.sun] = self.camera.lookat + (-1.05, -1.5, 3.)

    def draw(self, poses, colours):
        scene = self.renderer.scene
        for number, (pose, colour) in enumerate(zip(poses, colours)):
            self._pose(pose)
            first = 0
            if number == 0:
                self.renderer.update_scene(self.data, self.camera, self.option)
            else:
                first = scene.ngeom
                mujoco.mjv_addGeoms(self.model, self.data, self.option, self.perturb,
                                    int(mujoco.mjtCatBit.mjCAT_DYNAMIC), scene)
            for index in range(first, scene.ngeom):
                geom = scene.geoms[index]
                if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid in self.painted:
                    geom.matid = -1
                    geom.rgba[:] = (*colour, 1.)
        return self.renderer.render()


def poses_of(rink):
    model, qpos = rink.model, rink.data.qpos
    result = []
    for index in range(rink.ducks):
        start = rink.root_q[index]
        joints = rink.joint_q[14 * index:14 * index + 14]
        wheels = [int(model.joint(name).qposadr[0]) for name in wheel_names(f"duck{index}_")]
        result.append(np.concatenate((qpos[start:start + 7], qpos[joints], qpos[wheels])))
    return result


@lru_cache(maxsize=None)
def font(size):
    import matplotlib
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"), size)


def scoreboard(image, info, cfg, scale):
    """Running order in the corner. The finishing time replaces the gap at the end."""
    order = sorted(range(len(info["progress"])), key=lambda i: (
        np.isnan(info["finish"][i]), np.nan_to_num(info["finish"][i]), -info["progress"][i]))
    draw = ImageDraw.Draw(image, "RGBA")
    unit = round(30 * scale)
    lap = min(cfg.laps, max(1, 1 + int(max(info["progress"]) // cfg.track.length)))
    draw.rounded_rectangle((unit * .6, unit * .6, unit * 8.6, unit * (2.4 + 1.25 * len(order))),
                           unit * .35, fill=(16, 22, 30, 205))
    draw.text((unit, unit * .85), f"Lap {lap}/{cfg.laps}", font=font(round(unit * .72)), fill="white")
    draw.text((unit * 8.2, unit * .85), f"{info['time']:.1f} s", font=font(round(unit * .72)),
              fill="white", anchor="ra")
    leader = info["progress"][order[0]]
    for place, i in enumerate(order):
        y = unit * (2.1 + 1.25 * place)
        colour = tuple(round(255 * c) for c in COLOURS[i])
        draw.ellipse((unit * 1.75, y + unit * .12, unit * 2.4, y + unit * .77), fill=colour)
        draw.text((unit, y), str(place + 1), font=font(round(unit * .72)), fill="white")
        draw.text((unit * 2.75, y), NAMES[i], font=font(round(unit * .72)), fill="white")
        if not np.isnan(info["finish"][i]):
            note = f"{info['finish'][i]:.1f} s"
        elif info["out"][i]:
            note = "out"
        else:
            note = "" if place == 0 else f"-{leader - info['progress'][i]:.1f} m"
        draw.text((unit * 8.2, y), note, font=font(round(unit * .62)), fill=(215, 222, 230),
                  anchor="ra")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--laps", type=int, default=2)
    parser.add_argument("--ducks", type=int, default=4, choices=(1, 2, 3, 4))
    parser.add_argument("--size", type=int, nargs=2, default=(1280, 720), metavar=("W", "H"))
    parser.add_argument("--policy", help="a trained policy (ONNX) instead of the written gait")
    parser.add_argument("--stills", type=float, nargs="*", help="Only write PNGs at these times")
    args = parser.parse_args()
    width, height = args.size
    cfg, frames = RaceCfg(laps=args.laps), []

    def record(rink, info):
        if round(info["time"] * 50) % 2 == 0:
            frames.append((poses_of(rink), info))

    result = race(Rink(args.ducks), args.seed, cfg, [args.policy] * args.ducks if args.policy else None,
                  places=draw_places(args.seed, args.ducks), on_step=record)
    print(result)
    stage = Stage(cfg.track, width, height)
    camera, focus, spin, reach = stage.camera, None, None, None
    ffmpeg = None
    if args.stills is None:
        ffmpeg = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "21",
             "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output)],
            stdin=subprocess.PIPE)
    wanted = {round(t * FPS) for t in args.stills or ()}
    for number, (poses, info) in enumerate(frames):
        # Follow the ducks still racing, from the inside of the track.
        racing = [i for i in range(args.ducks) if not info["out"][i]] or list(range(args.ducks))
        points = np.array([poses[i][:2] for i in racing])
        middle = (points.min(0) + points.max(0)) / 2
        size = float(np.linalg.norm(points.max(0) - points.min(0)))
        view = math.atan2(middle[1], middle[0] * cfg.track.radius / (cfg.track.radius + cfg.track.straight / 2))
        if focus is None:
            focus, spin, reach = middle, view, size
        focus = focus + .06 * (middle - focus)
        spin += .05 * math.remainder(view - spin, 2 * math.pi)
        reach += .04 * (size - reach)
        camera.lookat[:] = (*focus, .08)
        camera.azimuth = math.degrees(spin) + 20.
        camera.elevation = -17.
        camera.distance = float(np.clip(.85 + .85 * reach, 1.1, 3.6))
        if ffmpeg is None and number not in wanted:
            continue
        image = Image.fromarray(stage.draw(poses, COLOURS))
        if args.ducks > 1:
            scoreboard(image, info, cfg, height / 800)
        if ffmpeg is None:
            image.save(args.output.with_name(f"{args.output.stem}_{number / FPS:.1f}.png"))
        else:
            ffmpeg.stdin.write(np.asarray(image).tobytes())
    if ffmpeg:
        ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main()
