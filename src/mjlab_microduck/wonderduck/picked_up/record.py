"""Film the reaction in simulation.

    MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.picked_up.record picked-up.mp4

``--sounds`` takes ``assets/prompt-sounds`` from Hiwonder/wonderduck, the duck
sounds that the robot plays. Without it the video is silent. Needs ``ffmpeg``,
6 GB of memory for the detailed shell, and a few minutes without a GPU.
"""

import argparse
import json
import math
from pathlib import Path
import random
import subprocess
import tempfile
import wave

import mujoco
import numpy as np
import onnx
from PIL import Image, ImageDraw, ImageFont

from .evaluate import DETECTOR
from .reaction import AngryDuck
from .simulate import CONTROL_DT, PickUpSimulation
from .tantrum import build

SCENE = Path(__file__).resolve().parents[1] / "robot/wonderduck/mujoco/scene_visual.xml"
FPS = 25
SIZE = (1280, 720)
COLOURS = {"calm": (120, 220, 170), "mad": (255, 90, 70), "sulking": (255, 190, 80)}
MOUTH_OPENING = .45  # radians


def rounded(share):
    share = min(1., max(0., share))
    return share * share * (3. - 2. * share)


def person(simulation, time):
    """Lift the standing robot, put it back, then interrupt its walk."""
    hand, step = simulation.hand, round(time / CONTROL_DT)
    for start, up, height, tilt in ((2., 5., .17, (.12, -.15, .3)), (11., 4., .20, (-.1, .1, -.3))):
        if step == round((start - .5) / CONTROL_DT):
            simulation.set_velocity((0., 0., 0.) if start < 5. else simulation.target_velocity)
        if step == round(start / CONTROL_DT):
            hand.grab()
        if start <= time < start + up + 1.3:
            if time >= start + 1.:
                simulation.set_velocity((0., 0., 0.))
            share = rounded((time - start) / .7) - rounded((time - start - up) / 1.1)
            hand.offset[:] = [.012 * share * math.sin(3. * time), 0., height * share - .004 * (time > start + up + 1.)]
            hand.tilt[:] = np.array(tilt) * share
        if step == round((start + up + 1.3) / CONTROL_DT):
            hand.release()
    if step == round(9. / CONTROL_DT):
        simulation.set_velocity((.25, 0., 0.))


class Display:
    """The robot with its coloured shell and a beak that opens. The simulation has neither."""

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = SIZE
        self.model.vis.quality.shadowsize = 2048
        self.model.light_castshadow[1:] = 0
        self.data = mujoco.MjData(self.model)
        self.mouth = self.model.body("mouth").id
        self.closed = self.model.body_quat[self.mouth].copy()
        self.renderer = mujoco.Renderer(self.model, SIZE[1], SIZE[0])
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        self.camera = mujoco.MjvCamera()
        self.camera.distance, self.camera.azimuth, self.camera.elevation = .72, 145., -10.
        self.large, self.small = ImageFont.load_default(34), ImageFont.load_default(20)

    def picture(self, frame):
        turn = np.zeros(4)
        mujoco.mju_axisAngle2Quat(turn, np.array([0., 1., 0.]), MOUTH_OPENING * frame["mouth"])
        mujoco.mju_mulQuat(self.model.body_quat[self.mouth], self.closed, turn)
        self.data.qpos[:] = frame["qpos"]
        mujoco.mj_forward(self.model, self.data)
        self.camera.lookat[:] = [*frame["look"], .20]
        self.renderer.update_scene(self.data, self.camera)
        if frame["held"]:
            self.draw_hand()
        picture = Image.fromarray(self.renderer.render())
        draw = ImageDraw.Draw(picture)
        draw.text((40, 32), f"Mood: {frame['mood']}", font=self.large, fill=COLOURS[frame["mood"]])
        draw.text((40, 76), "held" if frame["held"] else "on its own feet", font=self.small, fill=(20, 40, 50))
        draw.text((40, SIZE[1] - 48), "Simulation", font=self.small, fill=(170, 190, 200))
        return picture

    def draw_hand(self):
        """Show the simulated grip as two fingers that reach the trunk from behind."""
        body, scene = self.model.body("trunk_base").id, self.renderer.scene
        centre, rotation = self.data.xpos[body], self.data.xmat[body].reshape(3, 3)
        for side in (-1., 1.):
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                                np.array([.95, .75, .62, 1.], np.float32))
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, .012,
                                 centre + rotation @ np.array([.015, side * .052, .025]),
                                 centre + rotation @ np.array([-.13, side * .075, .07]))
            scene.ngeom += 1


def film(frames, path):
    display = Display()
    encoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % SIZE, "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", str(path)],
        stdin=subprocess.PIPE)
    for frame in frames:
        encoder.stdin.write(display.picture(frame).tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("ffmpeg failed")


def perform(seconds, skill):
    """Simulate the scene and return its frames and the times of the shouts."""
    simulation = PickUpSimulation(skill=skill, randomize=False)
    duck = AngryDuck(json.loads(DETECTOR.read_text()), seed=0)
    frames, shouts, look = [], [], np.zeros(2)
    for step in range(round(seconds / CONTROL_DT)):
        time = step * CONTROL_DT
        person(simulation, time)
        simulation.step()
        commands = duck.update(simulation.telemetry())
        simulation.request(commands)
        shouts += [time for method, _ in commands if method == "robot.sound"]
        if step % round(1. / CONTROL_DT / FPS) == 0:
            look += .06 * (simulation.data.xpos[simulation.trunk][:2] - look)
            frames.append({"qpos": simulation.data.qpos.copy(), "mouth": simulation.mouth, "look": look.copy(),
                           "held": simulation.hand.holding, "mood": duck.mood})
    return frames, shouts


def soundtrack(path, folder, shouts, seconds):
    clips = []
    for clip in sorted(folder.glob("duck*.wav")):
        with wave.open(str(clip)) as source:
            if source.getsampwidth() != 2:
                raise ValueError(f"{clip} is not 16-bit audio")
            rate = source.getframerate()
            audio = np.frombuffer(source.readframes(source.getnframes()), np.int16)
            clips.append((rate, audio.reshape(-1, source.getnchannels()).mean(1)))
    rate = clips[0][0]
    track, choose = np.zeros(int(seconds * rate)), random.Random(0)
    for time in shouts:
        clip_rate, audio = choose.choice(clips)
        audio = np.interp(np.arange(0, len(audio), clip_rate / rate), np.arange(len(audio)), audio)
        start = int(time * rate)
        audio = audio[:len(track) - start]
        track[start:start + len(audio)] = audio  # a new shout cuts off the last one
    with wave.open(str(path), "wb") as target:
        target.setparams((1, 2, rate, 0, "NONE", ""))
        target.writeframes(track.astype(np.int16).tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--sounds", type=Path)
    parser.add_argument("--seconds", type=float, default=18.5)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        onnx.save(build(), folder / "tantrum.onnx")
        frames, shouts = perform(args.seconds, str(folder / "tantrum.onnx"))
        film(frames, folder / "silent.mp4")
        audio = []
        if args.sounds:
            soundtrack(folder / "sound.wav", args.sounds, shouts, args.seconds)
            audio = ["-i", str(folder / "sound.wav"), "-c:a", "aac", "-b:a", "96k"]
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(folder / "silent.mp4"), *audio,
                        "-c:v", "copy", "-movflags", "+faststart", str(args.output)], check=True)


if __name__ == "__main__":
    main()
