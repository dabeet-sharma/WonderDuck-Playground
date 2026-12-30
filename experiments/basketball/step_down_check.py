"""Check the step-down from the basketball in the fast simulator.

    uv run python experiments/basketball/step_down_check.py --json experiments/basketball/eval/step_down.json
    MUJOCO_GL=egl uv run python experiments/basketball/step_down_check.py --video step-down.mp4

Every trial starts at a moment recorded from the trained ball policies, on a
random robot. The step-down policy runs for 1.5 s, then Hiwonder's standing
policy for 2.5 s. "switch" skips the step-down and goes straight to standing.
"""

import argparse
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np
import onnxruntime as ort

from mjlab_microduck.wonderduck.ball_dismount.scene import add_ball
from mjlab_microduck.wonderduck.ball_dismount.task import AFTER, SKILL, DismountTask
from mjlab_microduck.wonderduck.robot.resources import VISUAL_SCENE_XML
from mjlab_microduck.wonderduck.running.video import coarsen

POLICY = Path(__file__).resolve().parents[2] / "policies/basketball/down.onnx"


def run(policy, seed, count, record=None):
    """Play ``count`` trials. Without a policy the standing policy takes over at once."""
    task = DismountTask(count, seed=seed, skill=SKILL if policy else 0)
    session = ort.InferenceSession(str(policy)) if policy else None
    done, stood = np.zeros(count, bool), np.zeros(count, bool)
    knock, landing = np.zeros(count), np.zeros(count)
    for _ in range(SKILL + AFTER + 1):
        seen = task.observe()[0]
        action = np.zeros((count, 14))
        if session:
            action = np.concatenate([session.run(None, {"obs": row[None]})[0] for row in seen])
        if record is not None:
            record.append(task.pool.qpos[0].copy())
        _, failed, ended, _ = task.step(action)
        new = (failed | ended) & ~done
        stood |= ended & ~done
        knock, landing = np.where(new, task.knock, knock), np.where(new, task.landing, landing)
        done |= failed | ended
        if done.all():
            break
    return dict(
        trials=count, standing_at_the_end=int(stood.sum()), median_knock_n=round(float(np.median(knock)), 1),
        knock_9_in_10_below_n=round(float(np.percentile(knock, 90)), 1), hardest_knock_n=round(float(knock.max()), 1),
        median_foot_landing_n=round(float(np.median(landing)), 1), hardest_foot_landing_n=round(float(landing.max()), 1))


def film(policy, seed, path, size=(960, 640)):
    motion = []
    print(run(policy, seed, 1, record=motion))
    width, height = size
    spec = mujoco.MjSpec.from_file(str(VISUAL_SCENE_XML))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    coarsen(spec)  # Fewer triangles, so that a processor can draw it.
    add_ball(spec)
    model = spec.compile()
    data, option, camera = mujoco.MjData(model), mujoco.MjvOption(), mujoco.MjvCamera()
    option.sitegroup[:] = 0
    places = np.array(motion)[:, :2]
    camera.lookat[:] = [*(places.min(0) + places.max(0)) / 2, 0.15]
    camera.distance, camera.elevation, camera.azimuth = 1.1, -9, 110
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
         "-r", "25", "-i", "-", "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    with mujoco.Renderer(model, height, width) as renderer:
        for qpos in [motion[0]] * 12 + motion[::2]:
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera, option)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            ffmpeg.stdin.write(renderer.render().tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit("ffmpeg failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--seed", type=int, default=910000)
    parser.add_argument("--trials", type=int, default=600)
    parser.add_argument("--json", type=Path, help="where to save the numbers")
    parser.add_argument("--video", type=Path, help="film one trial instead of testing")
    args = parser.parse_args()
    if args.video:
        return film(args.policy, args.seed, args.video)
    results = {"seed": args.seed, "step down": run(args.policy, args.seed, args.trials),
               "switch": run(None, args.seed, args.trials)}
    print(json.dumps(results, indent=2))
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
