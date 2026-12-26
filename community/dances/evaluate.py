"""Play a dance policy in plain CPU MuJoCo, count falls and optionally film it.

    uv run python community/dances/evaluate.py clip_tremendous
    uv run python community/dances/evaluate.py path/to/policy.onnx --period 6 --loops 3
    MUJOCO_GL=egl uv run python community/dances/evaluate.py clip_tremendous --video dance.mp4

A name downloads that policy from https://huggingface.co/vplanes/wonderduck-policies
(Apache-2.0) at a fixed version. The policy reads a clock, cos and sin of the
dance's phase, in the place of a speed command. Afterwards Hiwonder's standing
policy takes over for two seconds. Each trial has its own floor friction, motor
delay and start tilt.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import functools
import gc
import json
import math
from pathlib import Path
import subprocess

import mujoco
import numpy as np

from mjlab_microduck.wonderduck.infer_velocity import (
    CONTROL_DT, PHYSICS_DT, VelocitySimulation, load_session, parse_args)
from mjlab_microduck.wonderduck.infer_velocity import __file__ as PACKAGE_FILE
from mjlab_microduck.wonderduck.robot.resources import ROBOT_DIRECTORY

REPOSITORY = "vplanes/wonderduck-policies"
REVISION = "ec4be3381d3c4d550039a10c026f637adb8066f6"
STANDING = Path(PACKAGE_FILE).parent / "teachers/standing.onnx"
MAX_TILT_DEG = 55.
HOLD = 2.


def find_policy(name):
    if name.endswith(".onnx"):
        return Path(name)
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(REPOSITORY, f"{name}.onnx", revision=REVISION))


def read_period(policy):
    value = load_session(policy).get_modelmeta().custom_metadata_map.get("phase_period_s")
    if value is None:
        raise SystemExit("This policy does not state its length; pass --period.")
    return float(value)


@functools.lru_cache(maxsize=1)
def load(policy):
    """Build the simulator once per process and policy."""
    sim = VelocitySimulation(parse_args(["velocity", str(policy)], replay=True))
    return sim, sim.session, load_session(STANDING)


def simulate(policy, period, loops, seed, record=False):
    """Dance once. Return the outcome and, when recording, the poses at 25 Hz."""
    rng = np.random.default_rng(seed)
    sim, dance, standing = load(policy)
    # Motor delay in physics steps, over the range of the exported calibration.
    sim.adapter.lag = int(rng.integers(3, 7))
    sim.session = dance
    sim.reset()
    model, data, root = sim.model, sim.data, sim.root_qpos
    friction = rng.uniform(.6, 1.5)
    for side in ("left", "right"):
        model.geom(f"{side}_foot_collision").friction[0] = friction
    tilt = np.radians(rng.uniform(-2., 2., 2))
    mujoco.mju_euler2Quat(data.qpos[root + 3:root + 7], np.array([*tilt, 0.]), "xyz")

    dancing = True

    def clock():
        if not dancing:
            return 0., 0., 0.
        angle = 2. * math.pi * (data.time / period)
        return math.cos(angle), math.sin(angle), 0.

    sim.task_twist = clock
    knee = sim.adapter.joint_names.index("left_knee")
    knees, worst, fell, poses = [], 0., False, []
    ticks = round(loops * period / CONTROL_DT)
    for tick in range(ticks + round(HOLD / CONTROL_DT)):
        if tick == ticks:
            dancing, sim.session = False, standing
        sim.control_step()
        for _ in range(round(CONTROL_DT / PHYSICS_DT)):
            sim.physics_step()
        if record and tick % 2 == 0:
            poses.append(data.qpos[:].copy())
        knees.append(math.degrees(sim.adapter.encoder_positions()[knee]))
        worst = max(worst, math.degrees(math.acos(np.clip(data.xmat[sim.trunk][8], -1., 1.))))
        if worst > MAX_TILT_DEG:
            fell = True
            break
    result = dict(seed=seed, fell=fell, seconds=round((tick + 1) * CONTROL_DT, 2), friction=round(friction, 3),
                  max_tilt_deg=round(worst, 1), knee_range_deg=round(float(np.ptp(knees[:ticks])), 1))
    return result, poses


def film(poses, output, size=(540, 540)):
    width, height = size
    spec = mujoco.MjSpec.from_file(str(ROBOT_DIRECTORY / "mujoco/scene_visual.xml"))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    model = spec.compile()
    data, camera = mujoco.MjData(model), mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = .62, -12, 145
    writer = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
         "-r", "25", "-i", "-", "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         str(output)], stdin=subprocess.PIPE)
    with mujoco.Renderer(model, height, width) as renderer:
        for pose in poses:
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            camera.lookat[:] = [*pose[:2], .12]
            renderer.update_scene(data, camera)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False  # Much faster on a CPU.
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            writer.stdin.write(renderer.render().tobytes())
    writer.stdin.close()
    if writer.wait():
        raise SystemExit("ffmpeg failed")


def _job(job):
    return simulate(*job)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", nargs="+", help="Name of a released dance, or a path to an ONNX policy")
    parser.add_argument("--period", type=float, help="Length in seconds, if the file does not state it")
    parser.add_argument("--loops", type=int, default=1)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--workers", type=int, default=3, help="Each needs about 3 GB of memory")
    parser.add_argument("--json", type=Path, help="Also write every trial to this file")
    parser.add_argument("--video", type=Path, help="Film seed 0 of the first policy instead of testing")
    args = parser.parse_args()
    if args.video:
        path = find_policy(args.policy[0])
        result, poses = simulate(path, args.period or read_period(path), args.loops, 0, record=True)
        print(result)
        load.cache_clear()  # Filming needs the memory.
        gc.collect()
        return film(poses, args.video)
    report = []
    with ProcessPoolExecutor(args.workers) as pool:
        for name in args.policy:
            path = find_policy(name)
            period = args.period or read_period(path)
            trials = list(pool.map(_job, [(path, period, args.loops, seed) for seed in range(args.trials)]))
            print(f"{path.stem:20s} {period:5.2f} s, fell {sum(t['fell'] for t in trials)}/{len(trials)}, "
                  f"median knee range {np.median([t['knee_range_deg'] for t in trials]):.0f} deg, "
                  f"median worst tilt {np.median([t['max_tilt_deg'] for t in trials]):.0f} deg", flush=True)
            report.append(dict(policy=path.stem, period_s=period, loops=args.loops, trials=trials))
    if args.json:
        args.json.write_text(json.dumps(dict(source=f"{REPOSITORY}@{REVISION}", results=report), indent=1) + "\n")


if __name__ == "__main__":
    main()
