"""Check a trained headstand in a second simulator, one random robot at a time.

    uv run python experiments/headstand/replay_check.py --out result.json
    MUJOCO_GL=egl uv run python experiments/headstand/replay_check.py --video headstand.mp4

Training and `evaluate.py` run on the GPU simulator. This uses the repository's
replay simulator on a CPU instead, and follows what the robot does: Hiwonder's
standing policy holds the duck, then the headstand policy takes over and gets
the same three numbers the robot's own program would feed it. Each trial has
its own battery voltage, motor delay, floor grip, weight and starting tilt.
A trial counts as held if the duck is on its head alone, close to upside down,
at every check from 2 seconds after the start to the end.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from multiprocessing import get_context
from pathlib import Path
import subprocess

import mujoco
import numpy as np
import torch

from mjlab_microduck.wonderduck.flip.evaluate import SUBSTEPS, floor_forces, load, randomize
from mjlab_microduck.wonderduck.headstand_pose import HEAD_GEOMS
from mjlab_microduck.wonderduck.infer_velocity import CONTROL_DT
from mjlab_microduck.wonderduck.robot.resources import VISUAL_SCENE_XML
from mjlab_microduck.wonderduck.running.video import coarsen
from mjlab_microduck.wonderduck.tasks.headstand_terms import (
    COMPLETION_ALIGNMENT, RUNTIME_SETTLED_TARGETS, HeadstandPhase,
)

POLICY = Path(__file__).resolve().parents[2] / "policies/headstand/policy.onnx"
FIRST_SEED = 800000
TESTS = ("headstand", "weak battery", "slippery floor", "shoved")
START = 1.0  # Seconds of standing before the headstand begins.


def run(policy, test, seed, *, seconds=20.0, record=None):
    """One attempt. Returns what happened."""
    rng = np.random.default_rng(seed)
    sim = load(policy)
    grip = 0.4 if test == "slippery floor" else rng.uniform(0.4, 1.3)
    randomize(sim, "flip" if test == "shoved" else test, rng, body_grip=grip)
    model, data, root, trunk = sim.model, sim.data, sim.root_qpos, sim.trunk
    head = {model.geom(name).id for name in HEAD_GEOMS}
    floor = {g for g in range(model.ngeom) if model.geom_bodyid[g] == 0}
    settled = np.array([RUNTIME_SETTLED_TARGETS[name] for name in sim.adapter.joint_names], np.float32)
    phase = HeadstandPhase.create(1, "cpu")
    twist = np.zeros(3, np.float32)
    sim.task_twist = lambda: twist
    begin = round((START + rng.uniform(-0.3, 0.3)) / CONTROL_DT)
    shove_at = begin + round(rng.uniform(4.0, 10.0) / CONTROL_DT)
    reached, up, held_from, force, checks, missed = None, False, None, 0.0, 0, 0
    for step in range(begin + round(seconds / CONTROL_DT)):
        skill = step >= begin
        if step == begin:  # What the robot's program does when the skill starts.
            sim.last_action[:] = settled - sim.adapter.policy_reference
        sim.session = sim.flipping if skill else sim.standing
        sim.clip_targets = True
        if skill:
            down = -data.xmat[trunk].reshape(3, 3)[2]
            phase.update(torch.tensor(down[None], dtype=torch.float32))
            twist[:] = phase.command()[0].numpy()
            if reached is None and phase.completed.item():
                reached = (step - begin) * CONTROL_DT
        if test == "shoved" and step == shove_at:
            angle = rng.uniform(0, 2 * math.pi)
            data.qvel[sim.root_dof:sim.root_dof + 2] += 0.1 * np.array([math.cos(angle), math.sin(angle)])
        sim.control_step()
        for _ in range(SUBSTEPS):
            sim.physics_step()
            if skill:
                force = max(force, floor_forces(sim)[1])
        if record is not None:
            record.append(data.qpos.copy())
        if not skill:
            continue
        pairs = data.contact.geom[:data.ncon]
        touching = {int(g) for pair in pairs if set(pair.tolist()) & floor for g in pair} - floor
        up = bool(touching and touching <= head and -data.xmat[trunk][8] >= COMPLETION_ALIGNMENT)
        held_from = held_from if up else None
        if up and held_from is None:
            held_from = step
        if (step - begin) * CONTROL_DT >= 2.0:
            checks, missed = checks + 1, missed + (not up)
    return dict(
        seed=seed, reached=reached is not None, seconds_to_reach=None if reached is None else round(reached, 2),
        held=bool(checks and not missed), on_head_at_end=up,
        last_hold_s=0.0 if held_from is None else round((step + 1 - held_from) * CONTROL_DT, 2),
        hardest_knock_n=round(float(force), 1), moved_m=round(float(np.hypot(*data.qpos[root:root + 2])), 3))


def summarize(trials):
    reach = [t["seconds_to_reach"] for t in trials if t["reached"]]
    return dict(trials=len(trials), reached=len(reach), held=sum(t["held"] for t in trials),
                on_head_at_end=sum(t["on_head_at_end"] for t in trials),
                median_seconds_to_reach=round(float(np.median(reach)), 2) if reach else None,
                median_knock_n=round(float(np.median([t["hardest_knock_n"] for t in trials])), 1),
                hardest_knock_n=max(t["hardest_knock_n"] for t in trials))


def film(policy, seed, path, seconds, size=(960, 640)):
    motion = []
    print(run(policy, "shoved", seed, seconds=seconds, record=motion))
    width, height = size
    spec = mujoco.MjSpec.from_file(str(VISUAL_SCENE_XML))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    coarsen(spec)  # Fewer triangles, so that a processor can draw it.
    model = spec.compile()
    data, option, camera = mujoco.MjData(model), mujoco.MjvOption(), mujoco.MjvCamera()
    option.sitegroup[:] = 0
    places = np.array(motion)[:, :2]
    camera.lookat[:] = [*(places.min(0) + places.max(0)) / 2, 0.13]
    camera.distance, camera.elevation, camera.azimuth = 0.8, -9, 110
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
         "-r", "25", "-i", "-", "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    with mujoco.Renderer(model, height, width) as renderer:
        for qpos in motion[::2]:
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera, option)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            ffmpeg.stdin.write(renderer.render().tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit("ffmpeg failed")


def _job(job):
    return run(*job)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=TESTS)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--video", type=Path, help="film one shoved trial instead of testing")
    args = parser.parse_args()
    if args.video:
        return film(args.policy, args.seed, args.video, min(args.seconds, 12.0))
    report = {}
    load(args.policy)  # Load once and fork, so that the workers share the model.
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        for test in args.tests:
            trials = list(pool.map(_job, [(args.policy, test, args.seed + i) for i in range(args.trials)]))
            report[test] = dict(summary=summarize(trials), trials=trials)
            print(f"{test:15s}", summarize(trials), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(policy=args.policy.name, first_seed=args.seed, seconds=args.seconds,
                                            simulation=True, results=report), indent=1) + "\n")


if __name__ == "__main__":
    main()
