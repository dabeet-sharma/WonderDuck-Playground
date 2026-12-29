"""Test a trained headstand from a standing start.

    uv run python experiments/headstand/evaluate.py model_9999.pt --out result.json --video run.mp4

Every robot starts standing, as on the real robot, with its own motor delay,
floor grip, weight and sensor noise, and gets small random pushes. Only its
first attempt counts. On a machine without a display, set MUJOCO_GL=egl to
record video.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

import mjlab_microduck.tasks  # noqa: F401  Loads the task registry first.
from mjlab_microduck.wonderduck.headstand_runner import HeadstandRunner
from mjlab_microduck.wonderduck.tasks import headstand_terms as terms
from mjlab_microduck.wonderduck.tasks.wonderduck_headstand_env_cfg import make_headstand_config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--video", type=Path, help="record the first robot")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--no-push", action="store_true")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg, agent = make_headstand_config(play=True)
    cfg.seed = args.seed
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = args.num_envs
    cfg.episode_length_s = args.seconds + 1.0  # Nobody times out during the test.
    if args.no_push:
        del cfg.events["push_robot"]
    cfg.viewer.width, cfg.viewer.height = 960, 720
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode="rgb_array" if args.video else None)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = HeadstandRunner(wrapped, asdict(agent), device=str(env.device))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    runner.alg.actor.load_state_dict(checkpoint["actor_state_dict"], strict=True)
    policy = runner.alg.actor.eval()
    # Building a network consumes random numbers, so reseed to give every
    # checkpoint the same starts and pushes.
    env.reset(seed=args.seed)
    observations = wrapped.get_observations()

    n, steps = args.num_envs, round(args.seconds / env.step_dt)
    phase = env.command_manager.get_term("twist").phase
    first = torch.ones(n, dtype=torch.bool, device=env.device)  # Still on its first attempt.
    reached_at = torch.full((n,), -1, device=env.device)
    held = torch.zeros(n, device=env.device)
    longest = torch.zeros(n, device=env.device)
    force = torch.zeros(n, device=env.device)
    up_at = {t: torch.zeros(n, dtype=torch.bool, device=env.device)
             for t in (2, 5, 10, 20, 30, 60) if t <= args.seconds}
    ffmpeg = None
    for step in range(steps):
        with torch.inference_mode():
            observations, _, done, _ = wrapped.step(policy(observations))
        first &= ~done.bool()
        up = first & terms.headstand_support(env) & (
            env.scene["robot"].data.projected_gravity_b[:, 2] >= terms.COMPLETION_ALIGNMENT)
        reached_at[first & phase.completed & (reached_at < 0)] = step + 1
        held = torch.where(up, held + env.step_dt, 0.0)
        longest = torch.maximum(longest, held)
        load = env.scene[terms.HEAD_SENSOR].data.force.view(n, -1, 3).sum(1).norm(dim=-1)
        force = torch.maximum(force, load * first)
        for t, flags in up_at.items():
            if step + 1 == round(t / env.step_dt):
                flags |= up
        if args.video and step % 2 == 0:
            frame = env.render()
            if ffmpeg is None:
                args.video.parent.mkdir(parents=True, exist_ok=True)
                ffmpeg = subprocess.Popen(
                    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                     "-s", f"{frame.shape[1]}x{frame.shape[0]}", "-r", str(round(0.5 / env.step_dt)),
                     "-i", "-", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.video)],
                    stdin=subprocess.PIPE)
            ffmpeg.stdin.write(frame.tobytes())
    if ffmpeg:
        ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise RuntimeError("ffmpeg could not write the video")

    reached = reached_at > 0
    result = {
        "checkpoint": args.checkpoint.name,
        "sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "simulation": True, "start": "standing", "seed": args.seed, "trials": n,
        "horizon_s": args.seconds, "pushes": not args.no_push,
        "reached_headstand": int(reached.sum()),
        "median_seconds_to_reach": (reached_at[reached].float().median().item() * env.step_dt
                                    if reached.any() else None),
        "on_head_at": {f"{t}s": int(flags.sum()) for t, flags in up_at.items()},
        "longest_hold_s": {"mean": longest.mean().item(), "median": longest.median().item()},
        "head_force_n": {"median": force.median().item(), "max": force.max().item()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    wrapped.close()


if __name__ == "__main__":
    main()
