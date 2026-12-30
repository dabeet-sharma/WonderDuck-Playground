"""Measure how long the WonderDuck stays on a free-rolling basketball.

    uv run python scripts/eval_basketball.py model_7999.pt --out result.json --video run.mp4

Every environment gets random velocity commands and sideways pushes, and only
its first fall counts. On a machine without a display, set MUJOCO_GL=egl to
record video. Pass `none` as the checkpoint to hold the home pose with
no policy, which gives the baseline any policy has to beat. An exported
`policy.onnx` works in place of a checkpoint, but runs one robot at a time.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

import mjlab_microduck.tasks  # noqa: F401  Loads the task registry first.
from mjlab_microduck.wonderduck.runner import WonderduckOnPolicyRunner
from mjlab_microduck.wonderduck.tasks import basketball_terms as terms
from mjlab_microduck.wonderduck.tasks.wonderduck_basketball_env_cfg import make_basketball_config


def load_policy(env, agent, path, *, any_robot):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    runner = WonderduckOnPolicyRunner(env, asdict(agent), device=str(env.unwrapped.device))
    contract = (checkpoint.get("infos") or {}).get("joint_contract")
    if not any_robot and contract != runner._joint_contract():
        raise SystemExit("This checkpoint was not trained on the WonderDuck. Add --any-robot to try it anyway.")
    runner.alg.actor.load_state_dict(checkpoint["actor_state_dict"], strict=True)
    runner.alg.actor.eval()
    return runner.alg.actor


class OnnxPolicy:
    """Runs an exported policy, which takes one robot and its LSTM memory at a time."""

    def __init__(self, path, count):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(str(path), options)
        self.memory = np.zeros((2, count, 1, 1, 256), dtype=np.float32)

    def __call__(self, observations):
        device = observations["actor"].device
        actor = observations["actor"].cpu().numpy().astype(np.float32)
        actions = np.zeros((len(actor), 14), dtype=np.float32)
        for index, row in enumerate(actor):
            hidden, cell = self.memory[:, index]
            actions[index], self.memory[0, index], self.memory[1, index] = self.session.run(
                None, {"obs": row[None], "h_in": hidden, "c_in": cell})
        return torch.from_numpy(actions).to(device)

    def reset(self, done):
        self.memory[:, done.bool().cpu().numpy()] = 0.0


class VideoWriter:
    def __init__(self, path, frame, fps):
        height, width = frame.shape[:2]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.process = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)

    def add(self, frame):
        self.process.stdin.write(frame.tobytes())

    def close(self):
        self.process.stdin.close()
        if self.process.wait():
            raise RuntimeError("ffmpeg could not write the video")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="a .pt file, or `none` for the home-pose baseline")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--video", type=Path, help="record the first environment")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--command-scale", type=float, default=1.0, help="multiplies the trained command ranges")
    parser.add_argument("--no-push", action="store_true")
    parser.add_argument("--ball-state", action="store_true", help="the checkpoint's actor sees the ball")
    parser.add_argument("--any-robot", action="store_true", help="accept a policy trained on another robot")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg, agent = make_basketball_config(play=True, blind=not args.ball_state)
    cfg.seed = args.seed
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = args.num_envs
    cfg.episode_length_s = args.seconds + 1.0  # Nobody times out during the test.
    ranges = cfg.commands["twist"].ranges
    for name in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
        setattr(ranges, name, tuple(args.command_scale * bound for bound in getattr(ranges, name)))
    if args.no_push:
        del cfg.events["push_robot"]
    cfg.viewer.width, cfg.viewer.height = 960, 720
    assert cfg.actions["ball_assist"].levels == (0.0,)

    env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode="rgb_array" if args.video else None)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    policy = None
    if args.checkpoint.endswith(".onnx"):
        policy = OnnxPolicy(args.checkpoint, args.num_envs)
    elif args.checkpoint != "none":
        policy = load_policy(wrapped, agent, args.checkpoint, any_robot=args.any_robot)
    # Building a network consumes random numbers, so reseed to give every
    # checkpoint the same starts, commands and pushes.
    env.reset(seed=args.seed)
    observations = wrapped.get_observations()

    steps = round(args.seconds / env.step_dt)
    fell_at = torch.full((args.num_envs,), steps, device=env.device)
    alive = torch.ones(args.num_envs, dtype=torch.bool, device=env.device)
    sums, samples = torch.zeros(5, device=env.device), 0
    asked, done_as_asked = torch.zeros(3, device=env.device), torch.zeros(3, device=env.device)
    writer = None
    for step in range(steps):
        command = env.command_manager.get_command("twist").clone()
        with torch.inference_mode():
            actions = policy(observations) if policy else torch.zeros(args.num_envs, 14, device=env.device)
            observations, _, done, _ = wrapped.step(actions)
            if policy:
                policy.reset(done)
        fell = alive & done.bool()
        fell_at[fell] = step
        alive &= ~fell
        robot = env.scene["robot"].data
        actual = torch.cat((robot.root_link_lin_vel_b[:, :2], robot.root_link_ang_vel_b[:, 2:]), -1)
        error = (command - actual).abs()
        asked += command[alive].square().sum(0)
        done_as_asked += (command * actual)[alive].sum(0)
        offset = terms._root_from_ball(env)[:, :2].norm(dim=-1)
        values = torch.cat((error, terms.trunk_tilt(env)[:, None], offset[:, None]), -1)
        sums += values[alive].sum(0)
        samples += int(alive.sum())
        if args.video and step % 2 == 0:
            frame = env.render()
            writer = writer or VideoWriter(args.video, frame, fps=round(0.5 / env.step_dt))
            writer.add(frame)
    if writer:
        writer.close()

    seconds = fell_at.float() * env.step_dt
    result = {
        "checkpoint": Path(args.checkpoint).name,
        "sha256": None if policy is None else hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
        "simulation": True, "seed": args.seed, "trials": args.num_envs, "horizon_s": args.seconds,
        "actor_sees_ball": args.ball_state, "command_scale": args.command_scale, "pushes": not args.no_push,
        "survived": {f"{t}s": int((fell_at >= round(t / env.step_dt)).sum())
                     for t in (1, 2, 5, 10, 20, 30, 60) if t <= args.seconds},
        "first_fall_s": {"mean": seconds.mean().item(), "median": seconds.median().item(),
                         "note": "trials still up count as the full horizon"},
        "mean_while_up": dict(zip(
            ("forward_error_m_s", "sideways_error_m_s", "turn_error_rad_s", "tilt_rad", "offset_m"),
            (sums / max(samples, 1)).tolist())),
        # 1 means the robot moved as fast as it was asked to on average, 0 that
        # its motion had nothing to do with the request.
        "share_of_command_followed": dict(zip(
            ("forward", "sideways", "turn"), (done_as_asked / asked.clamp(min=1e-9)).tolist())),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    wrapped.close()


if __name__ == "__main__":
    main()
