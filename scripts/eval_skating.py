"""Count falls and measure speed of trained skating checkpoints.

    uv run python scripts/eval_skating.py model_1000.pt model_2000.pt --out results.json

The robots get random speed and turn commands, bumps and randomized parts, as in
training, but no exploration noise. A quarter of the commands ask for top speed.
"""

import argparse
import json
from pathlib import Path

import torch

from prepare_skating_start import make_runner


@torch.inference_mode()
def test(env, runner, checkpoint, seconds, settle=2.):
    runner.load(str(checkpoint), load_cfg={"actor": True}, map_location=runner.device)
    task = env.unwrapped
    robot, act = task.scene["robot"], runner.get_inference_policy(runner.device)
    env.reset()
    observation = env.get_observations().to(runner.device)
    falls = robots = 0
    sums = {"speed_error": [0., 0], "turn_error": [0., 0], "flat_out": [0., 0]}
    since = torch.zeros(task.num_envs, device=runner.device)  # Seconds since the last new command or start.
    before = task.command_manager.get_command("twist").clone()
    speed, turning = torch.zeros_like(since), torch.zeros_like(since)
    for _ in range(round(seconds / task.step_dt)):
        observation = env.step(act(observation))[0].to(runner.device)
        falls += int(task.termination_manager.terminated.sum())
        robots += task.num_envs
        command = task.command_manager.get_command("twist")
        fresh = ((command - before).abs().sum(1) > 1e-6) | (task.episode_length_buf <= 1)
        since = torch.where(fresh, 0., since + task.step_dt)
        before = command.clone()
        share = task.step_dt / .4
        speed += share * (robot.data.root_link_lin_vel_b[:, 0] - speed)
        turning += share * (robot.data.root_link_ang_vel_b[:, 2] - turning)
        settled = since > settle
        for name, values, count in (
                ("speed_error", (speed - command[:, 0]).abs(), settled),
                ("turn_error", (turning - command[:, 2]).abs(), settled),
                ("flat_out", speed, settled & (command[:, 0] > .85))):
            sums[name][0] += float(values[count].sum())
            sums[name][1] += int(count.sum())
    result = {name: total / max(count, 1) for name, (total, count) in sums.items()}
    return {"checkpoint": str(checkpoint), "falls_per_minute": falls / (robots * task.step_dt / 60), **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--seconds", type=float, default=30.)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    env, runner = make_runner(args.num_envs, args.device, args.seed)
    rows = []
    for checkpoint in args.checkpoints:
        rows.append(test(env, runner, checkpoint, args.seconds))
        print(json.dumps(rows[-1]), flush=True)
        if args.out:
            args.out.write_text(json.dumps(rows, indent=1) + "\n")
    env.close()


if __name__ == "__main__":
    main()
