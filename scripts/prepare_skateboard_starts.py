"""Collect moments in the middle of a push, for practice to start from.

    uv run python scripts/prepare_skateboard_starts.py MOTION.json [MOTION.json ...] --output experiments/skateboard/pushing.npz

A motion has the joint targets of a push to the duck's left for every 20 ms, and how strongly
ankles and hips react to a tilt. Such pushes were found by search. They get the board rolling,
but the duck falls before its foot is back on the deck. This keeps states from before the fall.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mjlab_microduck.wonderduck.running.fastsim import CONTROL_DT
from mjlab_microduck.wonderduck.skateboard.train import SkateboardTask
from mjlab_microduck.wonderduck.tasks import skateboard_terms as terms

STILL = 25  # Steps before the push begins.


def act(target, gain, down, gyro):
    react = lambda a, b, tilt, rate: np.clip(gain[a] * tilt + gain[b] * rate, -.5, .5)
    targets = np.tile(target, (len(down), 1))
    for joints, change in (((4, 13), react(0, 1, down[:, 0], gyro[:, 1])), ((2, 11), react(2, 3, down[:, 0], gyro[:, 1]))):
        targets[:, joints[0]] += change
        targets[:, joints[1]] -= change
    roll = react(4, 5, down[:, 1], gyro[:, 0])
    targets[:, 1] += roll
    targets[:, 10] += roll
    return targets


def snapshot(task, step):
    state = dict(action=task.action.copy(), clock=np.full(task.count, (step - STILL) * CONTROL_DT))
    for name in ("robot", "board"):
        data = getattr(task, name).data
        state[f"{name}_pose"] = torch.cat((data.root_link_pos_w, data.root_link_quat_w), -1).numpy().copy()
        state[f"{name}_velocity"] = torch.cat((data.root_link_lin_vel_w, data.root_link_ang_vel_w), -1).numpy().copy()
        state[f"{name}_joints"] = data.joint_pos.numpy().copy()
        state[f"{name}_joint_velocity"] = data.joint_vel.numpy().copy()
    return state


def turn_to_board(state):
    """Express a state from the board's own place and heading."""
    pose = {name: torch.from_numpy(state[f"{name}_pose"]) for name in ("robot", "board")}
    ahead = terms._forward(pose["board"][:, 3:])
    half = -torch.atan2(ahead[:, 1], ahead[:, 0]) / 2
    back = torch.stack((half.cos(), 0 * half, 0 * half, half.sin()), -1)
    middle = pose["board"][:, :3] * torch.tensor((1., 1., 0.))
    for name in ("robot", "board"):
        speed = torch.from_numpy(state[f"{name}_velocity"])
        place = terms.quat_apply(back, pose[name][:, :3] - middle)
        state[f"{name}_pose"] = torch.cat((place, terms.quat_mul(back, pose[name][:, 3:])), -1).numpy()
        state[f"{name}_velocity"] = torch.cat((terms.quat_apply(back, speed[:, :3]), terms.quat_apply(back, speed[:, 3:])), -1).numpy()
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("motions", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robots", type=int, default=512)
    parser.add_argument("--keep", type=int, default=1500)
    args = parser.parse_args()
    torch.manual_seed(7)
    task, kept = SkateboardTask(args.robots, seed=7, push=0., pushing=0.), []
    for path in args.motions:
        motion = json.loads(path.read_text())
        targets, gains = np.array(motion["targets"]), np.array(motion["gains"])
        # All ducks begin at rest.
        task.restart(np.arange(args.robots))
        while (np.abs(task.pool.qvel[:, task.board.v:task.board.v + 2]) > .02).any():
            task.restart(np.flatnonzero((np.abs(task.pool.qvel[:, task.board.v:task.board.v + 2]) > .02).any(1)))
        task.plan.wanted[:] = torch.tensor([.3, 0.])
        states, end, fastest = [], np.full(args.robots, len(targets)), np.zeros(args.robots)
        for step in range(len(targets)):
            down, gyro = task.robot.data.projected_gravity_b.numpy(), task.pool.qvel[:, 3:6]
            action = act(targets[step], gains[step], down, gyro) - task.pool.home
            _, fell, _, _ = task.step(action)
            end = np.where(fell & (end == len(targets)), step, end)
            fastest = np.where(end > step, np.maximum(fastest, terms.ride_speed(task).numpy()), fastest)
            states.append(snapshot(task, step + 1))
        print(f"{path.name}: fastest {np.median(fastest):.2f} m/s, {np.mean(end == len(targets)):.0%} never fell, "
              f"the others after {np.median(end) * CONTROL_DT:.2f} s")
        for step in range(STILL + 5, len(targets), 3):
            good = np.flatnonzero((step < end - 12) & (step < STILL + 75))  # A quarter of a second before the fall.
            kept.append({name: value[good] for name, value in states[step].items()})
    library = turn_to_board({name: np.concatenate([part[name] for part in kept]) for name in kept[0]})
    chosen = np.random.default_rng(7).permutation(len(library["clock"]))[:args.keep]
    np.savez_compressed(args.output, **{name: value[chosen].astype(np.float16) for name, value in library.items()})
    print(f"kept {len(chosen)} of {len(library['clock'])} moments")


if __name__ == "__main__":
    main()
