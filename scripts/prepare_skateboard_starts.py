"""Collect moments of getting on the board, for practice to start from.

    uv run python scripts/prepare_skateboard_starts.py experiments/skateboard/getting_on.npz

The stair policy walks onto the board, steadied by the helping hand. From every try that got
both feet on the deck this keeps a few states on the way there.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from mjlab_microduck.wonderduck.skateboard import session
from mjlab_microduck.wonderduck.skateboard.train import SkateboardTask, stair_actor
from mjlab_microduck.wonderduck.tasks import skateboard_terms as terms


def snapshot(task):
    state = dict(action=task.action.copy(), clock=task.plan.clock.numpy().copy())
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
    parser.add_argument("output", type=Path)
    parser.add_argument("--robots", type=int, default=1536)
    parser.add_argument("--keep", type=int, default=1500)
    args = parser.parse_args()
    torch.manual_seed(7)
    task = SkateboardTask(args.robots, seed=7, push=0., getting_on=0., riding=0., leaving=0.)
    actor, alive, reached, states = stair_actor(), np.ones(args.robots, bool), np.full(args.robots, 10**9), []
    every = 5
    for step in range(round((session.WAIT + 1.8) / .02)):
        with torch.no_grad():
            action = actor(torch.from_numpy(task.observe()[0])).numpy().astype(float)
        _, fell, ended, _ = task.step(action)
        alive &= ~(fell | ended)
        feet = terms.feet_in_board_frame(task, task.feet).numpy()
        level = (terms.board_up(task)[:, 2] > .97).numpy()
        alive &= level | (reached < 10**9)
        up = ((feet[..., 2] > terms.TOP - .006) & (np.abs(feet[..., 1]) < .04) & (np.abs(feet[..., 0]) < .075)).all(1)
        apart = np.abs(feet[:, 0, 0] - feet[:, 1, 0]) > .05
        reached = np.where(up & apart & alive, np.minimum(reached, step), reached)
        if step % every == 0:
            states.append((step, snapshot(task)))
        task.restart(np.flatnonzero(fell | ended))
    kept = []
    for step, state in states:
        # From the last bit of walking up to a moment after both feet are on.
        good = np.flatnonzero((reached < 10**9) & (step >= session.WAIT / .02 + 8) & (step <= reached + every))
        kept.append({name: value[good] for name, value in state.items()})
    library = turn_to_board({name: np.concatenate([part[name] for part in kept]) for name in kept[0]})
    chosen = np.random.default_rng(7).permutation(len(library["clock"]))[:args.keep]
    np.savez_compressed(args.output, **{name: value[chosen].astype(np.float16) for name, value in library.items()})
    print(f"{int((reached < 10**9).sum())} of {args.robots} got both feet on; kept {len(chosen)} moments")


if __name__ == "__main__":
    main()
