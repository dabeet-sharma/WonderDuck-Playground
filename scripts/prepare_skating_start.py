"""Turn a skating policy trained on a processor into a starting point for the GPU.

    uv run python scripts/prepare_skating_start.py experiments/skating/start.npz start.pt
    MICRODUCK_WARM_START=1 uv run train Mjlab-Skating-Flat-Wonderduck --init-checkpoint start.pt

The first argument is a checkpoint from ``skating/train.py`` or the small file that
``--pack`` makes of one. The critic starts untrained; the runner lets it learn first.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

import mjlab_microduck.tasks  # noqa: F401  Loads the task registry first.
from mjlab_microduck.wonderduck.runner import PatientOnPolicyRunner
from mjlab_microduck.wonderduck.tasks.wonderduck_skating_env_cfg import make_skating_config


def read(path):
    """The actor's arrays from a .pt checkpoint or a packed .npz file."""
    if Path(path).suffix == ".npz":
        with np.load(path) as saved:
            return {name: torch.from_numpy(saved[name]) for name in saved.files}
    return torch.load(path, map_location="cpu", weights_only=True)["actor"]


def make_runner(robots=1, device="cpu", seed=42):
    cfg, agent = make_skating_config()
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = robots
    cfg.seed = seed
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))
    return env, PatientOnPolicyRunner(env, asdict(agent), device=device)


def fill(runner, actor, std=None):
    """Put the weights into the runner's actor."""
    model = runner.alg.actor
    state = model.state_dict()
    spread = actor["std"] - 1e-2  # The normalizer adds this back.
    state["obs_normalizer._mean"] = actor["mean"][None].float()
    state["obs_normalizer._std"] = spread[None].float()
    state["obs_normalizer._var"] = spread[None].float().square()
    state["obs_normalizer.count"] = torch.tensor(10**10)  # The policy relies on these values: keep them.
    for name, value in actor.items():
        if name.startswith("mlp."):
            state[name] = value.float()
    state["distribution.std_param"] = actor["log_std"].float().exp() if std is None else torch.full((14,), std)
    model.load_state_dict(state, strict=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--std", type=float, help="exploration noise; default: as the policy has it")
    parser.add_argument("--pack", action="store_true", help="only write the actor as a small .npz file")
    args = parser.parse_args()
    actor = read(args.source)
    if args.pack:
        np.savez_compressed(args.output, **{name: value.numpy().astype(np.float32) for name, value in actor.items()})
    else:
        env, runner = make_runner()
        fill(runner, actor, args.std)
        saved = runner.alg.save()
        saved.update(iter=0, infos={"joint_contract": runner._joint_contract()})
        torch.save(saved, args.output)
        env.close()
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
