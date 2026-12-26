"""Turn Microduck's released basketball policy into a WonderDuck starting point.

    uv run python scripts/prepare_basketball_start.py start.pt
    MICRODUCK_WARM_START=1 uv run train Mjlab-Basketball-Flat-Wonderduck --init-checkpoint start.pt

Downloads the checkpoint of https://huggingface.co/HannesVonEssen/microduck-basketball
(Apache-2.0), checks that every network fits this task, and labels it with the
WonderDuck's joints. The weights are unchanged, so the result still needs training.
"""

import argparse
from dataclasses import asdict
import hashlib

import torch
from huggingface_hub import hf_hub_download
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

import mjlab_microduck.tasks  # noqa: F401  Loads the task registry first.
from mjlab_microduck.wonderduck.runner import WonderduckOnPolicyRunner
from mjlab_microduck.wonderduck.tasks.wonderduck_basketball_env_cfg import make_basketball_config

REPOSITORY = "HannesVonEssen/microduck-basketball"
SHA256 = "57a322eff092cb71e7cba831791232f0cc4fd45ede0441cad6d87813b0033e41"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output")
    parser.add_argument("--source", help="a copy you already downloaded")
    args = parser.parse_args()
    source = args.source or hf_hub_download(REPOSITORY, "checkpoint.pt")
    with open(source, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise SystemExit("This is not the released checkpoint (its checksum differs).")
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)

    cfg, agent = make_basketball_config(play=True)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"))
    runner = WonderduckOnPolicyRunner(env, asdict(agent), device="cpu")
    runner.alg.actor.load_state_dict(checkpoint["actor_state_dict"], strict=True)
    runner.alg.critic.load_state_dict(checkpoint["critic_state_dict"], strict=True)
    checkpoint["infos"] = {**(checkpoint["infos"] or {}), "joint_contract": runner._joint_contract()}
    torch.save(checkpoint, args.output)
    print(f"Saved {args.output}")
    env.close()


if __name__ == "__main__":
    main()
