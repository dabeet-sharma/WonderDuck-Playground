"""Start skateboarding from a policy that practised a little on a processor, or from the stair policy.

The stair policy stands well on uneven ground. ``skateboard/train.py`` starts from it, and
``--pack`` keeps the result as ``start.npz``.
"""

import os
from pathlib import Path
import shutil

from mjlab.rl.exporter_utils import attach_metadata_to_onnx
import numpy as np
import torch

from .runner import PatientOnPolicyRunner
from .stair_runner import NORMALIZER_SAMPLES, load_walking_actor

STAIR_POLICY = Path(__file__).resolve().parents[3] / "policies/stairs/policy.onnx"
PRACTISED = STAIR_POLICY.parents[2] / "experiments/skateboard/start.npz"
FROM_SCRATCH_ENV = "WONDERDUCK_SKATEBOARD_FROM_SCRATCH"
START_ENV = "WONDERDUCK_SKATEBOARD_START"  # A checkpoint (.pt) whose actor to begin with instead.
INITIAL_STD = .2
FIRST_NEW_INPUT = 49  # Forward speed, input 48, still means the same.


def load_stair_actor(actor, joint_contract, path=STAIR_POLICY):
    load_walking_actor(actor, joint_contract, path)
    # The other command inputs mean something new: start them without any effect.
    normalizer, first = actor.obs_normalizer, next(
        layer for layer in actor.mlp.modules() if isinstance(layer, torch.nn.Linear))
    with torch.no_grad():
        first.weight[:, FIRST_NEW_INPUT:] = 0.
        normalizer._mean[..., FIRST_NEW_INPUT:] = 0.
        normalizer._std[..., FIRST_NEW_INPUT:] = .5
        normalizer._var[..., FIRST_NEW_INPUT:] = .25


def load_practised_actor(actor, path=PRACTISED):
    """Copy the packed actor of ``skateboard/train.py``, which has the same layers."""
    layers = [layer for layer in actor.mlp.modules() if isinstance(layer, torch.nn.Linear)]
    normalizer = actor.obs_normalizer
    with np.load(path) as saved, torch.no_grad():
        value = lambda name: torch.from_numpy(saved[name].astype(np.float32)).to(layers[0].weight.device)
        for index, layer in enumerate(layers):
            layer.weight.copy_(value(f"mlp.{2 * index}.weight"))
            layer.bias.copy_(value(f"mlp.{2 * index}.bias"))
        spread = value("std") - normalizer.eps  # The normalizer adds this back.
        normalizer._mean.copy_(value("mean")[None])
        normalizer._std.copy_(spread[None])
        normalizer._var.copy_(spread[None].square())
        normalizer.count.fill_(NORMALIZER_SAMPLES)
        actor.distribution.std_param.fill_(INITIAL_STD)


class SkateboardRunner(PatientOnPolicyRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        # A checkpoint loaded later replaces all of this.
        if os.environ.get(FROM_SCRATCH_ENV, "") not in ("", "0"):
            return
        start = os.environ.get(START_ENV, "")
        if start:
            # Only the actor: the critic judged by other rewards, and the noise had grown.
            saved = torch.load(start, map_location=device, weights_only=False)
            self.alg.actor.load_state_dict(saved["actor_state_dict"])
            with torch.no_grad():
                self.alg.actor.distribution.std_param.fill_(INITIAL_STD)
            print(f"[skateboard] actor initialized from {Path(start).name}")
        elif PRACTISED.exists():
            load_practised_actor(self.alg.actor)
            print("[skateboard] actor initialized from the practised policy")
        else:
            load_stair_actor(self.alg.actor, self._joint_contract())
            print("[skateboard] actor initialized from the stair policy")

    def export_policy_to_onnx(self, path, filename="policy.onnx", verbose=False):
        super().export_policy_to_onnx(path, filename, verbose)
        attach_metadata_to_onnx(str(Path(path) / filename), {"command_encoding": "skateboard_ride"})

    def save(self, path, infos=None):
        """Keep the exported policy of every checkpoint, so that they can be compared afterwards."""
        super().save(path, infos)
        shutil.copyfile(self._get_export_paths(path)[2], Path(path).with_suffix(".onnx"))
