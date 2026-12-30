"""Start stair climbing from Hiwonder's published walking policy."""

import os
from pathlib import Path

import torch

from .runner import WonderduckOnPolicyRunner
from .tasks.onnx_teacher import OnnxTeacher
from .tasks.wonderduck_velstand_env_cfg import TEACHERS

FROM_SCRATCH_ENV = "WONDERDUCK_STAIRS_FROM_SCRATCH"
INITIAL_STD = .25
# Weight of the walking policy's observation statistics against new samples.
NORMALIZER_SAMPLES = 20_000_000


def load_walking_actor(actor, joint_contract, path=TEACHERS / "walking.onnx"):
    """Copy the exported walking MLP and normalizer into a fresh actor.

    The critic, optimizer and exploration noise do not exist in an ONNX export,
    so they start new. This is an initialization, not a resumed run.
    """
    teacher = OnnxTeacher(path, ("actor",), joint_contract)
    layers = lambda module: [layer for layer in module.modules() if isinstance(layer, torch.nn.Linear)]
    source, target = layers(teacher.mlp), layers(actor.mlp)
    if [layer.weight.shape for layer in source] != [layer.weight.shape for layer in target]:
        raise ValueError("The stair actor and the walking policy have different layers")
    normalizer = actor.obs_normalizer
    with torch.no_grad():
        for old, new in zip(source, target, strict=True):
            new.weight.copy_(old.weight)
            new.bias.copy_(old.bias)
        std = teacher.divisor - normalizer.eps
        normalizer._mean.copy_(teacher.mean)
        normalizer._std.copy_(std)
        normalizer._var.copy_(std.square())
        normalizer.count.fill_(NORMALIZER_SAMPLES)
        actor.distribution.std_param.fill_(INITIAL_STD)


class StairRunner(WonderduckOnPolicyRunner):
    start_policy = TEACHERS / "walking.onnx"
    start_name = "the published walking policy"

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        if os.environ.get(FROM_SCRATCH_ENV, "") in ("", "0"):
            # A checkpoint loaded later replaces all of this.
            load_walking_actor(self.alg.actor, self._joint_contract(), self.start_policy)
            print(f"[stairs] actor initialized from {self.start_name}")


class StairUpDownRunner(StairRunner):
    """Learn to walk down as well, starting from the policy that climbs."""

    start_policy = Path(__file__).resolve().parents[3] / "policies/stairs/policy.onnx"
    start_name = "the trained climbing policy"
