"""Start soccer from the released walking policy instead of from nothing."""

from dataclasses import dataclass
from pathlib import Path
import shutil

import torch
from rsl_rl.algorithms import PPO

from mjlab_microduck.wonderduck.runner import WonderduckOnPolicyRunner
from mjlab_microduck.wonderduck.soccer.arena import WALKING_POLICY
from .onnx_teacher import OnnxTeacher
from .wonderduck_velocity_env_cfg import VelocityPpoCfg

BALL_INPUTS = slice(55, 61)


@dataclass
class SoccerPpoCfg(VelocityPpoCfg):
    critic_only_updates: int = 100


class SoccerPpo(PPO):
    """Hold the actor still until the new critic can judge it.

    The critic starts from random weights. Letting it steer a trained walker
    from the first update would unlearn the walk.
    """

    def __init__(self, *args, critic_only_updates=100, **kwargs):
        super().__init__(*args, **kwargs)
        self.critic_only_updates = critic_only_updates
        self.updates = 0
        self.initial_rate = self.learning_rate

    def update(self):
        warmup = self.updates < self.critic_only_updates
        self.actor.requires_grad_(not warmup)
        schedule = self.schedule
        if warmup:
            self.schedule = "fixed"  # The KL schedule has nothing to measure yet.
        elif self.updates == self.critic_only_updates:
            self.learning_rate = self.initial_rate
        try:
            result = super().update()
        finally:
            self.schedule = schedule
            self.actor.requires_grad_(True)
        self.updates += 1
        return result

    def save(self):
        return dict(super().save(), soccer_updates=self.updates)

    def load(self, loaded_dict, *args, **kwargs):
        self.updates = loaded_dict.get("soccer_updates", self.updates)
        return super().load(loaded_dict, *args, **kwargs)


def load_walker(actor, walker):
    """Copy the walker's network. Its unused ball inputs start with zero weight."""
    linears = [m for m in actor.mlp if isinstance(m, torch.nn.Linear)]
    sources = [m for m in walker.mlp if isinstance(m, torch.nn.Linear)]
    if [m.weight.shape for m in linears] != [m.weight.shape for m in sources]:
        raise ValueError("The soccer actor must have the walking policy's layer sizes")
    normalizer = actor.obs_normalizer
    with torch.no_grad():
        for target, source in zip(linears, sources):
            target.weight.copy_(source.weight)
            target.bias.copy_(source.bias)
        linears[0].weight[:, BALL_INPUTS] = 0.
        normalizer._mean.copy_(walker.mean)
        normalizer._std.copy_(walker.divisor - normalizer.eps)
        normalizer._mean[:, BALL_INPUTS] = 0.
        normalizer._std[:, BALL_INPUTS] = 1.
        normalizer._var.copy_(normalizer._std.square())
    # The walker is tuned to these statistics, so leave them where they are.
    normalizer.until = 0


class SoccerRunner(WonderduckOnPolicyRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        actor = self.alg.actor
        load_walker(actor, OnnxTeacher(WALKING_POLICY, actor.obs_groups, self._joint_contract()).to(device))

    def save(self, path, infos=None):
        """Keep the exported policy of every checkpoint, so that they can be compared on CPU."""
        super().save(path, infos)
        shutil.copyfile(self._get_export_paths(path)[2], Path(path).with_suffix(".onnx"))
