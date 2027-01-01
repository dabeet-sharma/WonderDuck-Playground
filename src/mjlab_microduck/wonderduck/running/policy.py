"""The running policy's network, its Microduck starting point and its ONNX file."""

import numpy as np
import onnx
import torch
from torch import nn

from .fastsim import WALKING

KEPT_METADATA = ("default_joint_pos", "policy_joint_reference", "joint_names", "collision_profile",
                 "actuator_calibration", "action_scale", "observation_names", "command_names",
                 "raw_action_history", "joint_stiffness", "joint_damping")
UNUSED = [49, 50, *range(51, 61)]  # Sideways, turning, head and body commands of the Microduck run.


class Actor(nn.Module):
    """The same network as the walking policy: 61 values in, 14 joint offsets out."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(61))
        self.register_buffer("std", torch.ones(61))
        self.mlp = nn.Sequential(nn.Linear(61, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
                                 nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 14))
        self.log_std = nn.Parameter(torch.zeros(14))

    def forward(self, obs):
        return self.mlp((obs - self.mean) / self.std)


def from_microduck(path, home):
    """Load the released Microduck run, re-expressed around the WonderDuck's home pose."""
    state = torch.load(path, map_location="cpu", weights_only=True)["actor_state_dict"]
    actor = Actor()
    actor.mlp.load_state_dict({key[4:]: value for key, value in state.items() if key.startswith("mlp.")})
    actor.mean.copy_(state["obs_normalizer._mean"][0])
    actor.std.copy_(state["obs_normalizer._std"][0] + 1e-2)
    side = [0., -.08726646, -.4579, -.0049, .4530]
    reference = torch.tensor([*side, .34906585, .34906585, 0., 0., *[-value for value in side]])
    shift = reference - torch.tensor(home, dtype=torch.float32)
    with torch.no_grad():
        actor.mlp[-1].bias += shift
        actor.mean[6:20] += shift
        actor.mean[34:48] += shift
        # These inputs hardly moved in that training. Start them switched off.
        actor.mean[UNUSED], actor.std[UNUSED] = 0., 1.
        actor.mlp[0].weight[:, UNUSED] = 0.
    return actor


def export(actor, path):
    """Write an ONNX file that fits the robot's walking slot."""
    actor.eval()
    torch.onnx.export(actor, (torch.zeros(1, 61),), str(path), input_names=["obs"],
                      output_names=["actions"], opset_version=17, dynamo=False)
    model = onnx.load(str(path))
    walking = {entry.key: entry.value for entry in onnx.load(str(WALKING)).metadata_props}
    metadata = {key: walking[key] for key in KEPT_METADATA if key in walking}
    metadata["task"] = "velocity"
    # Like the robot, the replay simulator must hold targets inside the joints' travel.
    metadata["absolute_position_target_bounds"] = "public_hard_limits"
    del model.metadata_props[:]
    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.save(model, str(path))


def read(path):
    """Read an ONNX file that ``export`` wrote back into a network."""
    values = {item.name: torch.from_numpy(onnx.numpy_helper.to_array(item).copy())
              for item in onnx.load(str(path)).graph.initializer}
    actor = Actor()
    actor.load_state_dict({name: values[name] for name in actor.state_dict() if name != "log_std"}, strict=False)
    return actor
