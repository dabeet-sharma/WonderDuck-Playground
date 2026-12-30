"""The free basketball for the fast simulator, and the trained ball policies for many robots at once."""

import mujoco
import numpy as np
import onnx
from onnx import numpy_helper
import torch
from torch import nn

from ..running.fastsim import RobotPool
from ..tasks.basketball_terms import BALL_FRICTION, BALL_MASS, BALL_RADIUS

BALL = "ball"
ROBOT_Q, ROBOT_V = 21, 20  # The ball's seven positions and six speeds come after the robot's.


def add_ball(spec):
    """Put the size 7 ball of the training task under the robot. Lengthens the home keyframe to match."""
    body = spec.worldbody.add_body(name=BALL, pos=[0., 0., BALL_RADIUS])
    body.add_freejoint(name=BALL)
    geom = body.add_geom(name="ball_sphere", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_RADIUS, 0., 0.],
                         density=0., rgba=[.84, .40, .15, 1.], group=2)
    # An inflated ball is a shell: 2/3 m r^2.
    # Without ipos the weight lands off-centre: the ball then acts like a weighted toy and no policy can stay on it.
    body.mass, body.ipos, body.explicitinertial = BALL_MASS, [0., 0., 0.], True
    body.inertia = [2. / 3. * BALL_MASS * BALL_RADIUS**2] * 3
    geom.friction = list(BALL_FRICTION)
    geom.priority = 2  # As in training: the ball's grip decides its contacts.
    geom.condim = 4
    geom.contype = geom.conaffinity = 1
    for key in spec.keys:
        key.qpos = [*key.qpos, 0., 0., BALL_RADIUS, 1., 0., 0., 0.]


def ball_pool(count):
    pool = RobotPool(count, "ground", add_ball)
    pool.set_loose(BALL)
    return pool


class MemoryActor(nn.Module):
    """A ball policy as exported: an LSTM with 256 cells in front of the usual layers."""

    def __init__(self, path):
        super().__init__()
        graph = onnx.load(str(path)).graph
        values = {item.name: torch.from_numpy(numpy_helper.to_array(item).copy()) for item in graph.initializer}
        lstm = next(node for node in graph.node if node.op_type == "LSTM")
        weight, recurrent, bias = (values[name][0] for name in lstm.input[1:4])
        order = [0, 2, 3, 1]  # ONNX keeps the gates as input, output, forget, cell; torch as input, forget, cell, output.
        pick = lambda tensor: torch.cat([tensor[256 * gate:256 * (gate + 1)] for gate in order])
        self.cell = nn.LSTMCell(61, 256)
        self.cell.load_state_dict(dict(weight_ih=pick(weight), weight_hh=pick(recurrent),
                                       bias_ih=pick(bias[:1024]), bias_hh=pick(bias[1024:])))
        self.mlp = nn.Sequential(nn.Linear(256, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
                                 nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 14))
        self.mlp.load_state_dict({name[4:]: value for name, value in values.items() if name.startswith("mlp.")})
        self.register_buffer("mean", values["obs_normalizer._mean"][0])
        self.register_buffer("std", values[graph.node[1].input[1]][0])
        self.memory = None

    def forget(self, ids, count):
        """Clear the memory of robots ``ids`` out of ``count``."""
        if self.memory is None or len(self.memory[0]) != count:
            self.memory = (torch.zeros(count, 256), torch.zeros(count, 256))
        for part in self.memory:
            part[ids] = 0.

    @torch.no_grad()
    def forward(self, obs):
        self.memory = self.cell((obs - self.mean) / self.std, self.memory)
        return self.mlp(self.memory[0])
