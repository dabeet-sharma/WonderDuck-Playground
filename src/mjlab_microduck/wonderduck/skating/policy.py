"""A trained skating policy as a stand-in for the written gait."""

from pathlib import Path

import numpy as np

from .gait import JOINTS, Skater

TOP_SPEED, TOP_TURN = .9, 1.2   # What full push and full turn ask for, in m/s and rad/s.
COMMAND_FILTER = .2             # The robot smooths its commands the same way.


class LearnedSkater:
    """Drop-in for ``gait.Skater`` that runs an ONNX policy with the 61 values of the walking slot."""

    def __init__(self, path, home, dt=.02):
        import onnxruntime
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(str(Path(path)), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.home, self.dt = np.asarray(home), dt
        assert self.home.shape == (len(JOINTS),)
        self.reset()

    def reset(self, phase=0.):
        self.action, self.command = np.zeros(14), np.zeros(3)
        self.joints = self.velocity = None

    def step(self, gyro, gravity, joints, push, turn):
        wanted = np.array([TOP_SPEED * np.clip(push, 0., 1.), 0., TOP_TURN * np.clip(turn, -1., 1.)])
        self.command += COMMAND_FILTER * (wanted - self.command)
        joints = np.asarray(joints)
        # The servos report speed; here it comes from two readings, which also makes it one step late.
        velocity = np.zeros(14) if self.joints is None else (joints - self.joints) / self.dt
        self.joints = joints
        observation = np.concatenate([gyro, gravity, joints - self.home, velocity, self.action,
                                      self.command, np.zeros(10)]).astype(np.float32)
        self.action = self.session.run(None, {self.input: observation[None]})[0][0].astype(float)
        return self.home + self.action


def make_skater(gait, home):
    """The written gait for a ``GaitCfg``, or a trained policy for the path of an ONNX file."""
    return LearnedSkater(gait, home) if isinstance(gait, (str, Path)) else Skater(gait)
