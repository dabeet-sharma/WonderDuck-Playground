"""Write the bicycle rider as an ONNX skill for the WonderDuck runtime.

The network computes exactly what ``rider.Rider`` does. It has no trained
weights and keeps no memory.

    uv run python -m mjlab_microduck.wonderduck.bicycle.skill bicycle.onnx
"""

import argparse
import math
from pathlib import Path
import warnings

import numpy as np
import onnx
from onnx import helper
import torch

from .model import CRANK, HEAD_ANGLE, HIP, JOINTS, PEDAL, REAR_HUB, SHIN, THIGH, WHEELBASE, WHEEL_RADIUS
from .rider import LEFT, MAX_SPEED, MAX_TURN, RIGHT, YAW, Gains

TEACHER = Path(__file__).resolve().parents[1] / "teachers/standing.onnx"
REACH = (float(np.hypot(*THIGH)), float(np.hypot(*SHIN)))
THIGH_ANGLE = math.atan2(THIGH[1], THIGH[0])


def atan2(y, x):
    """ONNX has no atan2."""
    safe = torch.where(x.abs() < 1e-9, torch.full_like(x, 1e-9), x)
    half_turn = torch.where(y < 0, torch.full_like(y, -math.pi), torch.full_like(y, math.pi))
    return torch.atan(y / safe) + torch.where(safe < 0, half_turn, torch.zeros_like(y))


def wrap(angle):
    return angle - 2 * math.pi * torch.floor((angle + math.pi) / (2 * math.pi))


def turn_plane(angle, vector):
    c, s = torch.cos(angle), torch.sin(angle)
    x, z = float(vector[0]), float(vector[1])
    return x * c + z * s, -x * s + z * c


class Network(torch.nn.Module):
    """``rider.Rider.act`` in operations that ONNX has. See there for what it does."""

    def __init__(self, home, gains):
        super().__init__()
        self.gains = gains
        self.register_buffer("home", torch.tensor(np.asarray(home), dtype=torch.float32))

    def pedal(self, hip, knee, ankle):
        parts = [turn_plane(hip, THIGH), turn_plane(hip - knee, SHIN), turn_plane(hip - knee + ankle, PEDAL)]
        return sum(p[0] for p in parts), sum(p[1] for p in parts)

    def phase(self, joints):
        left = self.pedal(*(joints[:, i] for i in LEFT))
        right = self.pedal(*(-joints[:, i] for i in RIGHT))
        return atan2(left[0] - right[0], left[1] - right[1])

    def legs(self, phase):
        """Hip, knee and ankle of the left leg with its pedal at ``phase``."""
        x = float(REAR_HUB[0] - HIP[0] - PEDAL[0]) + CRANK * torch.sin(phase)
        z = float(REAR_HUB[1] - HIP[1] - PEDAL[1]) + CRANK * torch.cos(phase)
        a, b = REACH
        bend = torch.acos(torch.clamp((x * x + z * z - a * a - b * b) / (2 * a * b), -1.0, 1.0))
        thigh = atan2(z, x) - atan2(b * torch.sin(bend), a + b * torch.cos(bend))
        hip = wrap(THIGH_ANGLE - thigh)
        knee = wrap(hip - wrap(-math.pi / 2 - thigh - bend))
        return torch.stack([hip, knee, knee - hip], -1)

    def push(self, phase, effort):
        return self.legs(phase) + effort[:, None] * (self.legs(phase + 0.05) - self.legs(phase - 0.05)) / 0.1

    def forward(self, obs):
        g = self.gains
        joints, speeds = obs[:, 6:20] + self.home, obs[:, 20:34]
        speed = torch.clamp(obs[:, 48], 0.0, MAX_SPEED)
        turn = torch.clamp(obs[:, 50], -MAX_TURN, MAX_TURN)

        phase = self.phase(joints)
        cadence = wrap(self.phase(joints + 0.005 * speeds) - self.phase(joints - 0.005 * speeds)) / 0.01
        wanted = speed / WHEEL_RADIUS
        effort = torch.clamp(g.effort * wanted + g.pace * (wanted - cadence), -g.max_effort, g.max_effort)

        lean = atan2(-obs[:, 4], -obs[:, 5])
        pace = torch.clamp(cadence.abs() * WHEEL_RADIUS, min=0.25)
        missing = torch.clamp(turn - obs[:, 2], -1.5, 1.5)
        lean_goal = -pace * (turn + g.turn * missing) / 9.81
        ahead = turn * WHEELBASE / (pace * math.sin(HEAD_ANGLE))
        steer = ahead - (0.5 / pace) ** 2 * (g.lean * (lean - lean_goal) + g.lean_rate * obs[:, 0])
        steer = torch.clamp(steer, -g.max_steer, g.max_steer)

        phase = phase + g.delay * cadence
        left, right = self.push(phase, effort), -self.push(phase + math.pi, effort)
        joint = [torch.zeros_like(phase)] * len(JOINTS)
        for i, (a, b) in enumerate(zip(LEFT, RIGHT)):
            joint[a], joint[b] = left[:, i], right[:, i]
        joint[YAW] = steer
        return torch.stack(joint, -1) - self.home


def build(path, gains=Gains()):
    teacher = onnx.load(TEACHER)
    notes = {entry.key: entry.value for entry in teacher.metadata_props}
    if tuple(notes["joint_names"].split(",")) != JOINTS:
        raise ValueError("The standing policy uses a different joint order")
    home = [float(value) for value in notes["default_joint_pos"].split(",")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(Network(home, gains).eval(), (torch.zeros(1, 61),), str(path), dynamo=False,
                          opset_version=17, input_names=["obs"], output_names=["actions"])
    model = onnx.load(path)
    model.ir_version = teacher.ir_version
    # The runtime checks a skill's joint order and home pose against the robot's.
    keep = ("joint_names", "default_joint_pos", "policy_joint_reference", "action_scale",
            "observation_names", "command_names", "collision_profile", "actuator_calibration")
    helper.set_model_props(model, {key: notes[key] for key in keep} | {"motion": "bicycle rider, not trained"})
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    build(args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
