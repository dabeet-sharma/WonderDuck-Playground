"""Write the bicycle rider as an ONNX skill for the WonderDuck runtime.

The network computes exactly what ``rider.Rider`` does. It has no trained
weights. The runtime keeps its two numbers of memory, how far the bicycle has
turned beyond what was asked and how crooked its sensor or load is, as if they
were an LSTM's hidden state. It clears them when the skill starts or repeats:
the duck then takes a new straight line and may veer for a second.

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
from .rider import (ARM_ERROR, CONTROL_DT, CREEP, HUB_ERROR, LEARNING, LEFT, MAX_SPEED, MAX_TURN, REACHABLE,
                    RIGHT, SETTLING, STOPPED, TIPPED, TURN_LIMIT, YAW, Gains)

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

    def feet(self, joints):
        """Both pedal axles, as x and z of the left and of the right one."""
        return (*self.pedal(*(joints[:, i] for i in LEFT)), *self.pedal(*(-joints[:, i] for i in RIGHT)))

    def phase(self, joints):
        x, z, u, w = self.feet(joints)
        return atan2(x - u, z - w)

    def on_pedals(self, joints):
        x, z, u, w = self.feet(joints)
        middle = torch.sqrt(((x + u) / 2 + float(HIP[0]) - REAR_HUB[0]) ** 2
                            + ((z + w) / 2 + float(HIP[1]) - REAR_HUB[1]) ** 2)
        arm = torch.sqrt((x - u) ** 2 + (z - w) ** 2) / 2
        return (middle < HUB_ERROR) & ((arm - CRANK).abs() < ARM_ERROR)

    def legs(self, phase, effort):
        """Hip, knee and ankle of the left leg, aiming ``effort`` crank lengths beyond ``phase``."""
        sin, cos = torch.sin(phase), torch.cos(phase)
        x = float(REAR_HUB[0] - HIP[0] - PEDAL[0]) + CRANK * (sin + effort * cos)
        z = float(REAR_HUB[1] - HIP[1] - PEDAL[1]) + CRANK * (cos - effort * sin)
        a, b = REACH
        bend = torch.acos(torch.clamp((x * x + z * z - a * a - b * b) / (2 * a * b), -1.0, 1.0))
        thigh = atan2(z, x) - atan2(b * torch.sin(bend), a + b * torch.cos(bend))
        hip = wrap(THIGH_ANGLE - thigh)
        knee = wrap(hip - wrap(-math.pi / 2 - thigh - bend))
        return torch.stack([hip, knee, knee - hip], -1)

    def pose(self, phase, steer, effort):
        left, right = self.legs(phase, effort), -self.legs(phase + math.pi, effort)
        joint = [torch.zeros_like(phase)] * len(JOINTS)
        for i, (a, b) in enumerate(zip(LEFT, RIGHT)):
            joint[a], joint[b] = left[:, i], right[:, i]
        joint[YAW] = steer
        return torch.stack(joint, -1)

    def forward(self, obs, h_in, c_in):
        g = self.gains
        joints, speeds, last = obs[:, 6:20] + self.home, obs[:, 20:34], obs[:, 34:48] + self.home
        speed = torch.clamp(obs[:, 48], 0.0, MAX_SPEED)
        asked = torch.clamp(obs[:, 50], -MAX_TURN, MAX_TURN)
        nothing, stop = torch.zeros_like(speed), speed <= 0.0

        heading = torch.clamp(h_in[0, :, 0] + (obs[:, 2] - asked) * CONTROL_DT, -g.max_heading, g.max_heading)
        heading = torch.where(stop, nothing, heading)
        turn = torch.where(stop, asked, torch.clamp(asked - g.heading * heading, -TURN_LIMIT, TURN_LIMIT))

        phase = self.phase(joints)
        cadence = wrap(self.phase(joints + 0.005 * speeds) - self.phase(joints - 0.005 * speeds)) / 0.01
        rolling = cadence * WHEEL_RADIUS
        wanted = torch.maximum(speed, rolling - g.slow_down)
        wanted = torch.minimum(wanted, torch.clamp(rolling, min=0.0) + g.pull_away) / WHEEL_RADIUS
        effort = torch.clamp(g.effort * wanted + g.pace * (wanted - cadence), -g.max_effort, g.max_effort)

        lean = atan2(-obs[:, 4], -obs[:, 5])
        pace = torch.clamp(rolling.abs(), min=0.25)
        missing = torch.clamp(turn - obs[:, 2], -1.5, 1.5)
        crooked = torch.clamp(lean + rolling * obs[:, 2] / 9.81, -g.max_trim, g.max_trim)
        trim = h_in[0, :, 1]
        parked = stop & (rolling.abs() < STOPPED)
        riding = self.on_pedals(joints) & (-obs[:, 5] >= TIPPED) & ~parked
        trim = torch.where(riding & (rolling > LEARNING), trim + g.trim * CONTROL_DT * (crooked - trim), trim)
        lean_goal = trim - pace * (turn + g.turn * missing) / 9.81
        ahead = turn * WHEELBASE / (pace * math.sin(HEAD_ANGLE))
        steer = ahead - (0.5 / pace) ** 2 * (g.lean * (lean - lean_goal) + g.lean_rate * obs[:, 0])
        steer = torch.clamp(steer, -g.max_steer, g.max_steer)
        steer = torch.where(stop, steer * torch.clamp((rolling.abs() - STOPPED) / 0.15, 0.0, 1.0), steer)
        steer = steer + g.lead * (steer - joints[:, YAW])

        level = lambda angle: torch.where(torch.sin(angle) < 0, nothing - math.pi / 2, nothing + math.pi / 2)
        settle = g.hold * wrap(level(self.phase(last)) - phase) - g.settle * cadence
        settle = torch.clamp(settle, -g.max_hold, g.max_hold)
        waiting = torch.minimum(torch.maximum(last, joints - REACHABLE), joints + REACHABLE)
        waiting = waiting + torch.clamp(self.pose(level(phase), nothing, nothing) - waiting, -CREEP, CREEP)

        target = self.pose(phase + g.delay * cadence, steer, effort)
        standing = last + torch.clamp(self.pose(phase, nothing, settle) - last, -SETTLING, SETTLING)
        target = torch.where(parked[:, None], standing, target)
        target = torch.where((-obs[:, 5] < TIPPED)[:, None], self.pose(phase, nothing, nothing), target)
        target = torch.where(self.on_pedals(joints)[:, None], target, waiting)
        return target - self.home, torch.stack([heading, trim], -1)[None], c_in * 1.0


def build(path, gains=Gains()):
    teacher = onnx.load(TEACHER)
    notes = {entry.key: entry.value for entry in teacher.metadata_props}
    if tuple(notes["joint_names"].split(",")) != JOINTS:
        raise ValueError("The standing policy uses a different joint order")
    home = [float(value) for value in notes["default_joint_pos"].split(",")]
    state = torch.zeros(1, 1, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            Network(home, gains).eval(), (torch.zeros(1, 61), state, state), str(path), dynamo=False,
            opset_version=17, input_names=["obs", "h_in", "c_in"], output_names=["actions", "h_out", "c_out"])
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
