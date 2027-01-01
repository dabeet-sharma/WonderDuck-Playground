"""Write the swing controller as an ONNX skill for the WonderDuck runtime.

The network computes exactly what ``pump.Pump`` does. It has no trained weights.
The runtime keeps its 25 numbers of memory as if they were an LSTM's hidden
state, and clears them when the skill starts. The first command slot chooses
between pumping (1) and coming to rest (0).

    uv run python -m mjlab_microduck.wonderduck.swing.skill swing.onnx
"""

import argparse
import math
from pathlib import Path
import warnings

import numpy as np
import onnx
from onnx import helper
import torch

from .pump import (_PUMP_MAP, _PUMPED, _SEATED, _STEADY_MAP, BIAS_S, BRAKE_S, BRAKE_SHARE, BRAKE_SIZE,
                   CALM_S, CALM_SIZE, DT, EASE_S, JOINT_ORDER, KICK_S, LEAK_S, POSE_LIMITS, STEADY_LIMITS, SWING_RATE, Pump)

# Time, angle, turned angle, three gyro errors, share, calm, braking time, two flags, 14 first joint angles.
MEMORY = 25
TEACHER = Path(__file__).resolve().parents[1] / "teachers/standing.onnx"


class Network(torch.nn.Module):
    """``Pump.act`` in operations that ONNX has. See there for what it does."""

    def __init__(self, joints, home, pump):
        super().__init__()
        order = [JOINT_ORDER.index(joint) for joint in joints]  # The robot lists its joints differently.
        self.amplitude = pump.amplitude
        for name, value in dict(
                rest=(_SEATED * ~_PUMPED)[order] - home,
                pump_map=_PUMP_MAP[order].T, steady_map=_STEADY_MAP[order].T,
                mean=pump.movement[:, 0], cycle=pump.movement[:, 1:].T, steady=pump.steady.T,
                low=POSE_LIMITS[:, 0], high=POSE_LIMITS[:, 1], limit=STEADY_LIMITS, share=BRAKE_SHARE).items():
            self.register_buffer(name, torch.tensor(np.asarray(value), dtype=torch.float32))

    def forward(self, obs, h_in, c_in):
        time, angle, turned = (h_in[0, :, i:i + 1] for i in range(3))
        bias = h_in[0, :, 3:6]
        share, calm, braked = (h_in[0, :, i:i + 1] for i in range(6, 9))
        started, entered, start = h_in[0, :, 9:10], h_in[0, :, 10:11], h_in[0, :, 11:25]
        brake = obs[:, 48:49] < 0.5
        first = started == 0
        start = torch.where(first & ~brake, obs[:, 6:20], start)  # The joints, measured from the home pose.
        share = torch.where(first & brake, torch.ones_like(share), share)
        entered = torch.where(first & brake, torch.ones_like(entered), entered)
        bias = bias + DT / BIAS_S * (obs[:, :3] - bias)
        roll_rate, pitch_rate, yaw_rate = (obs[:, i:i + 1] - bias[:, i:i + 1] for i in range(3))
        angle = angle + DT * (pitch_rate - angle / LEAK_S)
        turned = turned + DT * (yaw_rate - turned / LEAK_S)
        forward = -pitch_rate / SWING_RATE
        size = torch.sqrt(angle * angle + forward * forward)
        braked = torch.where(brake, braked + DT, torch.zeros_like(braked))
        counted = torch.where(size < CALM_SIZE, torch.clamp(calm + DT, max=CALM_S), torch.zeros_like(calm))
        counted = torch.where((calm >= CALM_S) | (braked >= BRAKE_S),
                              torch.full_like(calm, CALM_S), counted)
        calm = torch.where(brake, counted, torch.zeros_like(calm))
        time = torch.where(~brake & (share == 0), torch.zeros_like(time), time)
        easing = torch.where(calm >= CALM_S, -torch.ones_like(share), torch.ones_like(share))
        share = torch.clamp(share + easing * DT / EASE_S, 0.0, 1.0)
        # The controller needs only the phase's cosine and sine. ONNX has no atan2.
        still = size < 1e-6
        length = torch.where(still, torch.ones_like(size), size)
        c = torch.where(still, torch.ones_like(size), angle / length)
        s = forward / length
        kick = (time < KICK_S) & ~brake
        c = torch.where(kick, torch.cos(SWING_RATE * time), c)
        s = torch.where(kick, torch.sin(SWING_RATE * time), s)
        cycle = torch.cat([c, s, c * c - s * s, 2 * c * s], -1) @ self.cycle
        pumping = torch.clamp((self.amplitude - size) / (0.15 * self.amplitude), 0.0, 1.0)
        braking = -torch.clamp(size / BRAKE_SIZE, max=1.0) * self.share
        effort = torch.where(brake, braking, pumping)
        values = torch.minimum(torch.maximum(self.mean + effort * cycle, self.low), self.high)
        lopsided = torch.cat([roll_rate, yaw_rate, turned], -1) @ self.steady
        lopsided = torch.minimum(torch.maximum(lopsided, -self.limit), self.limit)
        entered = torch.where(share >= 1.0, torch.ones_like(entered), entered)
        actions = share * (self.rest + values @ self.pump_map + lopsided @ self.steady_map)
        actions = actions + (1 - entered) * (1 - share) * start
        time = torch.where(share >= 1.0, time + DT, time)
        memory = [time, angle, turned, bias, share, calm, braked, torch.ones_like(started), entered, start]
        return actions, torch.cat(memory, -1)[None], c_in * 1.0


def build(path, pump=None):
    teacher = onnx.load(TEACHER)
    notes = {entry.key: entry.value for entry in teacher.metadata_props}
    joints = notes["joint_names"].split(",")
    home = np.array([float(value) for value in notes["default_joint_pos"].split(",")])
    state = torch.zeros(1, 1, MEMORY)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            Network(joints, home, pump or Pump()).eval(), (torch.zeros(1, 61), state, state), str(path), dynamo=False,
            opset_version=17, input_names=["obs", "h_in", "c_in"], output_names=["actions", "h_out", "c_out"])
    model = onnx.load(path)
    model.ir_version = teacher.ir_version
    # The runtime checks a skill's joint order and home pose against the robot's.
    keep = ("joint_names", "default_joint_pos", "policy_joint_reference", "action_scale",
            "observation_names", "command_names", "collision_profile", "actuator_calibration")
    helper.set_model_props(model, {key: notes[key] for key in keep} | {"motion": "swing pumping, not trained"})
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--amplitude", type=float, default=0.85,
                        help="swing size in radians where pumping eases off; start small on a real robot")
    args = parser.parse_args()
    if not 0.1 <= args.amplitude <= 0.85:
        parser.error("--amplitude must be from 0.1 to 0.85")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    build(args.output, Pump(amplitude=args.amplitude))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
