"""The driving pose, and the policy file that lets the robot hold it and press the pedals.

    uv run python -m mjlab_microduck.wonderduck.kart.pose drive.onnx

The motion is written by hand, not trained: a seated duck has no balance to keep. The file goes into the slot of the
robot's sitting policy, because that slot stays on until it is told otherwise and still receives the head and body
commands while the duck sits. So `sit_toggle` gets the duck into its driving pose, `robot.head` turns its head, and the
body command carries the pedals: roll is the left pedal and pitch the right one, each from 0 to 1. When the program
that drives stops, the robot sets the body command to zero, and both feet come off the pedals.
"""

import argparse
from pathlib import Path

import numpy as np

JOINTS = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
          "neck_pitch", "head_pitch", "head_yaw", "head_roll",
          "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle")
# Hiwonder's standing pose, which the robot's policies count from.
HOME = np.array([-.010737865515, -.073631077819, -.386563158547, 0., .386563158547, .411106851153, .349747619638, 0., 0.,
                 .010737865515, .073631077819, .386563158547, 0., -.386563158547])
HIP, KNEE = -1.45, .10             # legs forward, feet upright in front of the pedals
FOOT_OFF, FOOT_DOWN = .06, .85     # ankle angle with the foot just off the pedal, and pressing it fully
NECK, HEAD = .30, .77              # leans the head so that the camera sees the floor ahead
LEG_STEP, FOOT_STEP, HEAD_STEP = .03, .09, .08     # largest change per 20 ms

# Where each command is among the policy's 61 inputs.
LAST_ACTION, SIT_FLAG, HEAD_COMMAND, LEFT_PEDAL, RIGHT_PEDAL = 34, 48, 51, 56, 57


def driving_pose():
    pose = dict(left_hip_yaw=0., left_hip_roll=0., left_hip_pitch=HIP, left_knee=KNEE, left_ankle=FOOT_OFF,
                neck_pitch=NECK, head_pitch=HEAD, head_yaw=0., head_roll=0.)
    pose.update({name.replace("left", "right"): -value for name, value in pose.items() if name.startswith("left")})
    return np.array([pose[name] for name in JOINTS])


def matrices():
    """The policy as arithmetic: action = last + clip(wanted - last), wanted = flag * seat + commands * W."""
    seat = driving_pose() - HOME
    gains = np.zeros((61, 14))
    gains[SIT_FLAG] = seat
    travel = FOOT_DOWN - FOOT_OFF
    gains[LEFT_PEDAL, JOINTS.index("left_ankle")] = travel
    gains[RIGHT_PEDAL, JOINTS.index("right_ankle")] = -travel
    for i in range(4):
        gains[HEAD_COMMAND + i, JOINTS.index("neck_pitch") + i] = 1.
    step = np.array([HEAD_STEP if "head" in n or "neck" in n else FOOT_STEP if "ankle" in n else LEG_STEP for n in JOINTS])
    return gains, step


class FootDriver:
    """What drive.onnx does, for the simulator."""

    def __init__(self):
        self.gains, self.step = matrices()
        self.last = driving_pose() - HOME

    def targets(self, left, right, head=(0., 0., 0., 0.), seated=True):
        """Joint targets, in rad, for pedals between 0 and 1."""
        seen = np.zeros(61)
        seen[SIT_FLAG], seen[LEFT_PEDAL], seen[RIGHT_PEDAL] = seated, *np.clip((left, right), 0., 1.)
        seen[HEAD_COMMAND:HEAD_COMMAND + 4] = head
        self.last = self.last + np.clip(seen @ self.gains - self.last, -self.step, self.step)
        return HOME + self.last


def build():
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    gains, step = matrices()
    pick = np.zeros((61, 14))
    pick[LAST_ACTION:LAST_ACTION + 14] = np.eye(14)
    low, high = np.full(61, -np.inf), np.full(61, np.inf)
    low[[LEFT_PEDAL, RIGHT_PEDAL]], high[[LEFT_PEDAL, RIGHT_PEDAL]] = 0., 1.
    values = dict(gains=gains, pick=pick, step=step[None], back=-step[None], low=low[None], high=high[None])
    nodes = [
        helper.make_node("Max", ["obs", "low"], ["above"]),
        helper.make_node("Min", ["above", "high"], ["seen"]),
        helper.make_node("MatMul", ["seen", "gains"], ["wanted"]),
        helper.make_node("MatMul", ["obs", "pick"], ["last"]),
        helper.make_node("Sub", ["wanted", "last"], ["change"]),
        helper.make_node("Max", ["change", "back"], ["slow"]),
        helper.make_node("Min", ["slow", "step"], ["limited"]),
        helper.make_node("Add", ["last", "limited"], ["actions"]),
    ]
    graph = helper.make_graph(
        nodes, "wonderkart_drive", [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 61])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 14])],
        [numpy_helper.from_array(value.astype(np.float32), name) for name, value in values.items()])
    walking = onnx.load(Path(__file__).resolve().parents[1] / "teachers/walking.onnx")
    model = helper.make_model(graph, opset_imports=walking.opset_import, ir_version=walking.ir_version)
    notes = {entry.key: entry.value for entry in walking.metadata_props}
    if tuple(notes["joint_names"].split(",")) != JOINTS:
        raise ValueError("the robot's policies use another joint order")
    home = ",".join(f"{value:.9f}" for value in HOME)
    helper.set_model_props(model, dict(joint_names=notes["joint_names"], default_joint_pos=home, policy_joint_reference=home,
                                       action_scale="1.0", motion="authored go-kart driving"))
    onnx.checker.check_model(model)
    return model


def main():
    import onnx

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    onnx.save(build(), args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
