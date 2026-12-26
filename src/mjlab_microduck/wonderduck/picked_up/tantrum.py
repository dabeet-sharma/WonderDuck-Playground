"""Write the kicking tantrum as an ONNX skill for the WonderDuck runtime.

The motion is authored, not trained: a duck that is held needs no balance, so
there is nothing for reinforcement learning to solve. The network keeps time
through its own previous action (observations 34 to 47): two limit cycles, one
for the legs and one for the head, that grow from any starting action to a fixed
size and then turn at a fixed rate.

It also has a landing reflex, and carries Hiwonder's standing policy for it.
Alternating kicks pull the two knees in opposite directions, so their average
sag stays near zero in the air. When a foot meets the floor both knees give way
and, within a few hundredths of a second, the standing policy takes the legs. It
keeps them for 0.4 s, and for as long as the knees carry weight. The first 0.4 s
of kicking cannot feel the floor, because the legs are still swinging into place.

The runtime stores the two timers as recurrent state, but sets them to zero each
time it repeats the skill. A landing must survive that, so while the standing
policy has the legs the head's yaw and roll are held at exactly zero. The next
step sees this in the previous action and starts the wait again if its timer is
gone.

    uv run python -m mjlab_microduck.wonderduck.picked_up.tantrum tantrum.onnx
"""

import argparse
import math
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, compose, helper, numpy_helper

TEACHER = Path(__file__).resolve().parents[1] / "teachers/standing.onnx"
CONTROL_HZ = 50.
JOINTS = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
          "neck_pitch", "head_pitch", "head_yaw", "head_roll",
          "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle")
KICK_HZ, SHAKE_HZ = 2.5, 1.7
# Radians. The legs spread first so that the feet cannot catch on each other.
SPREAD = .15
HIP, KNEE, ANKLE = .42, .50, .25
YAW, ROLL = .55, .16
NECK_BOB = .12
SAG = -.020       # radians of average knee sag that mean a kicking foot is on the floor
STANDING_SAG = -.045  # the same while the standing policy moves the legs
HOLD = 20.        # control steps for which the standing policy keeps the legs after a landing
CLEAR = 9.        # control steps without sag before kicking may resume
SETTLE = 18.      # control steps after kicking starts in which leg motion hides the sag
GROWTH = .14  # share of full size gained per control step


def is_kick(action):
    """Whether an action came from the kicking motion, not from the standing policy."""
    return bool(abs(action[JOINTS.index("left_hip_pitch")] - action[JOINTS.index("right_hip_pitch")]) < 1e-4)


def weights(kick_hz=KICK_HZ, shake_hz=SHAKE_HZ, size=1., spread=SPREAD):
    """Read the four phase values from the last action, then write the next one."""
    index = {name: i for i, name in enumerate(JOINTS)}
    amplitude = {"hip": HIP * size, "knee": KNEE * size, "yaw": YAW * size, "roll": ROLL * size}
    read = np.zeros((61, 4), np.float32)
    for column, (joint, scale) in enumerate((("left_hip_pitch", amplitude["hip"]),
                                             ("left_knee", amplitude["knee"]),
                                             ("head_yaw", amplitude["yaw"]),
                                             ("head_roll", amplitude["roll"]))):
        read[34 + index[joint], column] = 1. / scale
    turn = np.zeros((4, 4), np.float32)
    for start, hz in ((0, kick_hz), (2, shake_hz)):
        angle = math.tau * hz / CONTROL_HZ
        turn[start:start + 2, start:start + 2] = [[math.cos(angle), math.sin(angle)],
                                                  [-math.sin(angle), math.cos(angle)]]
    write = np.zeros((4, 14), np.float32)
    write[0, index["left_hip_pitch"]] = amplitude["hip"]
    write[1, index["left_knee"]] = amplitude["knee"]
    write[1, index["left_ankle"]] = ANKLE * size
    # The right leg's axes are mirrored, so equal signs make the legs alternate.
    write[0, index["right_hip_pitch"]] = amplitude["hip"]
    write[1, index["right_knee"]] = amplitude["knee"]
    write[1, index["right_ankle"]] = ANKLE * size
    write[2, index["head_yaw"]] = amplitude["yaw"]
    write[3, index["head_roll"]] = amplitude["roll"]
    write[2, index["neck_pitch"]] = 0.
    write[0, index["neck_pitch"]] = NECK_BOB * size
    pose = np.zeros((1, 14), np.float32)
    pose[0, index["left_hip_roll"]], pose[0, index["right_hip_roll"]] = -spread, spread
    return read, turn, write, pose


def build(**options):
    read, turn, write, pose = weights(**options)
    sag = np.zeros((61, 1), np.float32)
    for joint, side in (("left_knee", .5), ("right_knee", -.5)):
        sag[34 + JOINTS.index(joint)] = side
        sag[6 + JOINTS.index(joint)] = -side
    # Kicking moves both hips alike in motor angles; a balancing robot never does so exactly.
    twin = np.zeros((61, 1), np.float32)
    twin[34 + JOINTS.index("left_hip_pitch")], twin[34 + JOINTS.index("right_hip_pitch")] = 1., -1.
    still_head, head_sum = np.ones((1, 14), np.float32), np.zeros((61, 1), np.float32)
    for joint in ("head_yaw", "head_roll"):
        still_head[0, JOINTS.index(joint)] = 0.
        head_sum[34 + JOINTS.index(joint)] = 1.
    constants = {
        "twin": twin, "same": np.array(1e-4, np.float32), "settling": np.array(1. / SETTLE, np.float32),
        "sag": sag, "kick_limit": np.array(SAG, np.float32), "stand_limit": np.array(STANDING_SAG, np.float32),
        "still_head": still_head, "head_sum": head_sum, "hold": np.array(HOLD, np.float32), "half": np.array(.5, np.float32),
        "clear": np.array(CLEAR, np.float32),
        "zero": np.array(0, np.float32), "flat": np.array([1, 1], np.int64), "deep": np.array([1, 1, 1], np.int64),
        "read": read, "turn": turn, "write": write, "pose": pose,
        "pair": np.array([[1, 0], [1, 0], [0, 1], [0, 1]], np.float32),
        "nudge": np.array([[.02, 0, .02, 0]], np.float32),
        "tiny": np.array(1e-6, np.float32), "growth": np.array(GROWTH, np.float32),
        "one": np.array(1, np.float32),
    }
    nodes = [
        helper.make_node("MatMul", ["obs", "read"], ["seen"]),
        helper.make_node("Add", ["seen", "nudge"], ["phase"]),
        helper.make_node("Mul", ["phase", "phase"], ["squared"]),
        helper.make_node("MatMul", ["squared", "pair"], ["power"]),
        helper.make_node("Add", ["power", "tiny"], ["safe"]),
        helper.make_node("Sqrt", ["safe"], ["radius"]),
        # Grow by a fixed step up to the full size; anything larger is pulled back at once.
        helper.make_node("Add", ["radius", "growth"], ["grown"]),
        helper.make_node("Min", ["grown", "one"], ["goal"]),
        helper.make_node("Div", ["goal", "radius"], ["gain"]),
        helper.make_node("Transpose", ["pair"], ["unpair"], perm=[1, 0]),
        helper.make_node("MatMul", ["gain", "unpair"], ["gains"]),
        helper.make_node("Mul", ["phase", "gains"], ["sized"]),
        helper.make_node("MatMul", ["sized", "turn"], ["turned"]),
        helper.make_node("MatMul", ["turned", "write"], ["swing"]),
        helper.make_node("Add", ["swing", "pose"], ["kicks"]),
        # Landing reflex: choose who has the legs, and run the timer.
        helper.make_node("MatMul", ["obs", "sag"], ["knees"]),
        helper.make_node("Reshape", ["h_in", "flat"], ["timer"]),
        helper.make_node("Reshape", ["c_in", "flat"], ["settle"]),
        helper.make_node("MatMul", ["obs", "twin"], ["difference"]),
        helper.make_node("Abs", ["difference"], ["distance"]),
        helper.make_node("Less", ["distance", "same"], ["kicked"]),
        helper.make_node("Greater", ["settle", "zero"], ["swinging"]),
        helper.make_node("And", ["kicked", "swinging"], ["blind"]),
        helper.make_node("Not", ["blind"], ["feeling"]),
        helper.make_node("Where", ["kicked", "kick_limit", "stand_limit"], ["limit"]),
        helper.make_node("Less", ["knees", "limit"], ["sagging"]),
        helper.make_node("And", ["sagging", "feeling"], ["pressed"]),
        helper.make_node("Not", ["kicked"], ["still"]),
        # A head at exactly zero says that this skill was standing after a landing.
        helper.make_node("Abs", ["obs"], ["sizes"]),
        helper.make_node("MatMul", ["sizes", "head_sum"], ["head"]),
        helper.make_node("Less", ["head", "tiny"], ["centred"]),
        helper.make_node("And", ["centred", "still"], ["waiting"]),
        # A new tantrum always starts: the program that asked for it felt the lift, and a
        # standing policy flails too much in the air for the knees to say anything.
        helper.make_node("Or", ["kicked", "waiting"], ["begun"]),
        helper.make_node("And", ["pressed", "begun"], ["loaded"]),
        helper.make_node("Not", ["loaded"], ["free"]),
        helper.make_node("Greater", ["timer", "half"], ["known"]),
        helper.make_node("Where", ["known", "timer", "hold"], ["left"]),
        helper.make_node("Sub", ["left", "one"], ["less"]),
        helper.make_node("Greater", ["less", "half"], ["early"]),
        helper.make_node("And", ["waiting", "early"], ["blocked"]),
        helper.make_node("Not", ["blocked"], ["ready"]),
        helper.make_node("And", ["free", "ready"], ["kicking"]),
        helper.make_node("Mul", ["standing", "still_head"], ["stand"]),
        helper.make_node("Where", ["kicking", "kicks", "stand"], ["actions"]),
        # Weight on the knees keeps at least the shorter wait running.
        helper.make_node("Where", ["loaded", "clear", "one"], ["least"]),
        helper.make_node("Max", ["less", "least"], ["resting"]),
        helper.make_node("Where", ["waiting", "resting", "hold"], ["counted"]),
        helper.make_node("Where", ["kicking", "zero", "counted"], ["next"]),
        helper.make_node("Reshape", ["next", "deep"], ["h_out"]),
        helper.make_node("And", ["kicking", "still"], ["starting"]),
        helper.make_node("Sub", ["settle", "settling"], ["calmer"]),
        helper.make_node("Max", ["calmer", "zero"], ["settled"]),
        helper.make_node("Where", ["starting", "one", "settled"], ["next_settle"]),
        helper.make_node("Reshape", ["next_settle", "deep"], ["c_out"]),
    ]
    teacher = onnx.load(TEACHER)
    standing = compose.add_prefix(teacher, "stand/").graph
    # Both networks read the same observation; the standing one gets a name for its answer.
    rename = {standing.input[0].name: "obs", standing.output[0].name: "standing"}
    for node in standing.node:
        node.input[:] = [rename.get(name, name) for name in node.input]
        node.output[:] = [rename.get(name, name) for name in node.output]
    tensor = lambda name, shape: helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
    graph = helper.make_graph(
        [*standing.node, *nodes], "wonderduck_tantrum",
        [tensor("obs", [1, 61]), tensor("h_in", [1, 1, 1]), tensor("c_in", [1, 1, 1])],
        [tensor("actions", [1, 14]), tensor("h_out", [1, 1, 1]), tensor("c_out", [1, 1, 1])],
        [numpy_helper.from_array(value, name) for name, value in constants.items()] + list(standing.initializer))
    model = helper.make_model(graph, opset_imports=teacher.opset_import, ir_version=teacher.ir_version)
    # The runtime checks a skill's joint order and home pose against the robot's.
    notes = {entry.key: entry.value for entry in teacher.metadata_props}
    keep = ("joint_names", "default_joint_pos", "policy_joint_reference", "action_scale",
            "observation_names", "command_names", "collision_profile", "actuator_calibration")
    helper.set_model_props(model, {key: notes[key] for key in keep} | {"motion": "authored tantrum over the standing policy"})
    if tuple(notes["joint_names"].split(",")) != JOINTS:
        raise ValueError("The standing policy uses a different joint order")
    onnx.checker.check_model(model)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=float, default=1., help="Scale of the whole motion")
    args = parser.parse_args()
    if not 0 < args.size <= 1.3:
        parser.error("--size must be above 0 and at most 1.3")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build(size=args.size), args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
