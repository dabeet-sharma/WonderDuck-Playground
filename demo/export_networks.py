"""Write every network the browser demo uses, one file each, so a skill downloads only its own.

    uv run python demo/export_networks.py

A file holds a short list of steps (subtract, multiply by a matrix, ...) and the numbers they
use. demo/src/network.js runs the steps. Each file also carries two inputs with the answers
that onnxruntime gives for them, which demo/tests/networks.mjs checks.
"""

import json
from pathlib import Path
import struct

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort

from mjlab_microduck.wonderduck.soccer import arena

ASSETS = Path(__file__).parent / "assets"
POLICIES = Path(__file__).parents[1] / "policies"
TEACHERS = arena.WALKING_POLICY.parent
NETWORKS = {
    "stand": TEACHERS / "standing.onnx", "walk": TEACHERS / "walking.onnx",
    "run": "running/policy.onnx", "flip": "front-flip/policy.onnx",
    "cartwheel": "cartwheel/policy.onnx", "cartwheel-left": "cartwheel/policy-left.onnx",
    "breakdance": "breakdance/policy.onnx", "moonwalk": "moonwalk/policy.onnx", "pirouette": "pirouette/policy.onnx",
    "headstand": "headstand/policy.onnx", "headstand-down": "headstand/down.onnx", "jump-rope": "jump-rope/policy.onnx",
    "limbo": "limbo/policy.onnx", "long-jump": "long-jump/policy.onnx",
    "pogo": "pogo-stick/policy.onnx", "pogo-still": "pogo-stick/still.onnx",
    "basketball": "basketball/policy.onnx", "basketball-steer": "basketball-steer/policy.onnx",
    "basketball-down": "basketball/down.onnx", "stairs": "stairs/policy.onnx", "balance-beam": "balance-beam/policy.onnx",
}
SAME = ("Unsqueeze", "Squeeze")  # One robot at a time, so these change nothing.
PLAIN = {"Sub": "sub", "Div": "div", "Add": "add", "Mul": "mul", "Elu": "elu", "Relu": "relu", "MatMul": "matmul",
         "Concat": "concat"}


def steps(path):
    """The network as steps and numbers."""
    graph = onnx.load(path).graph
    numbers = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    steps, alias = [], {}
    see = lambda name: alias.get(name, name)
    for node in graph.node:
        kind, out = node.op_type, node.output[0]
        attributes = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        ins = [see(name) for name in node.input]
        if kind == "Constant":
            numbers[out] = numpy_helper.to_array(attributes["value"])
        elif kind in SAME:
            alias[out] = ins[0]
        elif kind in PLAIN:
            steps.append({"do": PLAIN[kind], "in": ins, "out": out})
        elif kind == "Gemm":
            if attributes != {"alpha": 1., "beta": 1., "transB": 1}:
                raise ValueError(f"{path}: unusual Gemm")
            steps.append({"do": "layer", "in": ins, "out": out})
        elif kind == "Clip":
            steps.append({"do": "clip", "in": ins[:1], "out": out, "low": float(numbers.pop(ins[1])),
                          "high": float(numbers.pop(ins[2]))})
        elif kind == "Slice":
            start, end, axis, stride = (int(numbers.pop(name)[0]) for name in ins[1:])
            if (axis, stride) != (1, 1):
                raise ValueError(f"{path}: unusual Slice")
            steps.append({"do": "slice", "in": ins[:1], "out": out, "from": start, "to": end})
        elif kind == "Gather":
            steps.append({"do": "gather", "in": ins[:1], "out": out, "order": numbers.pop(ins[1]).tolist()})
        elif kind == "LSTM":
            # Gates in the order in, out, forget, cell. The two sets of offsets always add up.
            size = attributes["hidden_size"]
            offsets = numbers.pop(ins[3])[0]
            numbers[ins[3]] = offsets[:4 * size] + offsets[4 * size:]
            alias[node.output[0]] = node.output[1]
            steps.append({"do": "memory", "in": [ins[0], ins[1], ins[2], ins[3]], "out": node.output[1], "size": size})
        else:
            raise ValueError(f"{path}: the browser cannot do {kind}")
    used = {name for step in steps for name in step["in"]}
    numbers = {name: np.asarray(value, np.float32) for name, value in numbers.items() if name in used}
    answer = see(graph.output[0].name)
    return steps, numbers, answer


def examples(path):
    """Two inputs in a row and what the network answers."""
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    state = {i.name: np.zeros([d if isinstance(d, int) else 1 for d in i.shape], np.float32)
             for i in session.get_inputs()[1:]}
    pairs = []
    for _ in range(2):
        seen = rng.normal(0, .3, (1, 61)).astype(np.float32)
        action, *after = session.run(None, {"obs": seen, **state})
        state = dict(zip(state, after))
        pairs.append([seen[0].tolist(), action[0].tolist()])
    return pairs


def write(name, path):
    todo, numbers, answer = steps(path)
    table, at = {}, 0
    for key, value in numbers.items():
        table[key] = [at, *value.shape]
        at += value.size
    notes = {entry.key: entry.value for entry in onnx.load(path).metadata_props}
    # The pose that joint angles and actions are counted from: the home pose, rounded as the exporter wrote it.
    reference = [float(value) for value in notes.get("policy_joint_reference", notes["default_joint_pos"]).split(",")]
    head = json.dumps({"steps": todo, "numbers": table, "answer": answer, "examples": examples(path),
                       "reference": np.asarray(reference, np.float32).tolist(),
                       # Whether targets are kept inside the joints' travel, as the robot's program does.
                       "clip": notes.get("absolute_position_target_bounds") == "public_hard_limits"}).encode()
    head += b" " * (-(4 + len(head)) % 4)
    target = ASSETS / "networks" / f"{name}.bin"
    target.write_bytes(struct.pack("<I", len(head)) + head
                       + b"".join(np.ascontiguousarray(value, "<f4").tobytes() for value in numbers.values()))
    return target.stat().st_size


def main():
    (ASSETS / "networks").mkdir(parents=True, exist_ok=True)
    for name, path in NETWORKS.items():
        print(f"{name}: {write(name, path if isinstance(path, Path) else POLICIES / path) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
