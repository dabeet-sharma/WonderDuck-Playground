"""Make the cartwheel go to the other side.

    uv run python -m mjlab_microduck.wonderduck.cartwheel.mirror policy.onnx policy-left.onnx

The duck is built the same on both sides, so no training is needed: the new file shows
the policy everything as in a mirror, and mirrors what it answers.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from mjlab_microduck.tasks.symmetry import _JOINT_PERM, _JOINT_SIGN, _OBS_PERM, _OBS_SIGN


def mirror(source, target):
    """Write ``source`` to ``target`` with left and right swapped on the way in and out."""
    model = onnx.load(str(source))
    graph = model.graph
    (seen,), (answer,) = graph.input, graph.output
    for node in graph.node:
        node.input[:] = ["mirror.seen" if name == seen.name else name for name in node.input]
        node.output[:] = ["mirror.answer" if name == answer.name else name for name in node.output]
    constants = dict(seen_order=np.array(_OBS_PERM, np.int64), seen_sign=np.array(_OBS_SIGN, np.float32),
                     answer_order=np.array(_JOINT_PERM, np.int64), answer_sign=np.array(_JOINT_SIGN, np.float32))
    graph.initializer.extend(numpy_helper.from_array(value, f"mirror.{name}") for name, value in constants.items())
    before = [helper.make_node("Gather", [seen.name, "mirror.seen_order"], ["mirror.swapped"], axis=1),
              helper.make_node("Mul", ["mirror.swapped", "mirror.seen_sign"], ["mirror.seen"])]
    after = [helper.make_node("Gather", ["mirror.answer", "mirror.answer_order"], ["mirror.back"], axis=1),
             helper.make_node("Mul", ["mirror.back", "mirror.answer_sign"], [answer.name])]
    nodes = [*before, *graph.node, *after]
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(target))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    mirror(args.source, args.target)


if __name__ == "__main__":
    main()
