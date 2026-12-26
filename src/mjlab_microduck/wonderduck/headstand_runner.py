"""Export headstand policies for the robot's built-in headstand slot."""

from pathlib import Path

from mjlab.rl.exporter_utils import attach_metadata_to_onnx

from .runner import WonderduckOnPolicyRunner


class HeadstandRunner(WonderduckOnPolicyRunner):
    def export_policy_to_onnx(self, path, filename="policy.onnx", verbose=False):
        super().export_policy_to_onnx(path, filename, verbose)
        # The robot refuses a headstand policy without this encoding.
        attach_metadata_to_onnx(str(Path(path) / filename),
                                {"command_encoding": "headstand_phase"})
