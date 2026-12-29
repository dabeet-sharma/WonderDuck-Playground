"""The balanced headstand pose, shared by training, tests and the balance check.

Both legs point up and the robot rests on the flat top of its head. The trunk
is at GOAL_PITCH, past the 170 degrees at which the robot counts the headstand
as reached. See "Pose" in experiments/headstand/README.md.
"""

import math
from pathlib import Path

from mjlab_microduck.wonderduck.robot.wonderduck_contact import GROUND_CONTACT_GEOMS

HEAD_GEOMS = tuple(GROUND_CONTACT_GEOMS[name] for name in ("head_roll", "head_bottom", "mouth"))

_LEG = dict(hip_pitch=-0.3, knee=0.0, ankle=0.3)
GOAL_POSE = {
    **{f"left_{name}": value for name, value in _LEG.items()},
    **{f"right_{name}": -value for name, value in _LEG.items()},
    "left_hip_yaw": 0.0, "right_hip_yaw": 0.0, "left_hip_roll": 0.0, "right_hip_roll": 0.0,
    "neck_pitch": 0.90, "head_pitch": 1.20, "head_yaw": 0.0, "head_roll": 0.0,
}
GOAL_PITCH = math.radians(174.0)
# A tip-over from standing, found by experiments/headstand/find_tip_over.py.
MOTION_FILE = Path(__file__).with_name("headstand_motion.json")
