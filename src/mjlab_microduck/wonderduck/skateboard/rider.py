"""Keep the WonderDuck balanced on its skateboard and steer by leaning.

This is plain feedback, not a trained policy. It uses only what the robot can
measure: which way is down, and how fast the trunk turns. It cannot push the
board along, so a person or a slope has to get it rolling.
"""

from dataclasses import dataclass

import numpy as np

from .simulate import CONTROL_DT, JOINTS

ANKLE, HIP, KNEE = (JOINTS.index(f"left_{name}") for name in ("ankle", "hip_pitch", "knee"))
HEAD_YAW = JOINTS.index("head_yaw")
MIRROR = 9  # From a left leg joint to the same one on the right, which turns the other way.


@dataclass
class RiderCfg:
    # Found by a random search over simulated rides, then rounded.
    stance: tuple = (-.17, .02, -.17)  # Added to the home pose: ankle, hip pitch, knee.
    ankle_gains: tuple = (2.9, .45)    # Per unit of forward lean, and per rad/s.
    hip_gains: tuple = (5., .12)
    limit: float = .6                  # Largest correction, rad.
    lean_per_heading: float = .15
    lean_damping: float = .03
    max_lean: float = .07              # Forward component of gravity, about 4 degrees.
    look: float = 1.                   # Head turned towards the way it rides, rad.
    ease_in: float = .5                # Seconds before steering has full effect.


class Rider:
    """``act`` returns 14 joint targets, 50 times a second."""

    def __init__(self, home, cfg=None):
        self.home, self.cfg = np.array(home, float), cfg or RiderCfg()
        self.reset()

    def reset(self):
        self.heading = self.time = 0.

    def act(self, gravity, gyro, heading=0.):
        """``gravity`` is a unit vector and ``gyro`` rad/s, both in the trunk's frame.

        ``heading`` is where to ride, in radians to the left of the direction at the start.
        """
        cfg = self.cfg
        self.heading += gyro[2] * CONTROL_DT
        self.time += CONTROL_DT
        share = min(1., self.time / cfg.ease_in)
        # Facing sideways, leaning forward turns right and leaning back turns left.
        lean = -cfg.lean_per_heading * (heading - self.heading) + cfg.lean_damping * gyro[2]
        error = gravity[0] - share * np.clip(lean, -cfg.max_lean, cfg.max_lean)
        targets = self.home.copy()
        corrections = (cfg.ankle_gains[0] * error + cfg.ankle_gains[1] * gyro[1],
                       cfg.hip_gains[0] * error + cfg.hip_gains[1] * gyro[1], 0.)
        for joint, offset, correction in zip((ANKLE, HIP, KNEE), cfg.stance, corrections):
            change = np.clip(offset + correction, -cfg.limit, cfg.limit)
            targets[joint] += change
            targets[joint + MIRROR] -= change
        targets[HEAD_YAW] = share * cfg.look
        return targets
