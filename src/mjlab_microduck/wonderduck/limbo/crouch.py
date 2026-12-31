"""Find how the duck folds up: a row of balanced crouches from standing to the lowest one.

    uv run python -m mjlab_microduck.wonderduck.limbo.crouch crouches.json

Knees and neck go evenly from standing to the end of the fold. For each step, the hips are
turned until the weight is over the feet, with both feet flat and the trunk level. The end
is the lowest crouch that a random search found, just before the head would press on the trunk.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from ..running.fastsim import light_model

STEPS = 13
KNEE, NECK, HEAD = 1.269, -1.4834, 1.3202  # The end of the fold, radians.
WEIGHT = -.0072, .0050  # Where the weight is, ahead of the middle of the feet: standing and folded, metres.


class Poses:
    def __init__(self):
        self.model, _ = light_model("full")
        self.data = mujoco.MjData(self.model)
        self.home = self.model.key("home").qpos.copy()
        self.foot = self.model.body("left_foot").id
        self.feet = [self.model.geom(f"{side}_foot_collision").id for side in ("left", "right")]

    def points(self, geom):
        mesh = self.model.geom_dataid[geom]
        start = self.model.mesh_vertadr[mesh]
        points = self.model.mesh_vert[start:start + self.model.mesh_vertnum[mesh]]
        return points @ self.data.geom_xmat[geom].reshape(3, 3).T + self.data.geom_xpos[geom]

    def look(self, hip, knee, neck, head):
        """Joints of the pose, its height, and how far its weight is ahead of the middle of the feet."""
        joints = self.home[7:21].copy()
        joints[2:7] = hip, knee, knee - hip, neck, head
        joints[11:14] = -joints[2:5]
        model, data = self.model, self.data
        data.qpos[:] = self.home
        data.qpos[7:21] = joints
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        soles = np.concatenate([self.points(foot) for foot in self.feet])
        floor = soles[:, 2].min()
        flat = soles[soles[:, 2] < floor + .003, 0]
        top = max(self.points(geom)[:, 2].max() for geom in range(1, model.ngeom))
        weight = data.subtree_com[model.body("trunk_base").id, 0]
        return joints, top - floor, weight - (flat.min() + flat.max()) / 2


def fold():
    """Height and joints of every crouch, from standing down."""
    poses, tops, rows = Poses(), [], []
    start = poses.home[7:21]
    for share in np.linspace(0, 1, STEPS):
        rest = share * KNEE, *(a + share * (b - a) for a, b in ((start[5], NECK), (start[6], HEAD)))
        want = WEIGHT[0] + (WEIGHT[1] - WEIGHT[0]) * min(1., share / .8)
        miss = lambda hip: abs(poses.look(hip, *rest)[2] - want)
        hip = min(np.arange(-1., .74, .02), key=miss)
        hip = min(hip + np.arange(-.02, .0201, .002), key=miss)
        joints, top, _ = poses.look(hip, *rest)
        rows.append(joints if share else start)
        tops.append(top)
    return np.array(tops), np.array(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tops, joints = fold()
    args.output.write_text(json.dumps(dict(top=tops.round(4).tolist(), joints=joints.round(4).tolist())) + "\n")
    print("heights, cm:", (100 * tops).round(1))


if __name__ == "__main__":
    main()
