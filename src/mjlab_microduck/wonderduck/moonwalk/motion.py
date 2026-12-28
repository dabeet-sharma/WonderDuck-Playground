"""The moonwalk as a drawing: where the feet should be at every moment.

One foot stands on its toes and pushes. The other lies flat and slides back along the
floor. Halfway they swap: the heel that was up goes down, the other comes up. Seen
from the duck, the foot with the raised heel moves forward and the flat one moves
back, as in a normal walk. Seen from the room, the duck glides backward.
"""

import math

import mujoco
import numpy as np

PERIOD = .7  # Seconds for one step with each foot.
# The ankle can't hold the heel as high once the foot is in front of the duck.
HEEL_BEHIND, HEEL_AHEAD = math.radians(40), math.radians(18)
SNAP = .16  # Share of the cycle in which the heels swap.
MIDDLE = .004  # The toes move around this place ahead of the hips, metres.
HEIGHT = .112  # Trunk above the floor, metres.
LEAN = .1  # Trunk tipped forward, which keeps the weight over the toes that push.
# Front and back end of the sole, in metres from the foot's mark.
TOE, HEEL = np.array([.0310, 0, -.0001]), np.array([-.0165, 0, -.0001])
SOLE = TOE[0] - HEEL[0]


def _turn(axis, angle):
    """Rotation matrices about one axis, one per angle."""
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle)[:, None, None] * k + (1 - np.cos(angle))[:, None, None] * (k @ k)


class Legs:
    """Where both feet are for given joint angles, in the trunk's frame, for many robots at once."""

    def __init__(self, model):
        self.chains = []
        data = mujoco.MjData(model)
        data.qpos[:] = model.key("home").qpos
        mujoco.mj_kinematics(model, data)
        trunk = model.body("trunk_base").id
        for side in ("left", "right"):
            site = model.site(f"{side}_foot")
            links, body = [], int(site.bodyid[0])
            # In the home pose the soles lie flat and point straight ahead.
            tip = np.array(site.pos), data.xmat[body].reshape(3, 3).T
            if not model.body_jntnum[body]:  # The foot is fixed to the ankle.
                turn = np.zeros(9)
                mujoco.mju_quat2Mat(turn, model.body_quat[body])
                tip = model.body_pos[body] + turn.reshape(3, 3) @ tip[0], turn.reshape(3, 3) @ tip[1]
                body = model.body_parentid[body]
            while body != trunk:
                turn = np.zeros(9)
                mujoco.mju_quat2Mat(turn, model.body_quat[body])
                joint = model.body_jntadr[body]
                links.append((model.body_pos[body].copy(), turn.reshape(3, 3), model.jnt_pos[joint].copy(),
                              model.jnt_axis[joint].copy(), model.jnt_qposadr[joint] - 7,
                              model.qpos0[model.jnt_qposadr[joint]]))
                body = model.body_parentid[body]
            self.chains.append((links[::-1], tip))

    def __call__(self, joints):
        """Return toe ends, heel ends (robot, foot, xyz) and how far each heel is up (robot, foot)."""
        toes, heels, pitch = [], [], []
        for links, (tip, square) in self.chains:
            place, turned = np.zeros((len(joints), 3)), np.tile(np.eye(3), (len(joints), 1, 1))
            for offset, fixed, anchor, axis, index, rest in links:
                place = place + turned @ offset
                turned = turned @ fixed
                place = place + turned @ anchor
                turned = turned @ _turn(axis, joints[:, index] - rest)
                place = place - turned @ anchor
            place, turned = place + turned @ tip, turned @ square
            toes.append(place + turned @ TOE)
            heels.append(place + turned @ HEEL)
            pitch.append(np.arcsin(np.clip(-turned[:, 2, 0], -1, 1)))
        return np.stack(toes, 1), np.stack(heels, 1), np.stack(pitch, 1)


def rotation_of(quaternion):
    w, x, y, z = quaternion.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def soles(legs, qpos):
    """Toe and heel ends of both soles in the room (robot, foot, xyz)."""
    toes, heels, _ = legs(qpos[:, 7:])
    turn = rotation_of(qpos[:, 3:7])
    return tuple(qpos[:, None, :3] + np.einsum("nij,nfj->nfi", turn, part) for part in (toes, heels))


def feet(phase, speed):
    """How far ahead of the hips the toes are, and the heel's angle, for the left and right foot.

    ``phase`` counts cycles. The left foot pushes during the first half of each.
    """
    phase = np.stack([phase, phase + .5], -1) % 1
    reach = np.asarray(speed)[..., None] * PERIOD / 4
    ahead = np.where(phase < .5, 4 * phase - 1, 3 - 4 * phase) * reach
    # The heel comes up around phase 0 and goes down around phase one half.
    up = lambda at: .5 + .5 * np.sin(np.clip(at / SNAP, -.5, .5) * math.pi)
    around = (phase + .25) % 1 - .25
    most = HEEL_BEHIND + (HEEL_AHEAD - HEEL_BEHIND) * np.clip(2 * around, 0, 1)
    return MIDDLE + ahead, most * up(around) * up(.5 - around)


def poses(legs, home, limits, speed, count=60, lean=None):
    """Joint angles for one cycle at ``speed``, found by solving the legs step by step."""
    lean = LEAN if lean is None else lean
    level = _turn((0, 1, 0), np.array([lean]))[0].T  # From the trunk's frame to the room's.
    phase = np.arange(count) / count
    ahead, up = feet(phase, np.full(count, speed))
    rest = legs(home[None])[0][0]
    joints = np.tile(home, (count, 1))
    for foot, columns in enumerate((range(5), range(9, 14))):
        columns = np.array(columns)

        def miss(angles):
            full = joints.copy()
            full[:, columns] = angles
            toes, heels, pitch = legs(full)
            toes, heels, pitch = toes @ level, heels @ level, pitch + lean
            goal = np.column_stack([ahead[:, foot], np.full(count, rest[foot, 1]),
                                    np.full(count, -HEIGHT)])
            line = toes[:, foot] - heels[:, foot]
            return np.column_stack([(toes[:, foot] - goal) * 20, pitch[:, foot] - up[:, foot],
                                    line[:, 1] * 20])

        angles = joints[:, columns].copy()
        for _ in range(60):
            error = miss(angles)
            slope = np.stack([(miss(angles + 1e-5 * unit) - error) / 1e-5 for unit in np.eye(5)], 2)
            lift = slope.transpose(0, 2, 1)
            step = np.linalg.solve(lift @ slope + 1e-4 * np.eye(5), lift @ error[..., None])[..., 0]
            angles = np.clip(angles - np.clip(step, -.2, .2), *limits[columns].T)
        joints[:, columns] = angles
        worst = np.abs(miss(angles)).max()
        if worst > .1:
            print(f"the {('left', 'right')[foot]} leg can't quite reach: {worst:.3f}")
    return joints


def corrected(drawn, waves):
    """Add corrections to a cycle of poses. The right leg gets what the left leg got half a cycle ago.

    ``waves`` has five numbers for each joint of the left leg: a constant, and a sine and
    a cosine of one and of two waves per cycle.
    """
    around = 2 * np.pi * np.arange(len(drawn)) / len(drawn)
    shapes = np.stack([np.ones(len(drawn)), np.sin(around), np.cos(around), np.sin(2 * around), np.cos(2 * around)])
    left = np.einsum("...jw,wf->...fj", waves, shapes)
    motion = np.broadcast_to(drawn, left.shape[:-1] + drawn.shape[1:]).copy()
    motion[..., :5] += left
    motion[..., 9:14] -= np.roll(left, len(drawn) // 2, -2)
    return motion
