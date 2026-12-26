"""Search for the highest step the legs can reach while balancing on one foot.

    uv run python experiments/stairs/reach.py

The pose has the rear foot flat on the lower floor with the centre of mass over
it, and the front foot level above the next tread: 5 mm clear of it and with at
least 40 mm of its 54 mm sole past the edge. The search is planar and static,
so it ignores sideways balance and momentum. The best pose is rebuilt in the
full MuJoCo model with a real step to check joint limits and collisions.
"""

import mujoco
import numpy as np

import mjlab.tasks  # noqa: F401  Loads the task packages in the right order.
from mjlab_microduck.wonderduck.robot.resources import home_joint_positions
from mjlab_microduck.wonderduck.robot.wonderduck_constants import get_full_contact_spec

HEEL, TOE = -.020, .034   # sole ends relative to the foot site
RISER_GAP, CLEARANCE, SOLE_ON_TREAD, BALANCE_MARGIN = .003, .005, .040, .008
MODEL = get_full_contact_spec().compile()


def rotate(angle, vector):
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * vector[0] + s * vector[1], -s * vector[0] + c * vector[1]], -1)


def offset(body):
    return MODEL.body(body).pos[[0, 2]]


def kinematics(q):
    """q: trunk pitch, rear hip and knee, front hip and knee, neck, head."""
    pitch, rear_hip, rear_knee, front_hip, front_knee, neck, head = q.T
    moment, mass = np.zeros((len(q), 2)), 0.

    def add(name, position, angle):
        nonlocal moment, mass
        body = MODEL.body(name)
        moment = moment + body.mass[0] * (position + rotate(angle, body.ipos[[0, 2]]))
        mass += body.mass[0]

    origin = np.zeros((len(q), 2))
    add("trunk_base", origin, pitch)
    add("rear_module", origin + rotate(pitch, offset("rear_module")), pitch)
    feet, ankles = [], []
    for side, hip, knee in (("left", rear_hip, rear_knee), ("right", front_hip, front_knee)):
        position = origin
        for name in ("hip_yaw", "hip_roll"):
            position = position + rotate(pitch, offset(f"{side}_{name}"))
            add(f"{side}_{name}", position, pitch)
        position = position + rotate(pitch, offset(f"{side}_hip_pitch"))
        thigh = pitch + hip
        add(f"{side}_hip_pitch", position, thigh)
        position = position + rotate(thigh, offset(f"{side}_knee"))
        shin = thigh - knee
        add(f"{side}_knee", position, shin)
        position = position + rotate(shin, offset(f"{side}_ankle"))
        add(f"{side}_ankle", position, 0. * shin)
        feet.append(position + offset(f"{side}_foot"))
        ankles.append(-shin)
    position = origin + rotate(pitch, offset("head_pitch"))
    angle = pitch - neck
    add("head_pitch", position, angle)
    position = position + rotate(angle, offset("neck_pitch"))
    angle = angle + head
    for name in ("neck_pitch", "head_yaw", "head_roll", "mouth"):
        if name != "neck_pitch":
            position = position + rotate(angle, offset(name))
        add(name, position, angle)
    return moment / mass, feet, ankles


def search(max_lean_back_deg, seed):
    rng = np.random.default_rng(seed)
    ranges = [MODEL.joint(name).range for name in (
        "left_hip_pitch", "left_knee", "left_hip_pitch", "left_knee", "neck_pitch", "head_pitch")]
    low, high = np.array([(-np.radians(max_lean_back_deg), .8), *ranges]).T
    ankle_low, ankle_high = MODEL.joint("left_ankle").range
    over = lambda value: np.maximum(value, 0.)
    best = (-np.inf, None, None)
    q = rng.uniform(low, high, (200_000, len(low)))
    for _ in range(50):
        com, (rear, front), ankles = kinematics(q)
        height = front[:, 1] - rear[:, 1] - CLEARANCE
        riser = rear[:, 0] + TOE + RISER_GAP
        penalty = sum(over(a - ankle_high) + over(ankle_low - a) for a in ankles)
        penalty = penalty + 40. * (over(riser + SOLE_ON_TREAD - front[:, 0] - TOE)
                                   + over(rear[:, 0] + HEEL + BALANCE_MARGIN - com[:, 0])
                                   + over(com[:, 0] - rear[:, 0] - TOE + BALANCE_MARGIN))
        score = height - penalty
        order = np.argsort(-score)
        if score[order[0]] > best[0]:
            best = (score[order[0]], height[order[0]], q[order[0]].copy())
        elite = q[order[:max(60, len(q) // 50)]]
        q = np.clip(rng.normal(elite.mean(0), elite.std(0) + 1e-4, (20_000, len(low))), low, high)
    return best


def verify(q, height):
    """Return joint-limit violations and penetrations in the full model."""
    _, (rear, front), ankles = kinematics(q[None])
    del front
    floor, riser = rear[0][1] - .001, rear[0][0] + TOE + RISER_GAP
    spec = get_full_contact_spec()
    for x, half, top in ((0., 1., floor), (riser + .5, .5, floor + height)):
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[half, 1., .05], pos=[x, 0., top - .05])
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:7] = 0., 0., 0., np.cos(q[0] / 2), 0., np.sin(q[0] / 2), 0.
    pose = home_joint_positions() | dict(
        left_hip_pitch=q[1], left_knee=q[2], left_ankle=ankles[0][0],
        right_hip_pitch=-q[3], right_knee=-q[4], right_ankle=-ankles[1][0], neck_pitch=q[5], head_pitch=q[6])
    outside = []
    for name, value in pose.items():
        joint = model.joint(name)
        if not joint.range[0] - 1e-3 <= value <= joint.range[1] + 1e-3:
            outside.append(name)
        data.qpos[joint.qposadr[0]] = value
    mujoco.mj_forward(model, data)
    return outside, [round(float(-depth) * 1000., 1) for depth in data.contact.dist if depth < -.002]


if __name__ == "__main__":
    for lean in (6., 20.):
        _, height, q = max((search(lean, seed) for seed in range(3)), key=lambda result: result[0])
        outside, penetrations = verify(q, height)
        print(f"trunk leaning back at most {lean:.0f} deg: {height * 1000:.0f} mm step, "
              f"joints outside limits: {outside or 'none'}, penetrations over 2 mm: {penetrations or 'none'}")
