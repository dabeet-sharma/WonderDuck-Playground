"""Dances as looping keyframe files. interpolate() gives the 14 joint angles (JOINTS order) at any phase in [0, 1).

Adapted from viam-devrel/viam-wonderduck (https://github.com/viam-devrel/viam-wonderduck),
copyright 2026 Viam, Inc., Apache License 2.0. Changes: the reference table comes straight from
the keyframes instead of a dataset recorded through Viam, the foot checks take a compiled MuJoCo model, and the
joint tables from wd_train/robot.py are included here.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

TRUNK_Z = 0.125  # trunk height at reset
JOINTS = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]
STOCK_HOME = [-0.010737865515, -0.073631077819, -0.386563158547, 0.0, 0.386563158547182, 0.411106851153,
              0.349747619638, 0.0, 0.0, 0.010737865515, 0.073631077819, 0.386563158547, 0.0, -0.386563158547182]
LIMITS_DEG = {
    "left_hip_yaw": (-26, 30), "left_hip_roll": (-40, 26), "left_hip_pitch": (-110, 43),
    "left_knee": (-70, 74), "left_ankle": (-83, 70),
    "neck_pitch": (-130, 55), "head_pitch": (-90, 90), "head_yaw": (-120, 120), "head_roll": (-17, 17),
    "right_hip_yaw": (-30, 20), "right_hip_roll": (-26, 40), "right_hip_pitch": (-43, 110),
    "right_knee": (-74, 70), "right_ankle": (-70, 83),
}


def joint_limits_rad() -> list[list[float]]:
    return [[math.radians(lo), math.radians(hi)] for lo, hi in (LIMITS_DEG[j] for j in JOINTS)]


HOME = np.asarray(STOCK_HOME, float)
HOME_TOL = 0.05  # rad: phase 0 must be home (start and hold pose)
SUPPORTS = ("both", "left", "right")


def validate(dance: dict) -> dict:
    if not isinstance(dance.get("name"), str) or not dance["name"]:
        raise ValueError("dance needs a name")
    period = float(dance.get("period_s", 0))
    if not 4.0 <= period <= 8.0:
        raise ValueError(f"period_s {period} outside 4-8 s")
    kfs = dance.get("keyframes") or []
    try:
        ts = [float(k["t"]) for k in kfs]
        for k in kfs:
            pose = k.get("pose", {})
            if not isinstance(pose, dict) or not all(np.isfinite(float(v)) for v in pose.values()):
                raise ValueError("pose must map joint names to finite numbers")
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"malformed keyframe: {e!r}") from e
    if not ts or ts[0] != 0.0 or any(b <= a for a, b in zip(ts, ts[1:])) or ts[-1] >= 1.0:
        raise ValueError(f"keyframe t must start at 0, strictly increase and stay below 1: {ts}")
    for k in kfs:
        unknown = set(k.get("pose", {})) - set(JOINTS)
        if unknown:
            raise ValueError(f"unknown joints {sorted(unknown)}")
        if k.get("support") not in (None, *SUPPORTS):
            raise ValueError(f"support {k['support']!r} not in {SUPPORTS}")
    if np.abs(_pose_vector(kfs[0].get("pose", {})) - HOME).max() > HOME_TOL:
        raise ValueError("the t=0 keyframe must be STOCK_HOME within 0.05 rad")
    return dance


def load_dance(path: Path) -> dict:
    return validate(json.loads(Path(path).read_text()))


def _pose_vector(pose: dict) -> np.ndarray:
    q = HOME.copy()
    for name, value in pose.items():
        q[JOINTS.index(name)] = float(value)
    return q


def interpolate(dance: dict, phase: float) -> np.ndarray:
    """Periodic cubic Hermite (Catmull-Rom tangents over the wrapped keyframes, non-uniform spacing), per joint,
    clipped to the real joint limits. Passes through every keyframe; wraps from the last back to the first at t = 1."""
    kfs = dance["keyframes"]
    ts = np.array([float(k["t"]) for k in kfs])
    ps = np.stack([_pose_vector(k.get("pose", {})) for k in kfs])
    n = len(ts)
    phase = float(phase) % 1.0
    if n == 1:
        q = ps[0].copy()
    else:
        def t_of(k):  # keyframe k's time, unwrapped across the loop (k may be -1, n or n + 1)
            return ts[k % n] + (k // n)

        def tangent(k):
            return (ps[(k + 1) % n] - ps[(k - 1) % n]) / (t_of(k + 1) - t_of(k - 1))

        i = int(np.searchsorted(ts, phase, side="right")) - 1  # segment keyframe i -> i + 1
        t0, t1 = t_of(i), t_of(i + 1)
        h = t1 - t0
        s = (phase - t0) / h
        h00, h10, h01, h11 = 2*s**3 - 3*s**2 + 1, s**3 - 2*s**2 + s, -2*s**3 + 3*s**2, s**3 - s**2
        q = h00 * ps[i] + h10 * h * tangent(i) + h01 * ps[(i + 1) % n] + h11 * h * tangent(i + 1)
    lim = np.array(joint_limits_rad())
    return np.clip(q, lim[:, 0], lim[:, 1])


def support_at(dance: dict, phase: float) -> str:
    """Standing foot(s) at phase: step-held from the keyframe at or before it; a missing label inherits the previous one."""
    kfs = dance["keyframes"]
    cur, labels = "both", []
    for k in kfs:
        cur = k.get("support") or cur
        labels.append(cur)
    i = int(np.searchsorted([float(k["t"]) for k in kfs], float(phase) % 1.0, side="right")) - 1
    return labels[i]


def table_at(table: np.ndarray, phase: float) -> np.ndarray:
    """Linear interpolation between bin centres ((k + 0.5) / bins), wrapping. Same rule as the torch reward."""
    bins = len(table)
    x = (float(phase) % 1.0) * bins - 0.5
    i0 = int(np.floor(x))
    w = x - i0
    return (1 - w) * table[i0 % bins] + w * table[(i0 + 1) % bins]


def joint_weights(support: list[str], loose: float = 0.25, blend: float = 0.05) -> np.ndarray:
    """(bins, 14) tracking weights: 1, except the standing leg's hip roll and ankle drop to `loose` while that leg is the
    only support. Ramps linearly over `blend` of the loop on each side of every support change (wrap included)."""
    bins = len(support)
    offs = np.linspace(-blend, blend, 101)
    w = np.ones((bins, len(JOINTS)))
    for side in ("left", "right"):
        stance = np.array([s == side for s in support], float)
        centres = (np.arange(bins)[:, None] + 0.5) / bins + offs  # (bins, 101) phases
        s = stance[np.floor(centres * bins).astype(int) % bins].mean(axis=1)
        for j in (f"{side}_hip_roll", f"{side}_ankle"):
            w[:, JOINTS.index(j)] = 1 - (1 - loose) * s
    return w


LIFT_M, SLIDE_M, KICK_MAX_M, FOOT_SPEED_MAX, MIN_BOTH = 0.01, 0.02, 0.04, 0.5, 0.12
FOOT_SITES = ("left_foot", "right_foot")
FOOT_NAMES = ("left", "right")


def feet_world(model, q, trunk_pos, trunk_quat) -> np.ndarray:
    """World positions (2, 3) of the left and right foot sites for joint angles q (JOINTS order) and a trunk pose.
    Kinematics only (mj_kinematics): no physics, no contacts."""
    import mujoco

    m, d = model, mujoco.MjData(model)
    a = m.jnt_qposadr[m.joint("root_freejoint").id]
    d.qpos[:] = 0
    d.qpos[a:a + 3], d.qpos[a + 3:a + 7] = trunk_pos, trunk_quat
    for name, value in zip(JOINTS, q):
        d.qpos[m.jnt_qposadr[m.joint(name).id]] = value
    mujoco.mj_kinematics(m, d)
    return np.stack([d.site(s).xpos.copy() for s in FOOT_SITES])


def grounded_feet(model, q) -> np.ndarray:
    """(2, 3) feet with the trunk upright at (0, 0, TRUNK_Z), shifted so the lower foot is at z = 0."""
    f = feet_world(model, q, (0, 0, TRUNK_Z), (1, 0, 0, 0))
    f[:, 2] -= f[:, 2].min()
    return f


def infer_support(model, q, lift_m: float = LIFT_M) -> str:
    z = grounded_feet(model, q)[:, 2]
    return "both" if abs(z[0] - z[1]) <= lift_m else ("left", "right")[int(z[0] > z[1])]


def _runs(labels: list[str]) -> list[tuple[str, int, int]]:
    """Maximal cyclic runs of equal labels as (label, start, length); [] if the whole loop is one label."""
    n = len(labels)
    if len(set(labels)) == 1:
        return []
    s = next(i for i in range(n) if labels[i] != labels[i - 1])
    out, i = [], 0
    while i < n:
        j = i
        while j < n and labels[(s + j) % n] == labels[(s + i) % n]:
            j += 1
        out.append((labels[(s + i) % n], (s + i) % n, j - i))
        i = j
    return out


def foot_check(dance: dict, model, samples: int = 200) -> list[str]:
    """Errors (empty = pass) for a dance's feet with the trunk fixed upright: joint limits, labelled support vs the
    feet's real heights, kick height and foot speed, time on both feet between kicks, standing-foot slide."""
    phases = np.arange(samples) / samples
    qs = np.stack([interpolate(dance, p) for p in phases])
    sup = [support_at(dance, p) for p in phases]
    errors = []
    lim = np.array(joint_limits_rad())
    feet = np.stack([feet_world(model, q, (0, 0, TRUNK_Z), (1, 0, 0, 0)) for q in qs])  # (samples, 2, 3)
    z = feet[:, :, 2] - feet[:, :, 2].min(axis=1, keepdims=True)  # grounded heights
    # interpolate() clips, so limits can only be broken by the keyframes themselves
    for k in dance["keyframes"]:
        for n, v in k.get("pose", {}).items():
            lo, hi = lim[JOINTS.index(n)]
            if not lo - 1e-9 <= v <= hi + 1e-9:
                errors.append(f"{n} outside joint limits ({v:.3f} rad at t={k['t']})")
    both = np.array([s == "both" for s in sup])
    up = np.abs(z[:, 0] - z[:, 1])
    if (up[both] > LIFT_M).any():
        errors.append(f"a foot lifts {100 * up[both].max():.1f} cm at phase {phases[both][up[both].argmax()]:.3f} while support is both")
    stretches = _runs(sup) or [(sup[0], 0, samples)]
    kick_h = np.zeros(samples)
    for side in (0, 1):
        stand = z[:, side]
        mask = np.array([s == FOOT_NAMES[side] for s in sup])
        if not mask.any():
            continue
        other = z[:, 1 - side]
        if (stand[mask] > other[mask] + 1e-3).any():
            errors.append(f"labelled standing foot ({FOOT_NAMES[side]}) is not the lower foot at phase {phases[mask][(stand - other)[mask].argmax()]:.3f}")
        for label, start, n in stretches:
            if label == FOOT_NAMES[side] and other[(start + np.arange(n)) % samples].max() <= LIFT_M:
                errors.append(f"support {FOOT_NAMES[side]} at phase {phases[start]:.3f} but the other foot never lifts above {100 * LIFT_M:.0f} cm in that stretch")
        kick_h[mask] = (other - stand)[mask]
    if kick_h.max() > KICK_MAX_M:
        errors.append(f"kicking foot reaches {100 * kick_h.max():.1f} cm at phase {phases[kick_h.argmax()]:.3f} (max 4 cm)")
    speed = np.linalg.norm(np.roll(feet, -1, axis=0) - feet, axis=-1).max(axis=1) * samples / dance["period_s"]
    if speed.max() > FOOT_SPEED_MAX:
        errors.append(f"foot speed {speed.max():.2f} m/s at phase {phases[speed.argmax()]:.3f} (max {FOOT_SPEED_MAX} m/s)")
    for label, start, n in _runs(sup):
        if label == "both" and n / samples < MIN_BOTH:
            prev, nxt = sup[start - 1], sup[(start + n) % samples]
            if prev != "both" and nxt != "both":
                errors.append(f"only {n / samples:.2f} of the loop on both feet between single-support stretches at phase {phases[start]:.3f} (min {MIN_BOTH})")
    for side in (0, 1):
        xy = feet[[s == FOOT_NAMES[side] for s in sup]][:, side, :2]
        slide = np.linalg.norm(xy[:, None] - xy[None], axis=-1).max() if len(xy) else 0.0
        if slide > SLIDE_M:
            errors.append(f"standing {FOOT_NAMES[side]} foot slides {100 * slide:.1f} cm (max {100 * SLIDE_M:.0f} cm)")
    return errors


def reference(dance: dict, bins: int = 100) -> tuple[np.ndarray, list[str]]:
    """(table (bins, 14) rad, support (bins,)) sampled from the keyframes at each bin centre."""
    phases = (np.arange(bins) + 0.5) / bins
    return np.stack([interpolate(dance, p) for p in phases]), [support_at(dance, p) for p in phases]


def list_dances() -> list[Path]:
    return sorted((Path(__file__).parent / "dances").glob("*.json"))
