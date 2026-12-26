"""Reward terms for the dance task. The phase comes from the twist command's (cos, sin); joints are resolved by name.

Adapted from viam-devrel/viam-wonderduck (https://github.com/viam-devrel/viam-wonderduck),
copyright 2026 Viam, Inc., Apache License 2.0. Changes: imports, and the table
cache keeps its source alive so that its id cannot be reused.
"""

from __future__ import annotations

import numpy as np
import torch

from .choreography import JOINTS, STOCK_HOME

_CACHE: dict = {}


def phase_of(cmd: torch.Tensor) -> torch.Tensor:
    return (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2 * torch.pi)) % 1.0


def table_at_torch(table: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    """(bins, 14) x (B,) -> (B, 14). Linear between bin centres, wrapping: same rule as dance.table_at."""
    bins = table.shape[0]
    x = phase * bins - 0.5
    i0 = torch.floor(x)
    w = (x - i0).unsqueeze(-1)
    i0 = i0.long() % bins
    return (1 - w) * table[i0] + w * table[(i0 + 1) % bins]


def _tensor(x, device) -> torch.Tensor:
    # Keyed by the params object's id; the object is stored too, so that the id stays unique.
    key = (id(x), str(device))
    if key not in _CACHE:
        _CACHE[key] = (x, torch.as_tensor(x, dtype=torch.float32, device=device))
    return _CACHE[key][1]


def _error_weights(env, command_name, table, weights, alpha, asset_name):
    asset = env.scene[asset_name]
    ids, _ = asset.find_joints(JOINTS, preserve_order=True)
    cur = asset.data.joint_pos[:, ids]
    phase = phase_of(env.command_manager.get_command(command_name))
    home = torch.as_tensor(STOCK_HOME, dtype=torch.float32, device=cur.device)
    tgt = home + alpha * (table_at_torch(_tensor(table, cur.device), phase) - home)
    w = torch.ones_like(cur) if weights is None else table_at_torch(_tensor(weights, cur.device), phase)
    return cur - tgt, w


def _wmean(x, w):
    return (w * x).sum(dim=-1) / w.sum(dim=-1)


def dance_pose(env, command_name: str = "twist", table=None, weights=None, alpha: float = 1.0, std: float = 0.15,
               asset_name: str = "robot") -> torch.Tensor:
    e, w = _error_weights(env, command_name, table, weights, alpha, asset_name)
    return torch.exp(-_wmean(e**2, w) / std**2)  # whole-pose kernel: one far-off joint collapses it


def dance_pose_l1(env, command_name: str = "twist", table=None, weights=None, alpha: float = 1.0,
                  asset_name: str = "robot") -> torch.Tensor:
    e, w = _error_weights(env, command_name, table, weights, alpha, asset_name)
    return -_wmean(e.abs(), w)


_PATTERN = {"both": (1, 1), "left": (1, 0), "right": (0, 1)}  # (left, right) contact


def _foot_cols(env, sensor, asset_name: str = "robot") -> list[int]:
    """Columns of `found` for (left, right): the sensor's primary bodies are resolved by name once, like the sensor does."""
    key = ("feet", id(sensor))
    if key not in _CACHE:
        primary, robot = sensor.cfg.primary, env.scene[asset_name]
        find = robot.find_geoms if getattr(primary, "mode", "body") == "geom" else robot.find_bodies  # Hiwonder's sensor is geom mode
        _, names = find(primary.pattern)
        _CACHE[key] = (sensor, [next(i for i, n in enumerate(names) if side in n) for side in ("left", "right")])  # sensor kept so its id can't be reused
    return _CACHE[key][1]


def contact_schedule(env, command_name: str = "twist", support=None, sensor_name: str = "feet_ground_contact") -> torch.Tensor:
    """1.0 when which feet touch the ground matches support[bin(phase)]."""
    sensor = env.scene.sensors[sensor_name]
    contact = (sensor.data.found > 0)[:, _foot_cols(env, sensor)]  # (B, 2) as (left, right)
    phase = phase_of(env.command_manager.get_command(command_name))
    want = torch.as_tensor([_PATTERN[s] for s in support], dtype=torch.bool, device=contact.device)
    return (contact == want[(phase * len(support)).long().clamp(max=len(support) - 1)]).all(dim=-1).float()


def lift_targets(mj_model, joint_qadr, free_qadr, foot_site_ids, table) -> np.ndarray:
    """(bins, 2) foot heights above the lower foot (left, right), metres, from forward kinematics of each table row."""
    import mujoco  # lazy: only the kick_lift reward needs it

    d = mujoco.MjData(mj_model)
    out = np.zeros((len(table), 2))
    for i, row in enumerate(np.asarray(table, dtype=float)):
        d.qpos[:] = 0
        d.qpos[free_qadr[0]:free_qadr[0] + 3] = (0, 0, 0.2)
        d.qpos[free_qadr[0] + 3:free_qadr[0] + 7] = (1, 0, 0, 0)
        d.qpos[joint_qadr] = row
        mujoco.mj_kinematics(mj_model, d)
        z = d.site_xpos[foot_site_ids, 2]
        out[i] = z - z.min()
    return out


def kick_lift(env, command_name: str = "twist", table=None, min_target_m: float = 0.005,
              asset_name: str = "robot") -> torch.Tensor:
    """Fraction of the reference lift each swing foot achieves above the lower foot (0 for feet not meant to lift)."""
    asset = env.scene[asset_name]
    key = ("lift", id(table))
    if key not in _CACHE:
        ix = asset.indexing
        jids, _ = asset.find_joints(JOINTS, preserve_order=True)
        sids, _ = asset.find_sites(("left_foot", "right_foot"), preserve_order=True)
        lt = lift_targets(env.sim.mj_model, ix.joint_q_adr[jids].tolist(), ix.free_joint_q_adr.tolist(),
                          ix.site_ids[sids].tolist(), table)
        _CACHE[key] = (table, torch.as_tensor(lt, dtype=torch.float32, device=env.device))  # table kept so its id can't be reused
    sids, _ = asset.find_sites(("left_foot", "right_foot"), preserve_order=True)
    phase = phase_of(env.command_manager.get_command(command_name))
    target = table_at_torch(_CACHE[key][1], phase)
    z = asset.data.site_pos_w[:, sids, 2]
    lift = z - z.min(dim=1, keepdim=True).values
    score = (lift / target.clamp(min=min_target_m)).clamp(0, 1)
    return torch.where(target > min_target_m, score, torch.zeros_like(score)).sum(dim=1)


def amplitude_ramp(env, env_ids, reward_names=("dance_pose", "dance_pose_l1"), start: float = 0.3,
                   end_iteration: int = 600, steps_per_iteration: int = 24) -> float:
    """Curriculum term: alpha rises linearly from `start` to 1 over `end_iteration` policy iterations."""
    del env_ids
    alpha = min(1.0, start + (1 - start) * env.common_step_counter / (end_iteration * steps_per_iteration))
    for name in reward_names:
        env.reward_manager.get_term_cfg(name).params["alpha"] = alpha
    return alpha
