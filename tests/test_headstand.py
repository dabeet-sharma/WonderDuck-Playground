"""The headstand task must match the robot runtime and the measured pose."""

import json
import math

import mujoco
import numpy as np
import pytest
import torch
from tensordict import TensorDict

from mjlab_microduck.wonderduck.headstand_pose import GOAL_PITCH, GOAL_POSE, HEAD_GEOMS, MOTION_FILE
from mjlab_microduck.wonderduck.robot.wonderduck_constants import get_wonderduck_contact_spec
from mjlab_microduck.wonderduck.tasks import headstand_terms as terms
from mjlab_microduck.wonderduck.tasks.wonderduck_headstand_env_cfg import (
    OTHER_GEOMS, make_headstand_config,
)


def gravity(pitch, roll=0.0):
    return torch.tensor([[math.sin(pitch) * math.cos(roll), math.sin(roll),
                          -math.cos(pitch) * math.cos(roll)]])


def sweep(phase, degrees):
    for value in degrees:
        phase.update(gravity(math.radians(value)))
    return phase


def test_phase_completes_like_the_runtime():
    phase = sweep(terms.HeadstandPhase.create(1, "cpu"), range(0, 170, 5))
    assert not phase.completed.item()
    assert phase.command()[0, 0].item() == pytest.approx(165 / 360, abs=1e-4)
    sweep(phase, [168, 171, 174])
    assert phase.command()[0].tolist() == pytest.approx([171 / 360, 1.0, 0.0], abs=1e-4)
    # The runtime freezes the phase once completed.
    sweep(phase, [120, 60])
    assert phase.command()[0].tolist() == pytest.approx([171 / 360, 1.0, 0.0], abs=1e-4)


def test_phase_first_sample_adds_nothing():
    phase = terms.HeadstandPhase.create(1, "cpu")
    phase.update(gravity(math.radians(12)))
    assert phase.angle.item() == 0.0


def test_going_over_a_shoulder_does_not_count():
    phase = terms.HeadstandPhase.create(1, "cpu")
    for value in range(0, 181, 5):
        phase.update(gravity(math.radians(value), roll=math.radians(45)))
    assert phase.angle.item() == 0.0 and not phase.completed.item()


def test_quaternion_gravity_matches_pitch():
    for pitch in (0.0, 0.7, 2.0, GOAL_PITCH):
        quaternion = torch.tensor([[math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0]])
        measured = terms.gravity_from_quaternion(quaternion)
        assert torch.allclose(measured, gravity(pitch), atol=1e-5)
        assert terms.body_pitch(measured).item() == pytest.approx(pitch, abs=1e-5)


def test_symmetry_keeps_the_completion_flag():
    actor = torch.arange(61.0)[None] + 1.0
    obs = TensorDict({"actor": actor, "critic": actor}, batch_size=[1])
    mirrored, _ = terms.headstand_symmetry(None, obs, None)
    assert mirrored["actor"][1, 48:51].tolist() == [49.0, 50.0, -51.0]
    assert mirrored["actor"][1, 0].item() == -actor[0, 0].item()


def test_goal_pose_is_reachable_and_balances_over_the_head():
    model = get_wonderduck_contact_spec().compile()
    data = mujoco.MjData(model)
    data.qpos[3:7] = [math.cos(GOAL_PITCH / 2), 0.0, math.sin(GOAL_PITCH / 2), 0.0]
    for name, angle in GOAL_POSE.items():
        joint = model.joint(name)
        low, high = joint.range
        assert low < angle < high, name
        data.qpos[joint.qposadr[0]] = angle
    mujoco.mj_forward(model, data)

    def world(name):
        geom = model.geom(name).id
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        points = model.mesh_vert[start:start + count]
        return points @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]

    head = np.concatenate([world(name) for name in HEAD_GEOMS])
    floor = head[:, 2].min()
    # Nothing else comes near the floor.
    assert min(world(name)[:, 2].min() for name in OTHER_GEOMS) > floor + 0.05
    # The centre of mass sits inside the contact patch, front to back.
    patch = head[head[:, 2] < floor + 0.001]
    centre = data.subtree_com[1]
    assert patch[:, 0].min() + 0.005 < centre[0] < patch[:, 0].max() - 0.005
    assert abs(centre[1]) < 0.002


def test_config_matches_the_deployed_policy_contract():
    env, agent = make_headstand_config()
    assert isinstance(env.commands["twist"], terms.HeadstandPhaseCommandCfg)
    assert list(env.commands) == ["twist"]
    assert not any(name.startswith("roulade") for name in (*env.rewards, *env.events, *env.curriculum))
    assert set(terms.RUNTIME_SETTLED_TARGETS) == set(GOAL_POSE)
    assert not set(HEAD_GEOMS) & set(OTHER_GEOMS)
    for name in ("headstand_progress", "headstand_hold", "headstand_pose", "headstand_still"):
        assert env.rewards[name].weight > 0.0
    for name in ("not_inverted", "lateral_tilt", "head_force_excess", "fell"):
        assert env.rewards[name].weight < 0.0
    assert agent.algorithm.symmetry_cfg["data_augmentation_func"].endswith("headstand_symmetry")
    play, _ = make_headstand_config(play=True)
    assert play.events["set_headstand_state"].params["standing_prob"] == 1.0
    assert play.events["set_headstand_state"].params["motion_prob"] == 0.0
    for stage in env.curriculum["headstand_starts"].params["param_stages"]:
        assert sum(stage["params"].values()) < 1.0  # The rest start on the head.
    assert (env.sim.nconmax, env.sim.njmax) == (48, 300)


def test_joint_targets_stop_at_the_joint_limits():
    env, _ = make_headstand_config()
    robot = env.scene.entities["robot"]
    spec, clip = robot.spec_fn(), env.actions["joint_pos"].clip
    assert len(clip) == 14
    for name in robot.init_state.joint_pos:
        assert clip[f"^{name}$"] == pytest.approx(tuple(spec.joint(name).range))


def test_tip_over_motion_goes_from_standing_onto_the_head():
    motion = json.loads(MOTION_FILE.read_text())
    frames = torch.tensor(motion["frames"])
    assert frames.shape[1] == 39 and set(motion["joints"]) == set(GOAL_POSE)
    assert torch.allclose(frames[:, 1:5].norm(dim=1), torch.ones(len(frames)), atol=1e-3)
    pitch = terms.body_pitch(terms.gravity_from_quaternion(frames[:, 1:5]))
    assert abs(pitch[0]) < 0.2 and abs(pitch[-1] - GOAL_PITCH) < 0.2
    # It goes straight over the head, not over a shoulder.
    assert terms.gravity_from_quaternion(frames[:, 1:5])[:, 1].abs().max() < 0.1


def test_released_policy_fits_the_robots_headstand_slot():
    import onnx
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "policies/headstand/policy.onnx"
    metadata = {item.key: item.value for item in onnx.load(str(path)).metadata_props}
    assert metadata["command_encoding"] == "headstand_phase"
    assert metadata["absolute_position_target_bounds"] == "public_hard_limits"
    assert metadata["joint_names"].split(",") == list(GOAL_POSE) or set(
        metadata["joint_names"].split(",")) == set(GOAL_POSE)
