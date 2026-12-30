"""Record moments of the trained ball policies, for the step-down training to start from.

    uv run python experiments/basketball/record_ball_states.py

Runs both released policies in the training simulator with random requests and
pushes, and saves the state of robot and ball every 0.4 seconds while the robot
is on the ball.
"""

import json
from pathlib import Path

import numpy as np
import onnxruntime
import torch
from mjlab.envs import ManagerBasedRlEnv

import mjlab_microduck.tasks  # noqa: F401  Loads the task registry first.
from mjlab_microduck.wonderduck.ball_dismount.task import STATES
from mjlab_microduck.wonderduck.tasks.wonderduck_basketball_env_cfg import make_basketball_config

ROOT = Path(__file__).resolve().parents[2]
POLICIES = ("policies/basketball/policy.onnx", "policies/basketball-steer/policy.onnx")
ROBOTS, SECONDS, KEEP = 32, 12.0, 300


def record(path, seed):
    cfg, _ = make_basketball_config(play=True)
    cfg.seed = seed
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = ROBOTS
    cfg.episode_length_s = 100.0
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    observations, _ = env.reset(seed=seed)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    session = onnxruntime.InferenceSession(str(ROOT / path), options)
    memory = np.zeros((2, ROBOTS, 1, 1, 256), np.float32)
    robot = env.scene["robot"]
    home = robot.data.default_joint_pos.numpy()
    limits = robot.data.joint_pos_limits.numpy() if hasattr(robot.data, "joint_pos_limits") else None
    low, high = np.array([env.sim.mj_model.joint(f"robot/{name}").range for name in robot.joint_names]).T
    origins, up, states = env.scene.env_origins.numpy(), np.ones(ROBOTS, bool), []
    for step in range(round(SECONDS / env.step_dt)):
        actor = observations["actor"].numpy().astype(np.float32)
        actions = np.zeros((ROBOTS, 14), np.float32)
        for index in range(ROBOTS):
            actions[index], memory[0, index], memory[1, index] = session.run(
                None, {"obs": actor[index:index + 1], "h_in": memory[0, index], "c_in": memory[1, index]})
        observations, _, done, _, _ = env.step(torch.from_numpy(actions))
        up &= ~done.numpy()
        if step >= 100 and step % 20 == 0:
            qpos, qvel = env.sim.data.qpos.numpy().copy(), env.sim.data.qvel.numpy()
            ball = qpos[:, 21:23].copy()  # Everything is saved relative to the ball's place on the floor.
            qpos[:, :2] -= ball
            qpos[:, 21:23] = 0.0
            targets = np.clip(home + actions, low, high)
            for index in np.flatnonzero(up):
                states.append(np.r_[qpos[index], qvel[index], targets[index]].round(5).tolist())
    env.close()
    return states


def main():
    rng, kept = np.random.default_rng(0), []
    for number, path in enumerate(POLICIES):
        states = record(path, 500 + number)
        print(f"{path}: {len(states)} moments")
        kept += [states[i] for i in sorted(rng.choice(len(states), KEEP, replace=False))]
    STATES.write_text(json.dumps(dict(
        layout="robot position xyz and quaternion wxyz, 14 joints, ball position and quaternion, "
               "20 robot and 6 ball velocities, 14 joint targets; x and y are relative to the ball",
        states=kept)) + "\n")


if __name__ == "__main__":
    main()
