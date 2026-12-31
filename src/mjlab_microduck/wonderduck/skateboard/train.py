"""Practise skateboarding on an ordinary processor.

    uv run python -m mjlab_microduck.wonderduck.skateboard.train runs/skateboard --minutes 60

Starts from the stair policy, or from where an earlier practice ended. The commands, the starts and
the rewards are the ones of the GPU task ``Mjlab-Skateboard-Flat-Wonderduck``: this only
gives them another simulator, so what works here can go on there.
"""

import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import onnx
from onnx import numpy_helper
import torch

from ..running.fastsim import CONTROL_DT, RobotPool
from ..running.policy import Actor
from ..running.train import Critic, learn
from ..skateboard_runner import FIRST_NEW_INPUT, STAIR_POLICY
from ..tasks import skateboard_terms as terms
from ..tasks.wonderduck_skateboard_env_cfg import EPISODE_S, make_skateboard_config
from .board import add_skateboard

TASK_REWARDS = ("ride_speed", "ride_turn", "over_board", "feet_on_deck", "push", "restless", "resting_foot", "crouching", "slouching", "look_ahead")
FALL_COST = 2.


def _change(spec):
    add_skateboard(spec)
    spec.option.cone, spec.option.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 10.


def rotation(quat):
    w, x, y, z = quat.unbind(-1)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1).unflatten(-1, (3, 3))


class Entity:
    """The parts of an mjlab entity that the skateboard terms use, on top of a ``RobotPool``."""

    def __init__(self, task, body, joints):
        self.task, self.joint_names, self.num_joints = task, joints, len(joints)
        model = task.pool.model
        free = model.joint(int(model.body(body).jntadr[0]))
        self.q, self.v = int(free.qposadr[0]), int(free.dofadr[0])
        self.joint_q = [int(model.joint(name).qposadr[0]) for name in joints]
        self.joint_v = [int(model.joint(name).dofadr[0]) for name in joints]
        self.data = SimpleNamespace()

    def refresh(self):
        qpos, qvel, data = self.task.qpos, self.task.qvel, self.data
        data.root_link_pos_w = qpos[:, self.q:self.q + 3]
        data.root_link_quat_w = quat = qpos[:, self.q + 3:self.q + 7]
        data.root_link_lin_vel_w = qvel[:, self.v:self.v + 3]
        turn = rotation(quat)
        data.root_link_ang_vel_w = torch.einsum("nij,nj->ni", turn, qvel[:, self.v + 3:self.v + 6])
        data.projected_gravity_b = -turn[:, 2]
        data.joint_pos, data.joint_vel = qpos[:, self.joint_q], qvel[:, self.joint_v]

    # The reset writes into a buffer that the task then hands to the simulator, all else into the simulator.
    def write_root_link_pose_to_sim(self, pose, env_ids):
        self.task.into[0][env_ids, self.q:self.q + 7] = pose.double()

    def write_root_link_velocity_to_sim(self, velocity, env_ids):
        qpos, qvel = self.task.into
        turn = rotation(qpos[env_ids, self.q + 3:self.q + 7].float())
        qvel[env_ids, self.v:self.v + 3] = velocity[:, :3].double()
        qvel[env_ids, self.v + 3:self.v + 6] = torch.einsum("nji,nj->ni", turn, velocity[:, 3:]).double()

    def write_joint_state_to_sim(self, position, velocity, env_ids):
        qpos, qvel = self.task.into
        qpos[env_ids[:, None], torch.tensor(self.joint_q)] = position.double()
        qvel[env_ids[:, None], torch.tensor(self.joint_v)] = velocity.double()


class SkateboardTask:
    def __init__(self, count, seed=1, push=.08, hurry=1., **starts):
        self.pool = pool = RobotPool(count, "ground", change=_change)
        model = pool.model
        self.count = self.num_envs = count
        self.device, self.step_dt, self.push = "cpu", CONTROL_DT, push
        self.rng = np.random.default_rng(seed)
        self.qpos, self.qvel = torch.from_numpy(pool.qpos).float(), torch.from_numpy(pool.qvel).float()
        self.new_qpos, self.new_qvel = torch.zeros(count, model.nq).double(), torch.zeros(count, model.nv).double()
        self.robot = Entity(self, "trunk_base", list(pool.joint_names))
        self.board = Entity(self, "skateboard", [
            model.joint(j).name for j in range(model.njnt) if model.joint(j).name.endswith(("_wheel", "_steer"))])
        home, limits = torch.tensor(pool.home).float(), torch.tensor(pool.limits).float()
        self.robot.data.default_joint_pos = home.expand(count, -1)
        self.robot.data.soft_joint_pos_limits = limits.expand(count, -1, -1)
        self.scene = _Scene(robot=self.robot, board=self.board)
        self.scene.env_origins = torch.zeros(count, 3)

        cfg, _ = make_skateboard_config()
        self.feet = SimpleNamespace(site_ids=[0, 1], joint_ids=None, resolve=lambda scene: None)
        self.legs = [self._chain(f"{side}_foot") for side in ("left", "right")]
        self.neck = self._chain(None, "head_roll")
        self.plan = terms.RideCommand(terms.RideCommandCfg(), self)
        self.command_manager = SimpleNamespace(get_term=lambda name: self.plan,
                                               get_command=lambda name: self.plan.command)
        self.rewards = {}
        for name in TASK_REWARDS:
            term = cfg.rewards[name]
            params = dict(term.params)
            if "asset_cfg" in params:
                params["asset_cfg"] = (SimpleNamespace(joint_ids=[pool.joint_names.index("head_yaw")])
                                       if name == "look_ahead" else self.feet)
            if "head_cfg" in params:
                params["head_cfg"] = SimpleNamespace(body_ids=[0])
            self.rewards[name] = term.func, term.weight, params
        # Some costs grow while training goes on. ``hurry`` makes that quicker, for short practice.
        self.stages = {term.params["reward_name"]: term.params["weight_stages"] for term in cfg.curriculum.values()
                       if term.params.get("reward_name") in self.rewards}
        self.hurry, self.steps = hurry, 0
        self.fell = dict(cfg.terminations["fell"].params, asset_cfg=self.feet, head_cfg=SimpleNamespace(body_ids=[0]))
        self.start = dict(cfg.events["reset_on_board"].params, **starts)
        width = (count, 14)
        self.action, self.before, self.joint_velocity = np.zeros(width), np.zeros(width), np.zeros(width)
        self.encoder_offset, self.parameters = np.zeros(width), np.zeros((count, 11))
        self.next_push, self.age = np.zeros(count, int), np.zeros(count, int)
        self.restart(np.arange(count))

    def _chain(self, site, body=None):
        """The joints from the trunk to a sole or a body, to find where it is."""
        model, chain = self.pool.model, []
        tip = model.site(site).pos if site else np.zeros(3)
        body = int(model.site(site).bodyid[0]) if site else model.body(body).id
        while model.body(body).name != "trunk_base":
            joint = int(model.body_jntadr[body])
            chain.insert(0, (torch.tensor(model.body_pos[body]).float(),
                             rotation(torch.tensor(model.body_quat[body])).float(),
                             int(model.jnt_qposadr[joint]) if joint >= 0 else None,
                             torch.tensor(model.jnt_axis[joint]).float(), torch.tensor(model.jnt_pos[joint]).float()))
            body = int(model.body_parentid[body])
        return chain, torch.tensor(tip).float()

    def _places(self, chains):
        found = []
        for chain, tip in chains:
            place, turn = self.qpos[:, :3], rotation(self.qpos[:, 3:7])
            for position, tilt, joint, axis, pivot in chain:
                place, turn = place + turn @ position, turn @ tilt
                if joint is not None:
                    half = self.qpos[:, joint:joint + 1] / 2
                    bent = turn @ rotation(torch.cat((half.cos(), half.sin() * axis), -1))
                    place, turn = place + turn @ pivot - bent @ pivot, bent
            found.append(place + turn @ tip)
        return torch.stack(found, 1)

    def _refresh(self, moved):
        self.qpos, self.qvel = torch.from_numpy(self.pool.qpos).float(), torch.from_numpy(self.pool.qvel).float()
        self.robot.refresh()
        self.board.refresh()
        soles = self._places(self.legs)
        data = self.robot.data
        data.body_link_pos_w = self._places([self.neck])
        data.site_lin_vel_w = (soles - data.site_pos_w) / CONTROL_DT if moved else torch.zeros_like(soles)
        data.site_pos_w = soles

    def restart(self, ids):
        if not len(ids):
            return
        rng, n = self.rng, len(ids)
        where = torch.from_numpy(np.asarray(ids)).long()
        self.into = self.new_qpos, self.new_qvel
        remembered = torch.zeros(self.count, 14)
        self.action_manager = SimpleNamespace(
            _action=remembered, _prev_action=remembered, _prev_prev_action=remembered)
        terms.reset_on_board(self, where, **self.start)
        self.plan.time_left[where] = self._until_change(n)
        self.plan.keep[where] = False
        self.into = torch.from_numpy(self.pool.qpos), torch.from_numpy(self.pool.qvel)
        u = rng.uniform
        self.parameters[ids] = np.column_stack([
            rng.integers(3, 7, n), u(7., 8.2, n), u(.9, 1.1, n), u(.6, 1.3, n), u(.95, 1.08, n),
            u(-.004, .004, (n, 3)), u(-.003, .003, (n, 3))])
        action = remembered[where].numpy().astype(float)
        self.pool.reset(ids, self.new_qpos[where].numpy(), self.new_qvel[where].numpy(), self.parameters[ids],
                        np.where(action.any(1)[:, None], self.pool.home + action, self.new_qpos[where][:, self.robot.joint_q]))
        self.age[ids], self.next_push[ids] = 0, rng.integers(50, 250, n)
        self.action[ids] = self.before[ids] = action
        self.joint_velocity[ids] = 0.
        self.encoder_offset[ids] = u(-.01, .01, (n, 14))
        speeds = self.robot.data.site_lin_vel_w.clone() if hasattr(self.robot.data, "site_pos_w") else None
        self._refresh(False)
        if speeds is not None:
            speeds[where] = 0.
            self.robot.data.site_lin_vel_w = speeds

    def observe(self):
        pool, rng, n, robot = self.pool, self.rng, self.count, self.robot
        noise = lambda size, width: rng.uniform(-size, size, (n, width))
        gyro, down = pool.qvel[:, 3:6], robot.data.projected_gravity_b.numpy()
        joints, velocity = pool.qpos[:, robot.joint_q] - pool.home, pool.qvel[:, robot.joint_v]
        inputs = self.plan.inputs.numpy()
        actor = np.concatenate([gyro + noise(.06, 3), down + noise(.03, 3), joints + self.encoder_offset + noise(.01, 14),
                                self.joint_velocity + noise(.25, 14), self.action, inputs], 1)
        self.joint_velocity = velocity.copy()  # The servos report their speed one step late.
        p = self.parameters
        critic = np.concatenate([
            gyro, down, joints, velocity * .1, self.action, inputs, pool.qvel[:, :3], pool.qpos[:, 2:3] * 10,
            terms.board_state(self, self.feet).numpy(), pool.extra[:, :2] * .1,
            p[:, :1] - 4.5, p[:, 1:2] - 7.5, p[:, 3:4]], 1)
        clean = lambda values: np.nan_to_num(values, posinf=0., neginf=0.).clip(-50, 50).astype(np.float32)
        return clean(actor), clean(critic)

    def step(self, action):
        pool = self.pool
        self.age += 1
        push = np.flatnonzero(self.age >= self.next_push)
        if len(push) and self.push:
            pool.qvel[push, :2] += self.rng.uniform(-self.push, self.push, (len(push), 2))
            self.next_push[push] = self.age[push] + self.rng.integers(100, 250, len(push))
        pool.step(np.clip(pool.home + action, *pool.limits.T))
        broken = ~np.isfinite(pool.qpos).all(1) | ~np.isfinite(pool.qvel).all(1)
        self._refresh(True)
        self.steps += 1
        for name, stages in self.stages.items():
            weight = [stage["weight"] for stage in stages if self.steps * self.hurry >= stage["step"]][-1]
            self.rewards[name] = self.rewards[name][0], weight, self.rewards[name][2]
        rewards = {name: weight * function(self, **params).numpy()
                   for name, (function, weight, params) in self.rewards.items()}
        down, joints = self.robot.data.projected_gravity_b.numpy(), pool.qpos[:, self.robot.joint_q] - pool.home
        target = pool.home + action
        beyond = np.clip(pool.limits[:, 0] - target, 0, 6).sum(1) + np.clip(target - pool.limits[:, 1], 0, 6).sum(1)
        rewards.update(
            upright=np.exp(-np.square(down[:, :2]).sum(1) / .1),
            smooth=-.05 * np.minimum(np.square(action - self.before).sum(1), 30.),
            pose=-.1 * np.square(joints).sum(1).clip(0, 10), limits=-.1 * beyond,
            wobble=-.02 * np.square(pool.qvel[:, 3:5]).sum(1).clip(0, 60))
        fell = broken | terms.fell(self, **self.fell).numpy()
        ended = (self.age >= EPISODE_S / CONTROL_DT) & ~fell
        reward = np.nan_to_num(sum(rewards.values())) * CONTROL_DT - FALL_COST * fell
        self.before, self.action = self.action, action.copy()
        self.plan._update_metrics()
        self.plan.time_left -= CONTROL_DT
        due = (self.plan.time_left <= 0.).nonzero()[:, 0]
        if len(due):
            self.plan._resample_command(due)
            self.plan.time_left[due] = self._until_change(len(due))
        self.plan._update_command()
        tracked = dict(speed_share=self.plan.speed_share, left_over=self.plan.left_over)
        return reward, fell, ended, dict(rewards=rewards, fell=fell, tracked=tracked)

    def _until_change(self, count):
        return torch.from_numpy(self.rng.uniform(*self.plan.cfg.resampling_time_range, count)).float()


class _Scene(dict):
    pass


def stair_actor():
    """The stair policy, with the command inputs that mean something new here switched off."""
    weights = {t.name: torch.tensor(numpy_helper.to_array(t).copy()) for t in onnx.load(str(STAIR_POLICY)).graph.initializer}
    actor = Actor()
    with torch.no_grad():
        for index in range(0, 8, 2):
            actor.mlp[index].weight.copy_(weights[f"mlp.{index}.weight"])
            actor.mlp[index].bias.copy_(weights[f"mlp.{index}.bias"])
        actor.mean.copy_(weights["obs_normalizer._mean"][0])
        actor.std.copy_(next(value for name, value in weights.items() if "Div" in name)[0])
        actor.mlp[0].weight[:, FIRST_NEW_INPUT:] = 0.
        actor.mean[FIRST_NEW_INPUT:], actor.std[FIRST_NEW_INPUT:] = 0., .5
    return actor


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=Path, help="checkpoint of an earlier run; default: the stair policy")
    parser.add_argument("--robots", type=int, default=1024)
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--push", type=float, default=.08, help="largest shove, m/s")
    parser.add_argument("--hurry", type=float, default=1., help="how much faster the costs of bad habits grow")
    parser.add_argument("--std", type=float, help="exploration noise at the start; default: 0.2, or as --start left it")
    parser.add_argument("--entropy", type=float, default=.002)
    parser.add_argument("--rate", type=float, default=2e-4)
    parser.add_argument("--warmup", type=int, default=15, help="rounds in which only the critic learns")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--pack", type=Path, help="only write this checkpoint's actor to OUTPUT, a small .npz file")
    args = parser.parse_args()
    if args.pack:
        actor = torch.load(args.pack, map_location="cpu", weights_only=True)["steady"]
        np.savez_compressed(args.output, **{name: value.numpy().astype(np.float16) for name, value in actor.items()})
        return
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    task = SkateboardTask(args.robots, seed=args.seed, push=args.push, hurry=args.hurry)
    actor, critic = stair_actor(), Critic(task.observe()[1].shape[1])
    if args.start:
        saved = torch.load(args.start, map_location="cpu", weights_only=True)
        actor.load_state_dict(saved["actor"])
        if saved.get("critic"):
            critic.load_state_dict(saved["critic"])
    if args.std or not args.start:
        actor.log_std.data.fill_(math.log(args.std or .2))
    learn(task, actor, critic, args, warmup=args.warmup, average=.98)


if __name__ == "__main__":
    main()
