"""Rehearse a whole ride in simulation, with the files that go on the robot.

    uv run python -m mjlab_microduck.wonderduck.swing.rehearse --out result.json

``ride.Ride`` and the exported skill are used as they are. A small stand-in for
the robot's software answers them: it moves to the home pose, runs the standing
policy whenever no skill is running, and times the skill and its ending.
"""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import onnxruntime

from . import evaluate, skill
from .pump import JOINT_ORDER
from .ride import BRAKING, HOLD_S, SKILL, Ride
from .simulate import CONTROL_DT, SwingSimulation

FIRST_SEED = 710000
HOME_RAMP_S = 0.5
_SESSIONS = {}


def _session(path):
    if path not in _SESSIONS:  # Opened in each worker; sessions cannot be shared.
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        _SESSIONS[path] = onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])
    return _SESSIONS[path]


class StandIn:
    """The parts of the robot's software that a ride touches."""

    def __init__(self, path, seconds, sim):
        self.networks = {"stand": _session(str(skill.TEACHER)), SKILL: _session(str(path))}
        notes = self.networks["stand"].get_modelmeta().custom_metadata_map
        self.home = np.array([float(value) for value in notes["default_joint_pos"].split(",")])
        joints = notes["joint_names"].split(",")
        self.q = np.array([sim.q[JOINT_ORDER.index(joint)] for joint in joints])
        self.v = np.array([sim.v[JOINT_ORDER.index(joint)] for joint in joints])
        self.order = [joints.index(joint) for joint in JOINT_ORDER]  # Back to the simulation's order.
        self.seconds, self.sim, self.time = seconds, sim, 0.0
        self.from_pose, self.homing, self.enabled, self.left, self.mode = None, None, False, 0.0, "held"
        self.action = np.zeros(14)
        self.memory = np.zeros((2, 1, 1, 3), np.float32)

    def command(self, method, params):
        if method == "robot.init":
            self.homing, self.from_pose = self.time, self.sim.data.qpos[self.q].copy()
        elif method == "robot.enable":
            self.enabled = params["on"]
        elif method == "robot.do" and self.mode == "stand":
            self.mode, self.left = params["skill"], self.seconds
            self.memory[:] = 0

    def step(self):
        ramp = 1.0 if self.homing is None else min((self.time - self.homing) / HOME_RAMP_S, 1.0)
        if self.enabled and ramp >= 1.0 and self.mode == "held":
            self.mode = "stand"
        if self.mode in (SKILL, BRAKING):
            if self.left <= 0:
                self.mode, self.left = {SKILL: (BRAKING, HOLD_S), BRAKING: ("stand", 0.0)}[self.mode]
            self.left -= CONTROL_DT
        if self.homing is None:
            targets = self.sim.data.qpos[self.q].copy()
        elif self.mode == "held":
            targets = self.from_pose + ramp * (self.home - self.from_pose)
        else:
            targets = self.home + self._infer()
        self.gyro = self.sim.gyro()
        self.sim.step(targets[self.order])
        self.time += CONTROL_DT
        return dict(t=self.time, policy=self.mode, imu=dict(gyro=self.gyro.tolist()))

    def _infer(self):
        sim = self.sim
        observation = np.r_[
            sim.gyro(), -sim.data.xmat[sim.root].reshape(3, 3)[2], sim.data.qpos[self.q] - self.home,
            sim.data.qvel[self.v], self.action, float(self.mode == SKILL), np.zeros(12)][None].astype(np.float32)
        if self.mode == "stand":
            network = self.networks["stand"]
            self.action = network.run(None, {network.get_inputs()[0].name: observation})[0][0]
        else:
            action, *memory = self.networks[SKILL].run(
                ["actions", "h_out", "c_out"], dict(obs=observation, h_in=self.memory[0], c_in=self.memory[1]))
            self.action, self.memory = action[0], np.stack(memory)
        return self.action


def ride(path, seed, seconds, *, randomize=True, record=None):
    """One whole ride. The duck starts seated and still, and is let go once it is still again."""
    sim = evaluate._SIMULATION = evaluate._SIMULATION or SwingSimulation()
    sim.restart(seed, randomize=randomize)
    robot, rider = StandIn(path, seconds, sim), Ride()
    angles, sideways, twist, contacts, standing, stopping = [], 0.0, 0.0, 0, 0, None
    while not rider.finished:
        state = robot.step()
        for method, params in rider.update(state):
            robot.command(method, params)
        measured = sim.measure()
        angles.append(abs(measured["angle"]))
        sideways, twist = max(sideways, abs(measured["sideways"])), max(twist, measured["twist"])
        contacts += sim.touching() > 0
        standing += state["policy"] == "stand"
        if state["policy"] == BRAKING and stopping is None:
            stopping = len(angles)
        if record is not None:
            record.append(sim.data.qpos.copy())
    angles = np.degrees(angles)
    return dict(seed=seed, ended=rider.stage, highest_deg=float(angles.max()),
                seconds_to_stop=float((len(angles) - (stopping or 0)) * CONTROL_DT),
                left_over_deg=float(angles[-100:].max()), sideways_m=float(sideways),
                twist_deg=float(np.degrees(twist)), contact_share=contacts / len(angles), standing_frames=int(standing))


def _job(job):
    return ride(*job)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seconds", type=float, default=30.0, help="how long to pump")
    parser.add_argument("--first-seed", type=int, default=FIRST_SEED)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    seeds = range(args.first_seed, args.first_seed + args.trials)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "swing.onnx"
        skill.build(path)
        with evaluate.workers() as pool:
            results = pool.map(_job, [(path, seed, args.seconds) for seed in seeds], chunksize=1)

    def spread(name, scale=1.0, digits=1):
        values = scale * np.array([result[name] for result in results])
        return dict(median=round(float(np.median(values)), digits), worst=round(float(values.max()), digits))

    report = dict(
        source="simulation, with a stand-in for the robot's software", pumping_seconds=args.seconds,
        trials=args.trials, seeds=[seeds[0], seeds[-1]],
        ended_as_planned=sum(result["ended"] == "done" for result in results),
        reached_30_deg=sum(result["highest_deg"] >= 30 for result in results),
        clean=sum(result["sideways_m"] < 0.05 and result["twist_deg"] < 15 for result in results),
        highest_deg=dict(median=spread("highest_deg")["median"],
                         lowest=round(min(result["highest_deg"] for result in results), 1)),
        seconds_to_stop=spread("seconds_to_stop"), left_over_deg=spread("left_over_deg"),
        sideways_mm=spread("sideways_m", 1000), twist_deg=spread("twist_deg"),
        contact_share=spread("contact_share", digits=3), standing_policy_frames=spread("standing_frames", digits=0))
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
