"""Rehearse a whole ride in simulation, with the files that go on the robot.

    uv run python -m mjlab_microduck.wonderduck.swing.rehearse --out result.json

``ride.Ride`` and the exported skill are used as they are. A small stand-in for
the robot's software answers them: it moves to the home pose, runs the standing
policy whenever no skill is running, and times the skills. As on a robot with
its usual settings, the servos come on in the pose the legs hang in. A stand-in for the
person takes the duck off the seat, puts it on the floor and presses Enter.
"""

import argparse
import json
from pathlib import Path
import tempfile

import mujoco
import numpy as np
import onnxruntime

from ..picked_up.simulate import Hand
from . import evaluate, skill
from .model import SEAT_PARTS
from .pump import HOME, JOINT_ORDER
from .ride import BRAKING, HOLD_S, SKILL, STOP_SKILL, Ride
from .simulate import CONTROL_DT, SwingSimulation

FIRST_SEED = 720000
HOME_RAMP_S = 0.5
STANDING_KP_SHARE = 0.8  # The standing policy runs with softer servos than a skill.
LIMP_KP_SHARE = 0.03   # Servos that are off still resist a little when they are turned.
_SESSIONS = {}


def _session(path):
    if path not in _SESSIONS:  # Opened in each worker; sessions cannot be shared.
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        _SESSIONS[path] = onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])
    return _SESSIONS[path]


class StandIn:
    """The parts of the robot's software that a ride touches."""

    def __init__(self, path, seconds, sim, home_on_init=False):
        """``home_on_init`` is the robot software's other setting: move to the home pose first."""
        self.networks = {"stand": _session(str(skill.TEACHER)), SKILL: _session(str(path))}
        notes = self.networks["stand"].get_modelmeta().custom_metadata_map
        self.home = np.array([float(value) for value in notes["default_joint_pos"].split(",")])
        joints = notes["joint_names"].split(",")
        self.q = np.array([sim.q[JOINT_ORDER.index(joint)] for joint in joints])
        self.v = np.array([sim.v[JOINT_ORDER.index(joint)] for joint in joints])
        self.order = [joints.index(joint) for joint in JOINT_ORDER]  # Back to the simulation's order.
        self.robot = [JOINT_ORDER.index(joint) for joint in joints]
        self.seconds, self.sim, self.time = seconds, sim, 0.0
        self.powered = self.enabled = False
        self.from_pose, self.hold, self.left, self.mode = None, None, 0.0, "held"
        self.homing = 0.0 if home_on_init else None
        self.kp = sim.motor.model.actuator.kp
        self.action = np.zeros(14)
        self.memory = np.zeros((2, 1, 1, skill.MEMORY), np.float32)
        self.tipped = 0.0

    def command(self, method, params):
        if method == "robot.init":
            self.powered, self.from_pose = True, self.sim.data.qpos[self.q].copy()
            self.hold = self.from_pose if self.homing is None else self.home
            self.homing = self.time
        elif method == "robot.relax":
            self.powered, self.enabled, self.mode = False, False, "held"
        elif method == "robot.enable":
            self.enabled = params["on"]
            if not self.enabled and self.mode != "held":  # Straight to the home pose, without a ramp.
                self.mode, self.from_pose, self.hold = "held", self.home, self.home
        elif method == "robot.do" and self.enabled:
            name = params["skill"]
            if self.mode in ("held", "stand") or (name == STOP_SKILL and self.mode != name):
                self.mode, self.left = name, HOLD_S if name == STOP_SKILL else self.seconds
                self.memory[:], self.action = 0, np.zeros(14)

    def step(self):
        ramp = min((self.time - (self.homing or 0.0)) / HOME_RAMP_S, 1.0)
        if self.enabled and ramp >= 1.0 and self.mode == "held":
            self.mode, self.action = "stand", np.zeros(14)
        if self.mode in (SKILL, *BRAKING):
            if self.left <= 0:
                self.mode, self.left = (BRAKING[0], HOLD_S) if self.mode == SKILL else ("stand", 0.0)
            self.left -= CONTROL_DT
        share = STANDING_KP_SHARE if self.mode == "stand" else 1.0 if self.powered else LIMP_KP_SHARE
        self.sim.motor.model.actuator.kp = self.kp * share
        if not self.powered:
            targets = self.sim.data.qpos[self.q].copy()
        elif self.mode == "held":
            targets = self.from_pose + ramp * (self.hold - self.from_pose)
        else:
            targets = self.home + self._infer()
        gyro = self.sim.gyro()
        self.sim.step(targets[self.order])
        self.time += CONTROL_DT
        gravity = -self.sim.data.xmat[self.sim.root].reshape(3, 3)[2]
        self.tipped = self.tipped + CONTROL_DT if gravity[2] > -0.5 else 0.0
        with_mouth = lambda values: np.insert(values, 9, 0.0).tolist()
        noise = self.sim.rng.normal(0, 0.002, 14)
        return dict(t=self.time, policy=self.mode, imu=dict(gyro=gyro.tolist()),
                    safety=dict(gravity=gravity.tolist(), fallen=self.tipped > 0.2),
                    targets=with_mouth(self.sim.targets[self.robot]),
                    joints=with_mouth(self.sim.data.qpos[self.q] + noise))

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


class Person:
    """Undoes the strap, carries the duck off the seat and stands it on the floor."""

    PATH = ((1.0, (0, 0, 0.05)), (1.5, (0.45, 0, 0.05)))  # Seconds, then where to from the seat.
    LOWER = 0.1  # m/s
    CROOKED = np.radians(6)  # How far from upright the duck may be set down.

    def __init__(self, sim, seed):
        self.sim, self.hand = sim, None
        rng = np.random.default_rng([seed, 1])
        direction = rng.uniform(0, 2 * np.pi)
        self.tilt = rng.uniform(0, self.CROOKED) * np.array([np.cos(direction), np.sin(direction), 0.0])
        self.grip = rng.uniform(150, 500), rng.uniform(0.8, 3.0)
        self.seat = [geom for geom in range(sim.model.ngeom) if sim.model.geom(geom).name in SEAT_PARTS]
        self.kept = {name: getattr(sim.model, name).copy() for name in
                     ("tendon_stiffness", "tendon_limited", "geom_contype", "geom_conaffinity", "body_inertia")}

    def restore(self):
        for name, value in self.kept.items():
            getattr(self.sim.model, name)[:] = value
        self.sim.data.xfrc_applied[:] = 0

    def take(self):
        """The strap is off. From here on the seat and its cords no longer matter."""
        model, seat = self.sim.model, self.sim.model.body("swing_seat").id
        model.tendon_stiffness[:], model.tendon_limited[:] = 0, 0
        model.geom_contype[self.seat] = model.geom_conaffinity[self.seat] = 0
        model.body_mass[seat], model.body_inertia[seat] = 1e-3, 1e-6
        self.hand = Hand(model, self.sim.data, "trunk_base", *self.grip)
        self.hand.mass = float(model.body_mass.sum())
        self.hand.grab()
        self.path, self.start, self.age, self.grounded = list(self.PATH), np.zeros(3), 0.0, False

    def move(self):
        """Carry, then lower until both feet are down, then only keep the duck from tipping."""
        if self.hand is None:
            return
        if self.path:
            seconds, goal = self.path[0]
            self.age += CONTROL_DT
            share = min(self.age / seconds, 1.0)
            self.hand.offset[:] = self.start + share * (np.array(goal) - self.start)
            if share >= 1.0:
                self.path.pop(0)
                self.start, self.age = np.array(goal, dtype=float), 0.0
        elif not self.grounded:
            self.hand.tilt[:] = self.tilt
            self.hand.offset[2] -= self.LOWER * CONTROL_DT
            self.grounded = self.feet() == {"left", "right"}
        self.hand.apply()
        if self.grounded and self.hand.holding:
            self.sim.data.xfrc_applied[self.hand.body, 2] = 0  # The floor carries it now.

    def let_go(self):
        self.hand.release()

    def feet(self):
        """Which legs touch the floor."""
        model, contact, touching = self.sim.model, self.sim.data.contact, set()
        for pair in contact.geom[:self.sim.data.ncon]:
            bodies = model.geom_bodyid[pair]
            if 0 in bodies:
                name = model.body(int(bodies.max())).name
                touching |= {side for side in ("left", "right") if side in name}
        return touching


def ride(path, seed, seconds, *, randomize=True, record=None, stop_at=None, early_enter=False):
    """One whole ride: strapped in and still, up, down again, off the seat and onto its feet.

    ``stop_at`` presses Ctrl-C at that second of the swinging. ``early_enter`` also
    presses Enter while the duck still hangs in the seat, which must change nothing."""
    sim = evaluate._SIMULATION = evaluate._SIMULATION or SwingSimulation()
    # The person lets go of limp legs and a limp neck somewhere near the home pose.
    hanging = np.clip(HOME + np.random.default_rng([seed, 2]).normal(0, 0.2, 14), *sim.limits.T)
    sim.restart(seed, randomize=randomize, pose=hanging if randomize else HOME)
    robot, rider, person = StandIn(path, seconds, sim, home_on_init=seed % 4 == 0), Ride(), Person(sim, seed)
    for _ in range(100):
        robot.step()
    tipped = longest_tipped = 0.0
    angles, wild, sideways, twist, contacts, standing, times = [], 0.0, 0.0, 0.0, 0, 0, {}
    fooled = False
    try:
        while not rider.finished and robot.time < 200:
            person.move()
            state = robot.step()
            commands = rider.update(state)
            times.setdefault(rider.stage, robot.time)
            age = robot.time - times[rider.stage]
            if rider.stage == "swinging" and stop_at and age >= stop_at:
                commands += rider.interrupt()
            elif rider.stage == "holding":
                if early_enter and 2.0 <= age < 2.0 + CONTROL_DT:
                    commands += rider.answer("")
                    fooled = rider.stage != "holding"
                if person.hand is None and age > 3.0:
                    person.take()
                elif person.hand and person.grounded:
                    down = times.setdefault("grounded", robot.time)
                    if robot.time - down > 1.5 and round((robot.time - down) / CONTROL_DT) % 50 == 0:
                        commands += rider.answer("")
            elif rider.stage == "standing" and age > 1.0 and person.hand.holding:
                person.let_go()
            for method, params in commands:
                robot.command(method, params)
            if person.hand is None:
                measured = sim.measure()
                angles.append(abs(measured["angle"]))
                sideways, twist = max(sideways, abs(measured["sideways"])), max(twist, measured["twist"])
                contacts += sim.touching() > 0
                standing += state["policy"] == "stand"
                wild = max(wild, *map(abs, state["imu"]["gyro"][::2]))
                tipped = tipped + CONTROL_DT if state["safety"]["gravity"][2] > -0.5 else 0.0
                longest_tipped = max(longest_tipped, tipped)
            if record is not None:
                record.append(np.r_[sim.data.qpos, person.hand is not None])
        stood = 0
        for _ in range(250):  # Five seconds on its own feet.
            robot.step()
            stood += sim.data.xmat[sim.root][8] > 0.9
            if record is not None:
                record.append(np.r_[sim.data.qpos, True])
    finally:
        person.restore()
        sim.motor.model.actuator.kp = robot.kp
    angles, off = np.degrees(angles), times.get("holding", robot.time)
    return dict(seed=seed, ended=rider.stage, highest_deg=float(angles.max()),
                seconds_to_stop=float(off - times.get("stopping", off)),
                left_over_deg=float(angles[-100:].max()), sideways_m=float(sideways),
                twist_deg=float(np.degrees(twist)), contact_share=contacts / len(angles),
                standing_frames=int(standing), fastest_roll_or_turn=float(wild), fooled=bool(fooled), tipped_s=longest_tipped,
                stands=bool(rider.stage == "done" and stood == 250), stages=list(times))


def _job(job):
    path, seed, seconds, stop_at = job
    return ride(path, seed, seconds, stop_at=stop_at, early_enter=True)


def summarize(results):
    def spread(name, scale=1.0, digits=1):
        values = scale * np.array([result[name] for result in results])
        return dict(median=round(float(np.median(values)), digits), worst=round(float(values.max()), digits))

    count = lambda test: sum(bool(test(result)) for result in results)
    return dict(
        ended_standing=count(lambda r: r["stands"]), clean=count(lambda r: r["sideways_m"] < 0.05 and r["twist_deg"] < 15),
        reached_30_deg=count(lambda r: r["highest_deg"] >= 30),
        tricked_by_enter_in_the_seat=count(lambda r: r["fooled"]),
        highest_deg=dict(median=spread("highest_deg")["median"], lowest=round(min(r["highest_deg"] for r in results), 1)),
        seconds_to_stop=spread("seconds_to_stop"), left_over_deg=spread("left_over_deg"),
        sideways_mm=spread("sideways_m", 1000), twist_deg=spread("twist_deg"),
        fastest_roll_or_turn=spread("fastest_roll_or_turn", digits=2),
        longest_tipped_past_60_deg_s=spread("tipped_s", digits=2), contact_share=spread("contact_share", digits=3),
        standing_policy_frames_in_the_seat=spread("standing_frames", digits=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seconds", type=float, default=30.0, help="how long to pump")
    parser.add_argument("--first-seed", type=int, default=FIRST_SEED)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    seeds = range(args.first_seed, args.first_seed + args.trials)
    moments = [float(np.random.default_rng(seed).uniform(1, args.seconds - 1)) for seed in seeds]
    report = dict(source="simulation, with a stand-in for the robot's software and for the person",
                  pumping_seconds=args.seconds, trials=args.trials, seeds=[seeds[0], seeds[-1]], rides={})
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "swing.onnx"
        skill.build(path)
        with evaluate.workers() as pool:
            for name, stops in (("whole ride", [None] * args.trials), ("stopped early at a random moment", moments)):
                results = pool.map(_job, [(path, seed, args.seconds, stop) for seed, stop in zip(seeds, stops)], chunksize=1)
                report["rides"][name] = summarize(results)
                for result in results:
                    if not result["stands"] or result["fooled"]:
                        print("look at", result, flush=True)
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
