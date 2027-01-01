"""Measure how high the WonderDuck swings, over many random simulated robots.

    uv run python -m mjlab_microduck.wonderduck.swing.evaluate --out result.json

Add ``--policy swing.onnx`` to test a trained policy on the same robots.
"""

import argparse
import json
import multiprocessing
from pathlib import Path

import numpy as np

from .pump import HOME, Pump
from .simulate import CONTROL_DT, SEATED_POSE, SwingSimulation

FIRST_SEED = 730000
LATE_S = 4.0  # At least two full swings.
_SIMULATION = None


class Policy:
    """A trained swing policy, fed what the robot can measure."""

    ACTION_SCALE = 0.7  # As in tasks/wonderduck_swing_env_cfg.py.

    def __init__(self, path):
        self.path, self.session = str(path), None

    def reset(self):
        if self.session is None:  # Opened in each worker; sessions cannot be shared.
            import onnxruntime

            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            self.session = onnxruntime.InferenceSession(
                self.path, options, providers=["CPUExecutionProvider"])
        self.action = np.zeros(14)

    def act(self, gyro):
        sim = _SIMULATION
        turn = sim.data.xmat[sim.root].reshape(3, 3)
        observation = np.r_[
            gyro, -turn[2], sim.data.qpos[sim.q] - SEATED_POSE, sim.data.qvel[sim.v], self.action,
            0.0, turn[0, 1], turn[2, 1], np.zeros(10)]  # Heading cue, then unused commands.
        name = self.session.get_inputs()[0].name
        self.action = self.session.run(None, {name: observation[None].astype(np.float32)})[0][0]
        return SEATED_POSE + self.ACTION_SCALE * self.action


def workers():
    """Processes that share one compiled model, which needs a lot of memory to build."""
    global _SIMULATION
    _SIMULATION = _SIMULATION or SwingSimulation()
    return multiprocessing.get_context("fork").Pool()


def run(pump, seed, seconds, *, randomize=True, start_angle=0.0, record=None):
    """Swing one robot from rest. ``pump=None`` sits still."""
    global _SIMULATION
    sim = _SIMULATION = _SIMULATION or SwingSimulation()
    sim.restart(seed, randomize=randomize, start_angle=start_angle,
                pose=HOME if isinstance(pump, Pump) else SEATED_POSE)
    if pump:
        pump.reset()
    angles, lean, sideways, twist, shortest, longest, contacts, torque = [], [], [], [], [], [], [], []
    for _ in range(round(seconds / CONTROL_DT)):
        sim.step(pump.act(sim.gyro()) if pump else SEATED_POSE)
        state = sim.measure()
        angles.append(state["angle"])
        lean.append(state["lean"])
        sideways.append(abs(state["sideways"]))
        twist.append(state["twist"])
        shortest.append(state["shortest"])
        longest.append(state["longest"])
        contacts.append(sim.touching() > 0)
        torque.append(np.abs(sim.data.actuator_force).max())
        if record is not None:
            record.append(sim.data.qpos.copy())
    angles = np.degrees(np.unwrap(angles))
    late = angles[-round(LATE_S / CONTROL_DT):]
    reached = np.flatnonzero(np.abs(angles) >= 30)
    return dict(
        seed=seed, late_angle_deg=float((late.max() - late.min()) / 2),
        forward_deg=float(angles.max()), backward_deg=float(-angles.min()),
        seconds_to_30_deg=float((reached[0] + 1) * CONTROL_DT) if len(reached) else None,
        lean_deg=float(np.degrees(max(lean) - min(lean))), sideways_m=float(max(sideways)), twist_deg=float(np.degrees(max(twist))),
        shortest_cord_m=float(min(shortest)), longest_cord_m=float(max(longest)),
        contact_share=float(np.mean(contacts)), peak_torque_nm=float(max(torque)))


def _job(job):
    pump, seed, seconds = job
    return run(pump, seed, seconds)


def summarize(results):
    def middle(name):
        values = [result[name] for result in results if result[name] is not None]
        return round(float(np.median(values)), 2) if values else None

    angles = [result["late_angle_deg"] for result in results]
    return dict(
        median_angle_deg=middle("late_angle_deg"), lowest_angle_deg=round(min(angles), 1),
        highest_angle_deg=round(max(angles), 1),
        reached_30_deg=sum(result["seconds_to_30_deg"] is not None for result in results),
        # Stayed within 5 cm of straight and never turned more than 15 degrees.
        clean=sum(result["sideways_m"] < 0.05 and result["twist_deg"] < 15 for result in results),
        median_seconds_to_30_deg=middle("seconds_to_30_deg"),
        median_lean_range_deg=middle("lean_deg"),
        median_sideways_mm=round(1000 * float(np.median([result["sideways_m"] for result in results])), 1),
        most_sideways_mm=round(1000 * max(result["sideways_m"] for result in results), 1),
        most_twist_deg=round(max(result["twist_deg"] for result in results), 1),
        shortest_cord_mm=round(1000 * min(result["shortest_cord_m"] for result in results), 1),
        median_contact_share=middle("contact_share"),
        peak_torque_nm=round(max(result["peak_torque_nm"] for result in results), 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--first-seed", type=int, default=FIRST_SEED)
    parser.add_argument("--policy", type=Path, help="exported ONNX policy to test instead of the controller")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    seeds = range(args.first_seed, args.first_seed + args.trials)
    report = dict(source="simulation", controller=("trained policy" if args.policy else
                                                    "gyro-timed pumping, not a trained policy"),
                  start="hanging still", seconds=args.seconds, trials=args.trials,
                  seeds=[seeds[0], seeds[-1]], conditions={})
    with workers() as pool:
        for label, pump in (("pumping", Policy(args.policy) if args.policy else Pump()), ("sitting still", None)):
            results = pool.map(_job, [(pump, seed, args.seconds) for seed in seeds], chunksize=1)
            report["conditions"][label] = summarize(results)
            print(label, report["conditions"][label], flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
