"""Check the pumping on swings and robots that differ from the plan.

    uv run python -m mjlab_microduck.wonderduck.swing.variations --out result.json

Each case changes one thing by more than a careful build would, then pumps for
40 s and brakes. Nothing in the controller is told about the change.
"""

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from . import evaluate, model
from .pump import HOME, Pump
from .simulate import CONTROL_DT, SwingSimulation

FIRST_SEED = 740000
PUMP_S, BRAKE_S = 40.0, 35.0
CASES = {
    "as planned": {},
    "cords 34 cm instead of 42": dict(cord=0.34),
    "cords 52 cm": dict(cord=0.52),
    "three times the losses in cords and air": dict(loss=0.15),
    "six times the losses": dict(loss=0.30),
    "seat half again as heavy": dict(seat=1.5),
    "duck 15% heavier": dict(duck=1.15),
    "servos 40% softer": dict(softness=0.6),
    "servos twice as slow to answer": dict(lag=8),
    "gyro reads 0.1 rad/s off": dict(gyro_error=0.1),
    "battery at 6.6 V": dict(battery=6.6),
}


def run(job):
    name, seed = job
    case, sim = CASES[name], evaluate._SIMULATION
    swing, data, actuator = sim.model, sim.data, sim.motor.model.actuator
    kept = swing.tendon_lengthspring.copy(), swing.tendon_range.copy(), swing.qpos0.copy()
    length = case.get("cord", model.CORD_LENGTH)
    swing.tendon_lengthspring[:, 1], swing.tendon_range[:, 1] = length, length + 0.015
    drop = (length**2 - ((model.FRONT - model.BACK) / 2) ** 2) ** 0.5
    swing.qpos0[2] = model.ANCHOR_HEIGHT - drop - model.RAIL_HEIGHT - 0.001
    sim.restart(seed, pose=HOME)
    seat = swing.body("swing_seat").id
    if "loss" in case:
        swing.dof_damping[:3] = case["loss"]
    if "seat" in case:
        swing.body_mass[seat] *= case["seat"]
    if "duck" in case:
        swing.body_mass[np.arange(swing.nbody) != seat] *= case["duck"]
    if "softness" in case:
        actuator.kp = actuator.kp * case["softness"]
    if "lag" in case:
        sim.lag, sim.pending = case["lag"], [sim.targets.copy()] * case["lag"]
    if "gyro_error" in case:
        sim.gyro_bias = np.array([0.0, case["gyro_error"], 0.0])
    if "battery" in case:
        actuator.vin = case["battery"]
        torque = actuator.vin * sim.motor.model.kt.value / sim.motor.model.R.value
        swing.actuator_forcerange[:] = -torque, torque
    position, speed = data.qpos.copy(), data.qvel.copy()
    mujoco.mj_setConst(swing, data)  # For the changed masses. It also moves the robot, so put it back.
    data.qpos[:], data.qvel[:] = position, speed
    mujoco.mj_forward(swing, data)

    pump, angles, sideways, twist, down = Pump(), [], 0.0, 0.0, None
    pumping = round(PUMP_S / CONTROL_DT)
    for step in range(pumping + round(BRAKE_S / CONTROL_DT)):
        sim.step(pump.act(sim.gyro(), brake=step >= pumping))
        state = sim.measure()
        angles.append(abs(math.degrees(state["angle"])))
        sideways, twist = max(sideways, abs(state["sideways"])), max(twist, state["twist"])
        if down is None and step > pumping and pump.share == 0.0:
            down = (step - pumping) * CONTROL_DT
    swing.tendon_lengthspring[:], swing.tendon_range[:], swing.qpos0[:] = kept
    return dict(name=name, highest=max(angles[pumping - 200:pumping]), down=down, left=max(angles[-100:]),
                clean=sideways < 0.05 and math.degrees(twist) < 15)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--first-seed", type=int, default=FIRST_SEED)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    seeds = range(args.first_seed, args.first_seed + args.trials)
    report = dict(source="simulation", pumping_seconds=PUMP_S, braking_seconds=BRAKE_S, trials=args.trials,
                  seeds=[seeds[0], seeds[-1]], cases={})
    with evaluate.workers() as pool:
        results = pool.map(run, [(name, seed) for name in CASES for seed in seeds], chunksize=1)
    for name in CASES:
        runs = [result for result in results if result["name"] == name]
        down = [result["down"] for result in runs if result["down"] is not None]
        report["cases"][name] = dict(
            median_highest_deg=round(float(np.median([result["highest"] for result in runs])), 1),
            lowest_highest_deg=round(min(result["highest"] for result in runs), 1),
            clean=sum(result["clean"] for result in runs), legs_down=len(down),
            median_seconds_to_legs_down=round(float(np.median(down)), 1) if down else None,
            longest_seconds_to_legs_down=round(max(down), 1) if down else None,
            most_swing_left_deg=round(max(result["left"] for result in runs), 1))
        print(name, report["cases"][name], flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
