"""Record moments of the trained headstand, for the come-down training to start from.

    uv run python experiments/headstand/record_hold_states.py

Runs the released headstand on random robots in the replay simulator and saves
the robot's state every 0.2 seconds once it is up.
"""

from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context

import numpy as np
import torch

from mjlab_microduck.wonderduck.flip.evaluate import SUBSTEPS, load, randomize
from mjlab_microduck.wonderduck.headstand_down.task import STATES
from mjlab_microduck.wonderduck.infer_velocity import CONTROL_DT
from mjlab_microduck.wonderduck.tasks.headstand_terms import RUNTIME_SETTLED_TARGETS, HeadstandPhase
from replay_check import POLICY

FIRST_SEED, TRIALS = 700000, 100


def record(seed):
    rng = np.random.default_rng(seed)
    sim = load(POLICY)
    randomize(sim, "flip", rng, body_grip=rng.uniform(0.4, 1.3))
    data, trunk = sim.data, sim.trunk
    settled = np.array([RUNTIME_SETTLED_TARGETS[name] for name in sim.adapter.joint_names], np.float32)
    phase, twist, states = HeadstandPhase.create(1, "cpu"), np.zeros(3, np.float32), []
    sim.task_twist = lambda: twist
    sim.last_action[:] = settled - sim.adapter.policy_reference
    for step in range(round(7.0 / CONTROL_DT)):
        sim.session, sim.clip_targets = sim.flipping, True
        down = -data.xmat[trunk].reshape(3, 3)[2]
        phase.update(torch.tensor(down[None], dtype=torch.float32))
        twist[:] = phase.command()[0].numpy()
        if step >= 150 and step % 10 == 0 and down[2] > 0.9:
            states.append(np.r_[data.qpos[2:21], data.qvel[:20], sim.last_action + sim.adapter.policy_reference,
                                twist[0]].round(5).tolist())
        sim.control_step()
        for _ in range(SUBSTEPS):
            sim.physics_step()
    return states


def main():
    load(POLICY)
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as pool:
        states = [state for trial in pool.map(record, range(FIRST_SEED, FIRST_SEED + TRIALS)) for state in trial]
    rng = np.random.default_rng(0)
    keep = rng.choice(len(states), 600, replace=False)
    STATES.write_text(json.dumps(dict(
        layout="height, quaternion wxyz, 14 joints, 20 velocities, 14 joint targets, phase angle as a share of a turn",
        states=[states[i] for i in sorted(keep)])) + "\n")
    print(f"kept 600 of {len(states)} states")


if __name__ == "__main__":
    main()
