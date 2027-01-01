"""The flight jacket's flight computer and fans, on a stand-in body with the weight of the rig and the duck.

The whole trip needs Hiwonder's sit policy and about 3 GB, so it is scored by hardware/flight-jacket/sim/evaluate.py.
"""

from pathlib import Path
import sys

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hardware/flight-jacket/sim"))

import flight                                            # noqa: E402
from flight import Flight, MAX_THRUST, safety_line       # noqa: E402

rig_physics = pytest.importorskip("rig_physics")
DUCK = .83                    # the duck with its tail, kg
DUCK_AT = np.array([-.01, 0., .09])


def stand_in():
    """One rigid body: the rig with a duck locked into its seat."""
    rig, centre, inertia = rig_physics.rig_inertia()
    mass = rig + DUCK
    both = (rig * centre + DUCK * DUCK_AT) / mass
    for m, c in ((rig, centre), (DUCK, DUCK_AT)):
        r = c - both
        inertia = inertia + m * ((r @ r) * np.eye(3) - np.outer(r, r))
    spec = mujoco.MjSpec()
    spec.option.timestep = .005
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, .1])
    body = spec.worldbody.add_body(name="rig", pos=[0, 0, .03])
    body.add_freejoint()
    body.mass, body.ipos, body.explicitinertial = mass, both, True
    body.inertia = np.diag(inertia) + DUCK * .004
    for x, y in ((0, .2), (0, -.2), (-.335, 0), (-.16, .1), (-.16, -.1)):
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[x, y, 0], size=[.03, 0, 0], mass=0, density=0)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, model.body("rig").id, mass, both[0]


def fly(seed, **options):
    model, data, body, mass, balance_x = stand_in()
    trip = Flight(model, data, body, mass, balance_x, rig_physics.FANS, seed, **options)
    while not trip.done and trip.time() < trip.seconds + 6:
        data.xfrc_applied[body] = trip.step()
        mujoco.mj_step(model, data)
    return trip, data.xmat[body][8]


def test_the_rig_weighs_what_the_write_up_says():
    assert 1.2 < rig_physics.rig_mass() < 1.4


def test_hover_leaves_every_fan_room_to_spare():
    model, data, body, mass, balance_x = stand_in()
    fans = rig_physics.FANS
    arms = np.vstack([np.ones(3), fans[:, 1], -(fans[:, 0] - balance_x)])
    share = np.linalg.solve(arms, [mass * flight.G, 0., 0.])
    assert (share > 0).all()
    assert (share / MAX_THRUST < .7).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_flies_the_plan_and_lands_upright(seed):
    trip, upright = fly(seed)
    log = trip.log
    assert trip.done and "tipped_at" not in log and upright > .98
    assert .7 < log["height"] < .95 and log["travelled"] > 1.3
    assert log["tilt_deg"] < 12 and log["throttle"] < .8
    assert log["touchdown_speed"] < .8
    assert 1. < trip.summary()["minutes_per_battery"] < 2.5


@pytest.mark.parametrize("fan", [0, 2])
def test_a_stopped_fan_brings_it_down_and_the_computer_cuts_the_others(fan):
    trip, _ = fly(5, failed_fan=fan)
    assert trip.failure_time < trip.log["tipped_at"] < trip.failure_time + 1.
    assert trip.log["lowest_after_failure"] < .2          # it reaches the floor


def test_a_safety_line_keeps_it_off_the_floor():
    trip, _ = fly(5, failed_fan=0, tether=safety_line())
    assert trip.log["lowest_after_failure"] > .3


def test_power_rises_with_thrust():
    powers = [flight.watts(thrust, 7.) for thrust in (2., 5., 8., 12.)]
    assert powers == sorted(powers) and powers[0] > 0
