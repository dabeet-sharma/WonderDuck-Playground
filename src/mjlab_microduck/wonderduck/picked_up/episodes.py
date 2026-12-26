"""Random pick-ups and random non-pick-ups for training and testing the reaction."""

from dataclasses import dataclass
import math

import numpy as np

from .simulate import CONTROL_DT, PickUpSimulation

GRAVITY = 9.81


@dataclass
class Script:
    """What the person does. Times are control steps, angles radians, lengths metres."""

    walking: bool
    lift: int
    down: int
    release: int
    end: int
    rise_s: float
    lower_s: float
    height: float
    tilt: np.ndarray
    sway: tuple
    push_at: int
    push: np.ndarray
    grip: str


def random_script(seed, *, lifted=True):
    rng = np.random.default_rng([seed, 1])
    lift = int(rng.integers(100, 200)) if lifted else 10**9
    down = lift + int(rng.integers(120, 260))
    lower_s = float(rng.uniform(.4, 1.2))
    release = down + int(lower_s / CONTROL_DT) + int(rng.integers(5, 25))
    tilt = rng.uniform(-.5, .5, 3)
    tilt[2] *= 2.
    return Script(
        walking=bool(rng.random() < .4), lift=lift, down=down, release=release,
        end=release + 150 if lifted else 500, rise_s=float(rng.uniform(.25, 1.2)), lower_s=lower_s,
        height=float(rng.uniform(.03, .35)), tilt=tilt,
        sway=(float(rng.uniform(0., .03)), float(rng.uniform(.3, 1.5))),
        push_at=int(rng.integers(20, 100 if lifted else 480)) if rng.random() < .5 else -100,
        push=rng.uniform(-1.2, 1.2, 2), grip="head_roll" if rng.random() < .2 else "trunk_base")


_simulation = None


def build(seed, script, skill):
    """Give each worker process one simulation and restart it for every episode."""
    global _simulation
    if _simulation is None or _simulation.skill_path != skill:
        _simulation = None  # free the old one before building another
        _simulation = PickUpSimulation(skill=skill)
        _simulation.skill_path = skill
    lowpass = float(np.random.default_rng([seed, 2]).choice([1., .7]))
    _simulation.restart(seed=seed, lowpass=lowpass, grip=script.grip)
    return _simulation


def act(simulation, script, step, rng):
    """Move the person's hand, the walking command and the push for this step."""
    s = script
    if s.walking and step % 100 == 30 and step < s.lift:
        simulation.set_velocity(rng.uniform([-.25, -.2, -.9], [.4, .2, .9]))
    if step == s.lift + 50 and rng.random() < .5:
        simulation.set_velocity((0., 0., 0.))
    if step == s.down:
        simulation.set_velocity((0., 0., 0.))
    simulation.data.xfrc_applied[simulation.trunk, :2] = s.push if s.push_at <= step < s.push_at + 8 else 0.
    hand = simulation.hand
    if step == s.lift:
        hand.grab()
    if s.lift <= step < s.down:
        share = min(1., (step - s.lift) * CONTROL_DT / s.rise_s)
        hand.offset[:] = [s.sway[0] * share * math.sin(math.tau * s.sway[1] * step * CONTROL_DT), 0., s.height * share]
        hand.tilt[:] = s.tilt * share
    elif s.down <= step < s.release:
        share = max(0., 1. - (step - s.down) * CONTROL_DT / s.lower_s)
        hand.offset[:] = [0., 0., s.height * share - .004 * (1. - share)]
        # People straighten the robot before its feet touch the floor.
        hand.tilt[:] = s.tilt * max(0., 2. * share - 1.)
    elif step == s.release:
        hand.release()


def weight_share(simulation):
    """Share of the robot's weight that the floor carries."""
    return simulation.feet_on_ground() / (simulation.hand.mass * GRAVITY)
