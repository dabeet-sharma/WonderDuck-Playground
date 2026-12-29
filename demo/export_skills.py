"""Write the skills that need something to ride on: swing, bicycle, skateboard and roller skates.

    uv run --with fast-simplification python demo/export_skills.py [swing bicycle skateboard skating]

Each becomes NAME.xml (physics, taken from the skill's own simulator), NAME.json (start position and settings) and
NAME-look.json/.bin (what the duck rides on, from the print files or the simulator's own shapes).
"""

import argparse
from dataclasses import asdict
import json

import mujoco
import numpy as np
import trimesh
from trimesh.transformations import quaternion_matrix, translation_matrix

from export_physics import ASSETS, scene
from export_shell import reduce, write
from mjlab_microduck.wonderduck.bicycle import evaluate as bicycle_test, record, rider as cyclist
from mjlab_microduck.wonderduck.bicycle.simulate import BicycleSimulation
from mjlab_microduck.wonderduck.robot.resources import home_joint_positions
from mjlab_microduck.wonderduck.skateboard.rider import RiderCfg
from mjlab_microduck.wonderduck.skateboard.simulate import SkateSimulation
from mjlab_microduck.wonderduck.skating import gait, racer, rink, track
from mjlab_microduck.wonderduck.swing import model as swing_model, pump, simulate as swing

COLOURS = {"yellow": (.96, .77, .09), "blue": (.12, .31, .55), "black": (.13, .14, .16), "white": (.94, .92, .87),
           "grey": (.76, .78, .8), "red": (.95, .35, .17), "wood": (.45, .29, .17)}
DUCKS_ON_SKATES = 3


def colour(rgba):
    return min(COLOURS, key=lambda name: np.abs(np.array(COLOURS[name]) - rgba[:3]).sum())


def shapes(model, chosen, strip=""):
    """The simulator's own shapes: boxes, bars and wheels, in their bodies' frames."""
    kinds, groups = mujoco.mjtGeom, {}
    for g in range(model.ngeom):
        geom, size = model.geom(g), model.geom_size[g]
        if not chosen(geom.name, model.body(model.geom_bodyid[g]).name, g):
            continue
        if model.geom_type[g] == kinds.mjGEOM_BOX:
            mesh = trimesh.creation.box(2 * size)
        elif model.geom_type[g] == kinds.mjGEOM_CYLINDER:
            mesh = trimesh.creation.cylinder(size[0], 2 * size[1], sections=40)
        elif model.geom_type[g] == kinds.mjGEOM_CAPSULE:
            mesh = trimesh.creation.capsule(height=2 * size[1], radius=size[0], count=(12, 12))
        else:
            raise ValueError(f"{geom.name}: no drawing for this shape")
        mesh.apply_transform(translation_matrix(model.geom_pos[g]) @ quaternion_matrix(model.geom_quat[g]))
        body = model.body(model.geom_bodyid[g]).name.removeprefix(strip)
        groups.setdefault((body, colour(model.geom_rgba[g])), []).append(trimesh.graph.smooth_shade(mesh, angle=.7))
    return groups


def save(name, model, data, groups, settings):
    (ASSETS / f"{name}.xml").write_text(scene(model))
    settings = {"timestep": model.opt.timestep, "qpos": np.round(data.qpos, 7).tolist(),
                "qvel": np.round(data.qvel, 7).tolist(), **settings}
    (ASSETS / f"{name}.json").write_text(json.dumps(settings) + "\n")
    write(f"{name}-look", groups)
    print(f"{name}.xml: {(ASSETS / f'{name}.xml').stat().st_size / 1e3:.0f} kB")


def export_swing():
    sim = swing.SwingSimulation()
    sim.restart(randomize=False, pose=pump.HOME)
    parameters = json.loads(pump.PARAMETERS.read_text())
    display = swing.build_swing_spec().compile()
    groups = shapes(display, lambda geom, body, g: geom.startswith(("swing_frame", "seat_")))
    cords = [[f"swing_anchor_{'left' if y > 0 else 'right'}", f"{name}_tie"] for name, (x, y) in swing_model.CORDS.items()]
    save("swing", sim.model, sim.data, groups, {
        "joints": swing.JOINTS, "lag": sim.lag, "smoothing": swing._NEWEST.tolist(), "cords": cords,
        "gyroSmoothing": swing.GYRO_SMOOTHING, "anchorHeight": swing_model.ANCHOR_HEIGHT,
        "rest": (pump._SEATED * ~pump._PUMPED).tolist(), "pumpMap": pump._PUMP_MAP.tolist(),
        "home": pump.HOME.tolist(), "steadyMap": pump._STEADY_MAP.tolist(), "poseLimits": pump.POSE_LIMITS.tolist(),
        "steadyLimits": pump.STEADY_LIMITS.tolist(), "brakeShare": pump.BRAKE_SHARE.tolist(), **parameters})


def export_bicycle():
    sim = BicycleSimulation(side_wheel_gap=None).reset(randomize=False, phase=0.)
    still = mujoco.MjData(sim.model)
    still.qpos[:] = sim.data.qpos
    still.qpos[:7] = 0, 0, 0, 1, 0, 0, 0
    mujoco.mj_kinematics(sim.model, still)
    groups = {}
    for name, rgba, body, place, turn in record.part_places():
        if name.startswith("side_wheel"):
            continue
        index = sim.model.body(body).id
        frame = translation_matrix(still.xpos[index]) @ quaternion_matrix(still.xquat[index])
        mesh = reduce(record.PARTS / f"{name}.stl", .001)
        mesh.apply_transform(np.linalg.inv(frame) @ translation_matrix(place) @ quaternion_matrix(turn))
        groups.setdefault((body, colour(rgba)), []).append(mesh)
    save("bicycle", sim.model, sim.data, groups, {
        "joints": cyclist.JOINTS, "lag": sim.lag, "home": sim.home.tolist(), "gains": asdict(sim.rider.gains)})


def export_skateboard():
    sim = SkateSimulation()
    sim.reset(speed=.6)
    ride = lambda name: name in ("skateboard", "front_truck", "rear_truck") or name.endswith("_wheel")
    groups = shapes(sim.model, lambda geom, body, g: ride(body))
    save("skateboard", sim.model, sim.data, groups, {
        "joints": rink.JOINTS, "lag": sim.lag, "home": sim.home.tolist(), "rider": asdict(RiderCfg())})


def export_skating():
    world = rink.Rink(DUCKS_ON_SKATES)
    world.reset([(0., 1. * i, 0.) for i in range(DUCKS_ON_SKATES)])
    display = rink.build_world(1).compile()
    groups = shapes(display, lambda geom, body, g: any(
        part in geom for part in ("_skate_plate", "_skate_rail", "_tyre", "_hub", "_spoke")), "duck0_")
    save("skating", world.model, world.data, groups, {
        "joints": gait.JOINTS, "lag": 4, "ducks": DUCKS_ON_SKATES, "stance": world.stance_height,
        "home": [home_joint_positions()[name] for name in gait.JOINTS], "limits": world.joint_limits[:, :14].T.tolist(),
        "gait": asdict(gait.GaitCfg()), "racer": asdict(racer.RacerCfg()), "track": asdict(track.Oval())})


SKILLS = {"swing": export_swing, "bicycle": export_bicycle, "skateboard": export_skateboard, "skating": export_skating}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("skills", nargs="*", default=list(SKILLS))
    for name in parser.parse_args().skills:
        SKILLS[name]()


if __name__ == "__main__":
    main()
