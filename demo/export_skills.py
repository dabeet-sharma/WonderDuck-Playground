"""Write the skills that have a scene of their own: something to ride on, jump over or get under.

    uv run --with fast-simplification python demo/export_skills.py [swing bicycle ...]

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

from export_physics import ASSETS, POLICIES, scene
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
        elif model.geom_type[g] == kinds.mjGEOM_SPHERE:
            mesh = trimesh.creation.icosphere(subdivisions=4, radius=size[0])
        else:
            raise ValueError(f"{geom.name}: no drawing for this shape")
        mesh.apply_transform(translation_matrix(model.geom_pos[g]) @ quaternion_matrix(model.geom_quat[g]))
        body = model.body(model.geom_bodyid[g]).name.removeprefix(strip)
        groups.setdefault((body, colour(model.geom_rgba[g])), []).append(trimesh.graph.smooth_shade(mesh, angle=.7))
    return groups


def save(name, model, data, groups, settings, home=None):
    (ASSETS / f"{name}.xml").write_text(scene(model, home))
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


def box(low, high):
    """A box between two corners, for drawing."""
    low, high = np.array(low, float), np.array(high, float)
    mesh = trimesh.creation.box(high - low)
    mesh.apply_translation((low + high) / 2)
    return trimesh.graph.smooth_shade(mesh, angle=.7)


def post(x, y, height, radius=.008):
    mesh = trimesh.creation.cylinder(radius, height, sections=24)
    mesh.apply_translation([x, y, height / 2])
    return trimesh.graph.smooth_shade(mesh, angle=.7)


def scenery(model, chosen):
    """Shapes that only stand there: every box, bar and ball of the bodies named in ``chosen``."""
    plane = mujoco.mjtGeom.mjGEOM_PLANE
    return shapes(model, lambda geom, body, g: body in chosen and model.geom_type[g] != plane
                  and model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH)


def duck_scene(name, model, groups, settings, home=None):
    """A scene that demo/src/duck.js runs: the duck is the first thing in it."""
    home = model.key_qpos[model.key("home").id].copy() if home is None else home
    data = mujoco.MjData(model)
    data.qpos[:] = home
    save(name, model, data, groups, settings, home)


def export_jump_rope():
    from mjlab_microduck.wonderduck.jumprope import evaluate, rope, task
    model = evaluate.prepare(evaluate.POLICY).model
    joint = model.joint(rope.JOINT)
    duck_scene("jump-rope", model, scenery(model, ("world", rope.ROPE)), {
        "ropeQ": int(joint.qposadr[0]), "ropeV": int(joint.dofadr[0]), "park": rope.PARK, "speedUp": rope.SPEED_UP,
        "turns": 1.5, "settle": task.SETTLE, "look": task.LOOK, "placeScale": task.PLACE_SCALE,
        "speedScale": task.SPEED_SCALE, "radius": rope.RADIUS, "axisHeight": rope.AXIS_HEIGHT})


def export_limbo():
    from mjlab_microduck.wonderduck.limbo import evaluate, task
    model = evaluate.load(evaluate.POLICY).model
    bar = model.geom("limbo_bar").id
    # The test pairs the bar with every part, covers included. Here it meets the parts that touch the floor too.
    model.geom_contype[bar], model.geom_conaffinity[bar] = 1, 0
    model.body_pos[model.body("limbo_bar").id] = evaluate.START, 0., .2 + evaluate.BAR_RADIUS
    groups = scenery(model, ("limbo_bar",))
    groups[("world", "blue")] = [post(evaluate.START, y, .36) for y in (-.26, .26)]
    duck_scene("limbo", model, groups, {
        "start": evaluate.START, "behind": evaluate.BEHIND, "ahead": evaluate.AHEAD, "past": evaluate.PAST,
        "margin": evaluate.MARGIN, "radius": evaluate.BAR_RADIUS, "hold": evaluate.HOLD, "settle": evaluate.SETTLE,
        "tall": task.TALL, "rate": task.RATE, "speed": task.TOP_SPEED, "scale": task.LOW_SCALE,
        "heights": list(evaluate.HEIGHTS)})


def replay(policy, customize, profile=None):
    """The replay simulator with a changed scene."""
    from mjlab_microduck.wonderduck.infer_velocity import VelocitySimulation, parse_args
    args = parse_args(["velocity", str(policy), *(["--collision-profile", profile] if profile else [])], replay=True)
    args.customize_scene = customize
    return VelocitySimulation(args).model


def export_long_jump():
    from mjlab_microduck.wonderduck.longjump import evaluate, task
    from mjlab_microduck.wonderduck.running.fastsim import lighten
    depth, run_up, first = evaluate.DEPTH, evaluate.RUN_UP, .10

    def raised(spec):
        """The test's trench, with the floor as its bottom and the far side on a body, so that it can be moved."""
        lighten(spec)
        friction, slab = spec.geom("ground").friction, mujoco.mjtGeom.mjGEOM_BOX
        spec.worldbody.add_geom(name="near_side", type=slab, pos=[(run_up - 2.) / 2, 0, depth / 2],
                                size=[(run_up + 2.) / 2, 1.5, depth / 2], friction=friction, rgba=[.45, .29, .17, 1])
        far = spec.worldbody.add_body(name="far_side", pos=[run_up + first, 0, 0])
        far.add_geom(name="far_side", type=slab, pos=[3., 0, depth / 2], size=[3., 1.5, depth / 2], friction=friction,
                     rgba=[.45, .29, .17, 1])

    model = replay(evaluate.POLICY, raised)
    home = model.key_qpos[model.key("home").id].copy()
    home[2] += depth
    duck_scene("long-jump", model, scenery(model, ("world", "far_side")), {
        "depth": depth, "runUp": run_up, "first": first, "margin": evaluate.MARGIN, "lead": evaluate.LEAD,
        "speed": task.SPEED, "stop": task.STOP, "takeover": task.TAKEOVER, "skill": task.SKILL, "ahead": task.AHEAD,
        "behind": task.BEHIND, "widthScale": task.WIDTH_SCALE, "bestStart": task.BEST_START,
        "halfStep": task.HALF_STEP}, home)


def export_pogo():
    from mjlab_microduck.wonderduck.pogo import evaluate, stick
    model = evaluate.load(evaluate.POLICY).model
    spring = model.joint(stick.JOINT)
    duck_scene("pogo-stick", model, scenery(model, (stick.FRAME, stick.ROD)), {
        "springQ": int(spring.qposadr[0]), "tip": stick.TIP, "upright": evaluate.UPRIGHT, "patience": evaluate.PATIENCE})


def export_basketball():
    from mjlab_microduck.wonderduck.ball_dismount.scene import add_ball
    from mjlab_microduck.wonderduck.ball_dismount.task import SKILL
    from mjlab_microduck.wonderduck.running.fastsim import lighten
    from mjlab_microduck.wonderduck.tasks import basketball_terms as terms
    from mjlab_microduck.wonderduck.tasks.wonderduck_basketball_env_cfg import ROOT_HEIGHT
    policy = POLICIES / "basketball/down.onnx"  # The balance policy has a memory, which the replay simulator cannot load.

    def on_ball(spec):
        lighten(spec)
        add_ball(spec)
        key = spec.key("home")
        pose = list(key.qpos)
        pose[2] = 2 * terms.BALL_RADIUS + ROOT_HEIGHT + .001
        key.qpos, key.qvel = pose, []

    model = replay(policy, on_ball, "ground")
    duck_scene("basketball", model, scenery(model, ("ball",)), {"radius": terms.BALL_RADIUS, "down": SKILL})


def export_stairs():
    from mjlab_microduck.wonderduck.tasks.stair_terrain import Staircase, add_columns
    stairs, start, landing, half = Staircase(.03, .12, 8), -1.2, 1.2, .6

    def build(spec):
        for geom in list(spec.worldbody.geoms):
            if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:
                spec.delete(geom)
        for index, geom in enumerate(add_columns(spec.worldbody, stairs, start, stairs.top_x + landing, half)):
            geom.name = f"stair_{index}"
            geom.solref, geom.solimp = [.04, 1.], [.85, .95, .001, .5, 2.]  # As soft as the training terrain.

    model = replay(POLICIES / "stairs/policy.onnx", build, "ground")
    groups = {("world", "grey" if index % 2 else "white"): [] for index in range(2)}
    for index, (low, high, top) in enumerate(stairs.columns(start, stairs.top_x + landing)):
        groups[("world", "grey" if index % 2 else "white")].append(box([low, -half, -.05], [high, half, top]))
    duck_scene("stairs", model, groups, {
        "start": start, "half": half, "firstRiser": stairs.first_riser, "tread": stairs.tread_depth,
        "rise": stairs.step_height, "steps": stairs.num_steps, "end": stairs.top_x + landing})


def export_beam():
    from mjlab_microduck.wonderduck.beam import evaluate, task
    width = .05
    model = replay(evaluate.POLICY, lambda spec: task.add_beam(spec, width=width, length=evaluate.LENGTH, start=-evaluate.BEHIND))
    home = model.key_qpos[model.key("home").id].copy()
    home[2] += task.HEIGHT + .002
    home[7:21] = task.stance(home[7:21], width)[0]
    duck_scene("balance-beam", model, scenery(model, ("world",)), {
        "width": width, "height": task.HEIGHT, "finish": evaluate.FINISH, "speed": .15, "sideGain": task.SIDE_GAIN,
        "turnGain": task.TURN_GAIN}, home)


SKILLS = {"swing": export_swing, "bicycle": export_bicycle, "skateboard": export_skateboard, "skating": export_skating,
          "jump-rope": export_jump_rope, "balance-beam": export_beam, "limbo": export_limbo, "long-jump": export_long_jump, "pogo-stick": export_pogo,
          "basketball": export_basketball, "stairs": export_stairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("skills", nargs="*", default=list(SKILLS))
    for name in parser.parse_args().skills:
        SKILLS[name]()


if __name__ == "__main__":
    main()
