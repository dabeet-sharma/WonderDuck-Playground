"""Write the simulation that the browser demo runs: one MuJoCo scene and two networks.

    uv run python demo/export_physics.py

The scene is the one used by the picked-up and soccer tests on the CPU, with
"ground" contacts, a ball and a goal. Collision meshes are replaced by their
convex hulls, which is the shape MuJoCo collides with anyway, so that the scene
is small enough to download.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import onnx
from onnx import numpy_helper

from mjlab_microduck.wonderduck.cpu_actuator import load_wonderduck_model
from mjlab_microduck.wonderduck.infer_velocity import load_session, parse_args, build_model
from mjlab_microduck.wonderduck.fitted_control import policy_calibration
from mjlab_microduck.wonderduck.picked_up.evaluate import DETECTOR
from mjlab_microduck.wonderduck.picked_up.tantrum import JOINTS
from mjlab_microduck.wonderduck.soccer import arena

ASSETS = Path(__file__).parent / "assets"
TEACHERS = arena.WALKING_POLICY.parent
LAYERS = ("mlp.0", "mlp.2", "mlp.4", "mlp.6")
INTEGRATORS = "Euler", "RK4", "implicit", "implicitfast"
MOTOR = ("kt", "R", "error_gain_ratio", "max_velocity", "friction_base", "friction_stribeck",
         "load_friction_motor", "load_friction_external", "load_friction_motor_stribeck",
         "load_friction_external_stribeck", "load_friction_motor_quad", "load_friction_external_quad",
         "dtheta_stribeck", "alpha", "friction_viscous")


def numbers(values):
    return " ".join(f"{float(value):.9g}" for value in np.ravel(values))


def hull(model, mesh):
    """Hull corners of a compiled mesh, in the mesh's own compiled frame."""
    start = model.mesh_graphadr[mesh]
    count = model.mesh_graph[start]
    corners = model.mesh_graph[start + 2 + count:start + 2 + 2 * count]
    return model.mesh_vert[model.mesh_vertadr[mesh] + corners]


def scene(model, home=None):
    """The compiled model as XML. It holds only what physics needs."""
    m = model
    name = lambda kind, index: mujoco.mj_id2name(m, kind, index)
    obj = mujoco.mjtObj
    out = ['<mujoco model="wonderduck_demo">',
           '<compiler angle="radian" autolimits="false" inertiafromgeom="false" fusestatic="false"/>',
           f'<option timestep="{m.opt.timestep:.9g}" integrator="{INTEGRATORS[m.opt.integrator]}"'
           f' cone="{mujoco.mjtCone(m.opt.cone).name[7:].lower()}" iterations="{m.opt.iterations}"'
           f' ls_iterations="{m.opt.ls_iterations}"/>', "<asset>"]
    hulls, mesh_of = {}, {}
    solid = [g for g in range(m.ngeom) if m.geom_contype[g] | m.geom_conaffinity[g]]
    for g in solid:
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            # The geom pose below is that of the compiled mesh, so bake it into the corners.
            turn = np.zeros(9)
            mujoco.mju_quat2Mat(turn, m.geom_quat[g])
            corners = hull(m, m.geom_dataid[g]) @ turn.reshape(3, 3).T + m.geom_pos[g]
            corners = numbers(corners)
            if corners not in hulls:  # two ducks share theirs
                hulls[corners] = name(obj.mjOBJ_GEOM, g)
                out.append(f'<mesh name="{hulls[corners]}" inertia="convex" vertex="{corners}"/>')
            mesh_of[g] = hulls[corners]
    out += ["</asset>", "<worldbody>"]

    def geoms(body):
        for g in (g for g in solid if m.geom_bodyid[g] == body):
            title, kind = name(obj.mjOBJ_GEOM, g), mujoco.mjtGeom(m.geom_type[g])
            text = (f'<geom name="{title}" contype="{m.geom_contype[g]}" conaffinity="{m.geom_conaffinity[g]}"'
                    f' condim="{m.geom_condim[g]}" priority="{m.geom_priority[g]}"'
                    f' friction="{numbers(m.geom_friction[g])}" solref="{numbers(m.geom_solref[g])}"'
                    f' solimp="{numbers(m.geom_solimp[g])}" solmix="{m.geom_solmix[g]:.9g}"'
                    f' margin="{m.geom_margin[g]:.9g}" gap="{m.geom_gap[g]:.9g}"')
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                out.append(text + f' type="mesh" mesh="{mesh_of[g]}"/>')
            else:
                out.append(text + f' type="{kind.name[7:].lower()}" size="{numbers(m.geom_size[g])}"'
                           f' pos="{numbers(m.geom_pos[g])}" quat="{numbers(m.geom_quat[g])}"/>')

    def body(index):
        out.append(f'<body name="{name(obj.mjOBJ_BODY, index)}" pos="{numbers(m.body_pos[index])}"'
                   f' quat="{numbers(m.body_quat[index])}">')
        if m.body_mass[index] > 0:
            out.append(f'<inertial mass="{m.body_mass[index]:.9g}" pos="{numbers(m.body_ipos[index])}"'
                       f' quat="{numbers(m.body_iquat[index])}" diaginertia="{numbers(m.body_inertia[index])}"/>')
        for j in range(m.body_jntadr[index], m.body_jntadr[index] + m.body_jntnum[index]):
            title = name(obj.mjOBJ_JOINT, j)
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                out.append(f'<freejoint name="{title}"/>')
                continue
            dof = m.jnt_dofadr[j]
            out.append(f'<joint name="{title}" type="hinge" axis="{numbers(m.jnt_axis[j])}"'
                       f' pos="{numbers(m.jnt_pos[j])}" limited="{str(bool(m.jnt_limited[j])).lower()}"'
                       f' range="{numbers(m.jnt_range[j])}" stiffness="{m.jnt_stiffness[j]:.9g}"'
                       f' springref="{m.qpos_spring[m.jnt_qposadr[j]]:.9g}" damping="{m.dof_damping[dof]:.9g}"'
                       f' frictionloss="{m.dof_frictionloss[dof]:.9g}"'
                       f' armature="{m.dof_armature[dof]:.9g}" solreflimit="{numbers(m.jnt_solref[j])}"'
                       f' solimplimit="{numbers(m.jnt_solimp[j])}" solreffriction="{numbers(m.dof_solref[dof])}"'
                       f' solimpfriction="{numbers(m.dof_solimp[dof])}"/>')
        geoms(index)
        for site in (w for w in m.wrap_objid if m.site_bodyid[w] == index):
            out.append(f'<site name="{name(obj.mjOBJ_SITE, site)}" pos="{numbers(m.site_pos[site])}"/>')
        for child in range(1, m.nbody):
            if child != index and m.body_parentid[child] == index:
                body(child)
        out.append("</body>")

    geoms(0)
    for index in range(1, m.nbody):
        if m.body_parentid[index] == 0:
            body(index)
    out += ["</worldbody>", "<contact>"]
    for pair in m.exclude_signature:
        one, two = (name(obj.mjOBJ_BODY, int(body)) for body in (pair >> 16, pair & 0xffff))
        out.append(f'<exclude body1="{one}" body2="{two}"/>')
    out += ["</contact>", "<tendon>"]
    for t in range(m.ntendon):  # straps from site to site
        ends = m.wrap_objid[m.tendon_adr[t]:m.tendon_adr[t] + m.tendon_num[t]]
        out += [f'<spatial limited="true" range="{numbers(m.tendon_range[t])}"'
                f' solreflimit="{numbers(m.tendon_solref_lim[t])}" solimplimit="{numbers(m.tendon_solimp_lim[t])}">',
                *(f'<site site="{name(obj.mjOBJ_SITE, end)}"/>' for end in ends), "</spatial>"]
    out += ["</tendon>", "<actuator>"]
    for a in range(m.nu):
        limited = str(bool(m.actuator_forcelimited[a])).lower()
        out.append(f'<motor name="{name(obj.mjOBJ_ACTUATOR, a)}" joint="{name(obj.mjOBJ_JOINT, m.actuator_trnid[a, 0])}"'
                   f' forcelimited="{limited}" forcerange="{numbers(m.actuator_forcerange[a])}"/>')
    out.append("</actuator>")
    if home is not None:
        out.append(f'<keyframe><key name="home" qpos="{numbers(home)}"/></keyframe>')
    return "\n".join([*out, "</mujoco>"])


def network(path):
    values = {item.name: numpy_helper.to_array(item) for item in onnx.load(path).graph.initializer}
    parts = [values["obs_normalizer._mean"], values["onnx::Div_24"]]
    for layer in LAYERS:
        parts += [values[f"{layer}.weight"], values[f"{layer}.bias"]]
    return parts


def main():
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    ASSETS.mkdir(exist_ok=True)
    args = parse_args(["--standing", str(TEACHERS / "standing.onnx")])
    calibration = policy_calibration(TEACHERS / "standing.onnx")
    args.collision_profile, args.kp_fw = "ground", calibration["firmware"]["kp"]
    args.customize_scene = arena.add_pitch
    model, _, controller = build_model(args, calibration, None)
    names = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
    if tuple(names) != JOINTS:
        raise ValueError("The browser code expects the policy's joint order")
    home = model.key_qpos[model.key("home").id].copy()
    ball = model.joint("ball_free").qposadr[0]
    home[ball:ball + 7] = (.8, 0., arena.BALL_RADIUS, 1., 0., 0., 0.)  # clear of the duck
    (ASSETS / "scene.xml").write_text(scene(model, home))

    motor = load_wonderduck_model(args.kp_fw, args.vin, None)
    settings = {
        "motor": {key: getattr(motor, key, getattr(motor.actuator.model, key)).value for key in MOTOR}
        | {"kp": motor.actuator.kp, "vin": motor.actuator.vin, "error_gain": motor.actuator.error_gain,
           "deadband": motor.deadband_rad.value},
        "home": model.key_ctrl[model.key("home").id].tolist(),
        "joints": names,
        "networks": ["stand", "walk"],
        "layers": [61, 512, 256, 128, 14],
        "detector": json.loads(DETECTOR.read_text())["modes"],
    }
    (ASSETS / "robot.json").write_text(json.dumps(settings, indent=1) + "\n")
    with (ASSETS / "networks.bin").open("wb") as target:
        for file in ("standing.onnx", "walking.onnx"):
            load_session(TEACHERS / file)
            for part in network(TEACHERS / file):
                target.write(np.ascontiguousarray(part, "<f4").tobytes())
    for file in ("scene.xml", "robot.json", "networks.bin"):
        print(f"{file}: {(ASSETS / file).stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
