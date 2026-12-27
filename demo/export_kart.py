"""Write the go-kart race for the browser demo: physics for two ducks in karts, and how the kart looks.

    uv run --with fast-simplification python demo/export_kart.py

The scene is the one from src/mjlab_microduck/wonderduck/kart/simulate.py. The look comes from the print files
in hardware/wonderkart/print. Run export_shell.py for the duck itself.
"""

import json

import mujoco
import numpy as np
import trimesh

from export_physics import ASSETS, scene
from export_shell import reduce, write
from mjlab_microduck.wonderduck.kart import simulate
from mjlab_microduck.wonderduck.kart.pose import HOME, JOINTS, driving_pose
from mjlab_microduck.wonderduck.kart.track import LANE_GAP, track

COLOURS = {simulate.PAINTS[0]: "paint", simulate.PLATE: "plate", (.94, .92, .87, 1.): "white",
           (.96, .77, .09, 1.): "yellow", (.15, .16, .17, 1.): "rubber"}


def main():
    world = simulate.World([simulate.KartSetup(), simulate.KartSetup()], looks=False)
    (ASSETS / "race.xml").write_text(scene(world.model))
    settings = {
        "joints": JOINTS, "home": HOME.tolist(), "seated": driving_pose().tolist(),
        "seatHeight": simulate.SEAT_HEIGHT,
        "full": [kart.full for kart in world.karts],       # what the kart learns when its button is pressed
        "track": np.round(track().points, 5).tolist(), "laneGap": LANE_GAP,
    }
    (ASSETS / "race.json").write_text(json.dumps(settings) + "\n")

    groups, spec = {}, simulate.kart_spec(simulate.KartSetup(), simulate.PLATE, simulate.PAINTS[0])
    for body in spec.bodies:
        for geom in (g for g in body.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH):
            mesh = reduce(simulate.PRINTED_PARTS / f"{geom.meshname}.stl", .001)
            mesh.apply_transform(trimesh.transformations.translation_matrix(geom.pos)
                                 @ trimesh.transformations.quaternion_matrix(geom.quat))
            colour = COLOURS[min(COLOURS, key=lambda c: np.abs(np.array(c) - geom.rgba).sum())]
            groups.setdefault((body.name, colour), []).append(mesh)
    write("kart", groups)
    print(f"race.xml: {(ASSETS / 'race.xml').stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
