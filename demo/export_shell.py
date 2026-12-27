"""Shrink Hiwonder's detailed WonderDuck shell to something a browser can download.

    uv run --with fast-simplification python demo/export_shell.py

Reads the visual meshes of robot.xml, reduces them, and merges them per body and
colour into shell.json (an index) and shell.bin (positions, normals, triangles).
The result is an adaptation of Hiwonder's model, under CC BY-NC-SA 4.0.
"""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import fast_simplification
import numpy as np
import trimesh

from mjlab_microduck.wonderduck.robot.resources import ROBOT_DIRECTORY

ASSETS = Path(__file__).parent / "assets"
TRIANGLES_PER_MM = 14.      # of a part's size, so small screws get few and the head many
COARSE = .8                 # mm; grid for circuit boards that cannot be reduced smoothly
SHARP = np.radians(38.)     # edges sharper than this stay sharp
UNIT = 1e-5                 # metres per step of the stored positions


def reduce(path, scale=1.):
    mesh = trimesh.load(path, force="mesh", process=False)
    mesh.apply_scale(scale)
    mesh.merge_vertices(merge_norm=True, merge_tex=True)
    size = 1000. * np.linalg.norm(mesh.extents)
    target = int(size * TRIANGLES_PER_MM)
    points, faces = np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces)
    if len(faces) > target:
        points, faces = fast_simplification.simplify(points * 1000., faces, target_count=target, agg=7)
        if len(faces) > 4 * target:
            points, back = np.unique(np.round(points / COARSE), axis=0, return_inverse=True)
            points, faces = points * COARSE, back.reshape(-1)[faces]
            faces = np.unique(faces[(faces != np.roll(faces, 1, axis=1)).all(axis=1)], axis=0)
        points = points / 1000.
    mesh = trimesh.Trimesh(points, faces, process=False)
    mesh.update_faces(mesh.nondegenerate_faces())
    return trimesh.graph.smooth_shade(mesh, angle=SHARP)


def write(name, groups):
    """`groups` maps (body, colour) to meshes in the body's frame."""
    index, blob = [], b""
    size = max(np.abs(mesh.vertices).max() for meshes in groups.values() for mesh in meshes)
    unit = max(UNIT, size / 32767)
    for (body, colour), meshes in groups.items():
        mesh = trimesh.util.concatenate(meshes)
        position = np.round(mesh.vertices / unit).astype("<i2")
        normal = np.round(mesh.vertex_normals * 127).astype("i1")
        triangles = mesh.faces.astype("<u2")
        if len(position) > 65535:
            raise ValueError(f"{body} is too large for 16 bits")
        index.append({"body": body, "colour": colour, "vertices": len(position), "triangles": len(triangles)})
        for part in (position, triangles, normal):
            blob += part.tobytes()
        blob += bytes(-len(blob) % 2)
    (ASSETS / f"{name}.json").write_text(json.dumps({"unit": unit, "parts": index}, indent=1) + "\n")
    (ASSETS / f"{name}.bin").write_bytes(blob)
    print(f"{name}: {sum(item['triangles'] for item in index)} triangles, {len(blob) / 1e6:.2f} MB")


def main():
    root = ET.parse(ROBOT_DIRECTORY / "mujoco/robot.xml").getroot()
    files = {mesh.get("name"): mesh.get("file") for mesh in root.iter("mesh")}
    colours = {item.get("name"): item.get("rgba") for item in root.iter("material")}
    groups = {}
    for body in root.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("name", "").startswith("visual_"):
                if geom.get("pos") != "0 0 0" or geom.get("quat") != "1 0 0 0":
                    raise ValueError("Expected visual meshes in the body frame")
                key = body.get("name"), geom.get("material").removeprefix("display_body_")
                groups.setdefault(key, []).append(reduce(ROBOT_DIRECTORY / "meshes" / files[geom.get("mesh")]))
    write("shell", groups)


if __name__ == "__main__":
    main()
