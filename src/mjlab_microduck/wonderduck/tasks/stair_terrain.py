"""Straight staircases, shared by training terrain and CPU evaluation.

Local frame: +x climbs, the patch corner is (0, 0), and the lower floor is z=0.
Every tread is a solid column, so a foot can never slip underneath a step.
"""

from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeneratorCfg, TerrainGeometry, TerrainOutput

PATCH_SIZE = (3.8, 2.0)
SPAWN_X = .6          # patch corner to spawn origin
FIRST_RISER_X = .5    # spawn origin to the first riser
NUM_STEPS = 12
NUM_LEVELS = 10
STEP_HEIGHTS = tuple(.004 * (level + 1) for level in range(NUM_LEVELS))  # 4 to 40 mm
TREAD_DEPTHS = {"stairs_120mm": .12, "stairs_90mm": .09}
_BASE_DEPTH = .2


@dataclass(frozen=True)
class Staircase:
    """One straight flight followed by a landing."""

    step_height: float
    tread_depth: float
    num_steps: int = NUM_STEPS
    first_riser: float = FIRST_RISER_X

    @property
    def top_x(self):
        """Riser of the landing, relative to the spawn origin."""
        return self.first_riser + (self.num_steps - 1) * self.tread_depth

    @property
    def top_z(self):
        return self.num_steps * self.step_height

    def columns(self, start_x, end_x):
        """Yield (x0, x1, top_z) relative to the spawn origin, floor first."""
        edges = [start_x, *(self.first_riser + k * self.tread_depth for k in range(self.num_steps)), end_x]
        for index, (low, high) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            yield low, high, index * self.step_height


def add_columns(body, stairs, start_x, end_x, half_width, offset=(0., 0.)):
    """Add the columns of a staircase as box geoms and return them."""
    geoms = []
    for index, (low, high, top) in enumerate(stairs.columns(start_x, end_x)):
        shade = .45 + .12 * (index % 2)
        geoms.append(body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=((high - low) / 2, half_width, (top + _BASE_DEPTH) / 2),
            pos=(offset[0] + (low + high) / 2, offset[1], (top - _BASE_DEPTH) / 2),
            rgba=(shade, shade, shade + .05, 1.)))
    return geoms


@dataclass(kw_only=True)
class StraightStairsCfg(SubTerrainCfg):
    """A straight flight whose riser height is set by the terrain row.

    ``step_heights`` has one entry per row. The generator adds noise inside a
    row's difficulty band, so quantize it: rewards look heights up by row.
    """

    tread_depth: float
    step_heights: tuple[float, ...] = STEP_HEIGHTS
    num_steps: int = NUM_STEPS

    def function(self, difficulty, spec, rng):
        del rng
        row = min(int(difficulty * len(self.step_heights)), len(self.step_heights) - 1)
        stairs = Staircase(self.step_heights[row], self.tread_depth, self.num_steps)
        geoms = add_columns(spec.body("terrain"), stairs, -SPAWN_X, self.size[0] - SPAWN_X,
                            self.size[1] / 2, offset=(SPAWN_X, self.size[1] / 2))
        return TerrainOutput(origin=np.array([SPAWN_X, self.size[1] / 2, 0.]),
                             geometries=[TerrainGeometry(geom=geom) for geom in geoms])


def make_stair_terrain():
    """Rows are step heights; columns are tread depths plus flat ground."""
    terrains = {name: StraightStairsCfg(proportion=.425, tread_depth=depth)
                for name, depth in TREAD_DEPTHS.items()}
    # Keep plain walking alive: the robot has to reach the stairs first.
    terrains["flat"] = StraightStairsCfg(proportion=.15, tread_depth=.12, step_heights=(0.,) * NUM_LEVELS)
    return TerrainGeneratorCfg(size=PATCH_SIZE, border_width=2., curriculum=True, num_rows=NUM_LEVELS,
                               num_cols=len(terrains), sub_terrains=terrains, seed=0)
