"""Tiling engine: recursive substitution and hat tile extraction."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from hat_monotile.geometry import IDENTITY, HAT_OUTLINE, transform_pt, mul_transforms
from hat_monotile.metatiles import (
    H_INIT, T_INIT, P_INIT, F_INIT,
    construct_patch, construct_metatiles,
)


@dataclass
class Tile:
    id: int
    vertices: NDArray[np.float64]   # (13, 2)
    orientation: float               # rotation angle in radians
    reflected: bool
    label: str                       # H, H1, T, P, F
    hierarchy_path: list[str] = field(default_factory=list)
    depth: int = 0


def _extract_orientation(transform: NDArray) -> tuple[float, bool]:
    det = transform[0, 0] * transform[1, 1] - transform[0, 1] * transform[1, 0]
    reflected = bool(det < 0)
    if reflected:
        angle = np.arctan2(transform[1, 0], -transform[0, 0])
    else:
        angle = np.arctan2(transform[1, 0], transform[0, 0])
    return float(angle), reflected


def _walk_tree(metatile, transform: NDArray, tiles: list[Tile],
               hierarchy: list[str], depth: int) -> None:
    if hasattr(metatile, 'label'):
        # Leaf node — an individual hat tile
        vertices = np.array([
            transform_pt(transform, HAT_OUTLINE[i])
            for i in range(len(HAT_OUTLINE))
        ], dtype=np.float64)
        orientation, reflected = _extract_orientation(transform)
        tiles.append(Tile(
            id=len(tiles),
            vertices=vertices,
            orientation=orientation,
            reflected=reflected,
            label=metatile.label,
            hierarchy_path=list(hierarchy),
            depth=depth,
        ))
    else:
        mt_label = getattr(metatile, 'type_label', '?')
        child_hierarchy = hierarchy + [mt_label]
        for child in metatile.children:
            child_transform = mul_transforms(transform, child.transform)
            _walk_tree(child.geom, child_transform, tiles, child_hierarchy, depth)


def generate_tiling(depth: int = 4, seed: str = "H") -> list[Tile]:
    """Generate a hat monotile tiling at the given substitution depth.

    Args:
        depth: Number of substitution iterations (0 = seed tile only).
        seed:  Which metatile type to use as root: 'H', 'T', 'P', or 'F'.

    Returns:
        List of Tile objects representing individual hat tiles.
    """
    tiles_h, tiles_t, tiles_p, tiles_f = H_INIT, T_INIT, P_INIT, F_INIT
    for _ in range(depth):
        patch = construct_patch(tiles_h, tiles_t, tiles_p, tiles_f)
        tiles_h, tiles_t, tiles_p, tiles_f = construct_metatiles(patch)

    seed_map = {"H": tiles_h, "T": tiles_t, "P": tiles_p, "F": tiles_f}
    root = seed_map[seed]

    result: list[Tile] = []
    _walk_tree(root, IDENTITY.copy(), result, [], depth)
    return result
