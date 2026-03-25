"""Tests for the tiling engine (recursive substitution and tile extraction)."""

import numpy as np
import pytest

from hat_monotile.tiling import Tile, generate_tiling


def test_tile_dataclass():
    t = Tile(id=0, vertices=np.zeros((13, 2)), orientation=0.0,
             reflected=False, label="H", hierarchy_path=["H"], depth=1)
    assert t.id == 0


def test_generate_depth_0():
    tiles = generate_tiling(depth=0)
    assert len(tiles) > 0
    assert all(isinstance(t, Tile) for t in tiles)
    assert all(t.vertices.shape == (13, 2) for t in tiles)


def test_generate_depth_1():
    tiles_0 = generate_tiling(depth=0)
    tiles_1 = generate_tiling(depth=1)
    assert len(tiles_1) > len(tiles_0)


def test_tile_ids_unique():
    tiles = generate_tiling(depth=1)
    ids = [t.id for t in tiles]
    assert len(ids) == len(set(ids))


def test_tiles_have_labels():
    tiles = generate_tiling(depth=1)
    valid = {"H", "H1", "T", "P", "F"}
    for t in tiles:
        assert t.label in valid
