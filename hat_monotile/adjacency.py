"""Tile adjacency graph from shared edges."""
from __future__ import annotations
from collections import defaultdict
import numpy as np
from hat_monotile.tiling import Tile

def build_adjacency(tiles, tolerance=1e-6):
    """Build adjacency graph: tiles sharing 2+ vertices are neighbors.
    Uses spatial hashing on rounded vertex coordinates."""
    vertex_to_tiles = defaultdict(set)
    grid_size = tolerance * 10

    for tile in tiles:
        for v in tile.vertices:
            key = (round(v[0] / grid_size) * grid_size,
                   round(v[1] / grid_size) * grid_size)
            vertex_to_tiles[key].add(tile.id)

    shared_count = defaultdict(int)
    for tile_ids in vertex_to_tiles.values():
        ids = list(tile_ids)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                pair = (min(ids[i], ids[j]), max(ids[i], ids[j]))
                shared_count[pair] += 1

    adj = {t.id: set() for t in tiles}
    for (a, b), count in shared_count.items():
        if count >= 2:
            adj[a].add(b)
            adj[b].add(a)

    return adj
