from hat_monotile.tiling import generate_tiling
from hat_monotile.adjacency import build_adjacency

def test_adjacency_returns_dict():
    tiles = generate_tiling(depth=1)
    adj = build_adjacency(tiles)
    assert isinstance(adj, dict)
    assert len(adj) == len(tiles)

def test_adjacency_is_symmetric():
    tiles = generate_tiling(depth=1)
    adj = build_adjacency(tiles)
    for tile_id, neighbors in adj.items():
        for n in neighbors:
            assert tile_id in adj[n]

def test_adjacency_has_neighbors():
    tiles = generate_tiling(depth=2)
    adj = build_adjacency(tiles)
    neighbor_counts = [len(n) for n in adj.values()]
    avg = sum(neighbor_counts) / len(neighbor_counts)
    assert avg > 2
