import numpy as np
from hat_monotile.tiling import generate_tiling
from hat_monotile.adjacency import build_adjacency
from hat_monotile.automata import (
    init_random, step, game_of_life_rule, majority_rule, make_cyclic_rule,
)

def test_init_random():
    state = init_random(100, n_states=2, seed=42)
    assert len(state) == 100
    assert set(state).issubset({0, 1})

def test_step_produces_new_state():
    tiles = generate_tiling(depth=1)
    adj = build_adjacency(tiles)
    state = init_random(len(tiles), n_states=2, seed=42)
    new_state = step(state, adj, game_of_life_rule)
    assert len(new_state) == len(state)

def test_game_of_life_rule():
    assert game_of_life_rule(0, [1, 1, 1, 0, 0]) == 1
    assert game_of_life_rule(1, [1, 1, 0, 0, 0]) == 1
    assert game_of_life_rule(1, [0, 0, 0, 0, 0]) == 0

def test_majority_rule():
    assert majority_rule(0, [1, 1, 1, 0, 0]) == 1
    assert majority_rule(1, [0, 0, 0, 1, 1]) == 0

def test_cyclic_rule():
    rule = make_cyclic_rule(n_states=3)
    assert rule(0, [1, 0, 0]) == 1
    assert rule(0, [0, 2, 2]) == 0
