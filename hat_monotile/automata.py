"""Cellular automata rules on the tile adjacency graph."""
from __future__ import annotations
from typing import Callable
import numpy as np

AutomataRule = Callable[[int, list[int]], int]

def init_random(n_tiles, n_states=2, seed=None):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_states, size=n_tiles).tolist()

def init_by_index(n_tiles, n_states=2):
    return [i % n_states for i in range(n_tiles)]

def step(state, adjacency, rule):
    """Apply rule to all tiles simultaneously."""
    new_state = []
    for tile_id in range(len(state)):
        neighbors = adjacency.get(tile_id, set())
        neighbor_states = [state[n] for n in neighbors]
        new_state.append(rule(state[tile_id], neighbor_states))
    return new_state

def game_of_life_rule(current, neighbors):
    """Game of Life using absolute neighbor counts (tuned for ~6-8 neighbor grids)."""
    alive = sum(neighbors)
    if current == 0:
        return 1 if alive == 3 else 0
    else:
        return 1 if alive in (2, 3) else 0

def majority_rule(current, neighbors):
    """Tile adopts the most common state among neighbors."""
    if not neighbors:
        return current
    from collections import Counter
    counts = Counter(neighbors)
    return counts.most_common(1)[0][0]

def make_cyclic_rule(n_states=3):
    """Create a cyclic automaton rule with given number of states.
    Returns a 2-arg function compatible with step()."""
    def cyclic_rule(current, neighbors):
        next_state = (current + 1) % n_states
        if next_state in neighbors:
            return next_state
        return current
    return cyclic_rule
