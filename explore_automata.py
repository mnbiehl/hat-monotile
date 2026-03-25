"""Systematic exploration of automata rules on hat tilings."""
import os
import sys
import colorsys
import time
from hat_monotile.tiling import generate_tiling
from hat_monotile.adjacency import build_adjacency
from hat_monotile.automata import (
    init_random, init_by_index, step,
    game_of_life_rule, majority_rule, make_cyclic_rule,
)
from hat_monotile.render import render_pillow

OUT = "automata_zoo"
W, H = 3840, 2160
STROKE_WIDTH = 1
BG = (15, 15, 30, 255)
STROKE = (10, 10, 20, 255)

def make_palette(n, saturation=0.75, value=0.9):
    colors = []
    for i in range(n):
        r, g, b = colorsys.hsv_to_rgb(i / n, saturation, value)
        colors.append((int(r*255), int(g*255), int(b*255), 255))
    return colors

def make_warm_palette(n):
    colors = []
    for i in range(n):
        t = i / n
        r, g, b = colorsys.hsv_to_rgb(t * 0.12, 0.6 + t*0.3, 0.95 - t*0.2)
        colors.append((int(r*255), int(g*255), int(b*255), 255))
    return colors

def make_cool_palette(n):
    colors = []
    for i in range(n):
        t = i / n
        r, g, b = colorsys.hsv_to_rgb(0.5 + t * 0.2, 0.5 + t*0.4, 0.9)
        colors.append((int(r*255), int(g*255), int(b*255), 255))
    return colors

def make_neon_palette(n):
    colors = []
    for i in range(n):
        t = i / n
        r, g, b = colorsys.hsv_to_rgb(t * 0.85, 0.9, 1.0)
        colors.append((int(r*255), int(g*255), int(b*255), 255))
    return colors

def render_state(tiles, state, palette, filename):
    colored = [(t.vertices, palette[state[t.id] % len(palette)], STROKE) for t in tiles]
    render_pillow(colored, filename, width=W, height=H, background=BG, stroke_width=STROKE_WIDTH)

print("Generating tiling at depth 3...")
t0 = time.time()
tiles = generate_tiling(depth=3)
print(f"  {len(tiles)} tiles in {time.time()-t0:.1f}s")

print("Building adjacency graph...")
t0 = time.time()
adj = build_adjacency(tiles)
avg_neighbors = sum(len(n) for n in adj.values()) / len(adj)
print(f"  Done in {time.time()-t0:.1f}s (avg {avg_neighbors:.1f} neighbors/tile)")

experiments = [
    # (name, rule_factory, n_states, init_method, steps_to_capture, palette_factory)
    
    # Cyclic automata - different state counts
    ("cyclic_3s_rainbow",    lambda ns: make_cyclic_rule(ns), 3,  "random", [0, 5, 15, 30, 50],    make_palette),
    ("cyclic_4s_rainbow",    lambda ns: make_cyclic_rule(ns), 4,  "random", [0, 5, 15, 30, 50],    make_palette),
    ("cyclic_5s_rainbow",    lambda ns: make_cyclic_rule(ns), 5,  "random", [0, 10, 25, 50, 80],   make_palette),
    ("cyclic_6s_rainbow",    lambda ns: make_cyclic_rule(ns), 6,  "random", [0, 10, 25, 50, 80],   make_palette),
    ("cyclic_8s_rainbow",    lambda ns: make_cyclic_rule(ns), 8,  "random", [0, 10, 30, 60, 100],  make_palette),
    ("cyclic_12s_rainbow",   lambda ns: make_cyclic_rule(ns), 12, "random", [0, 15, 40, 80, 120],  make_palette),
    ("cyclic_16s_rainbow",   lambda ns: make_cyclic_rule(ns), 16, "random", [0, 20, 50, 100, 150], make_palette),
    
    # Cyclic with different palettes
    ("cyclic_6s_neon",       lambda ns: make_cyclic_rule(ns), 6,  "random", [0, 10, 25, 50, 80],  make_neon_palette),
    ("cyclic_8s_warm",       lambda ns: make_cyclic_rule(ns), 8,  "random", [0, 10, 30, 60, 100], make_warm_palette),
    ("cyclic_8s_cool",       lambda ns: make_cyclic_rule(ns), 8,  "random", [0, 10, 30, 60, 100], make_cool_palette),
    
    # Cyclic with index init (structured starting pattern)
    ("cyclic_5s_index",      lambda ns: make_cyclic_rule(ns), 5,  "index",  [0, 10, 25, 50, 80],  make_palette),
    ("cyclic_8s_index",      lambda ns: make_cyclic_rule(ns), 8,  "index",  [0, 10, 30, 60, 100], make_palette),
    
    # Game of Life
    ("gol_2s",               lambda ns: game_of_life_rule,    2,  "random", [0, 3, 8, 15, 30],    make_palette),
    ("gol_2s_index",         lambda ns: game_of_life_rule,    2,  "index",  [0, 3, 8, 15, 30],    make_palette),
    
    # Majority rule
    ("majority_2s",          lambda ns: majority_rule,        2,  "random", [0, 2, 5, 10, 20],    make_palette),
    ("majority_3s",          lambda ns: majority_rule,        3,  "random", [0, 2, 5, 10, 20],    make_palette),
    ("majority_4s",          lambda ns: majority_rule,        4,  "random", [0, 2, 5, 10, 20],    make_palette),
    ("majority_5s",          lambda ns: majority_rule,        5,  "random", [0, 2, 5, 10, 20],    make_palette),
    ("majority_3s_index",    lambda ns: majority_rule,        3,  "index",  [0, 2, 5, 10, 20],    make_palette),
]

total = sum(len(e[4]) for e in experiments)
print(f"\nRunning {len(experiments)} experiments, {total} images total...\n")

count = 0
for name, rule_factory, n_states, init_method, capture_steps, palette_fn in experiments:
    print(f"  {name} ({n_states} states, {init_method} init, capture at {capture_steps})...")
    
    rule = rule_factory(n_states)
    palette = palette_fn(n_states)
    
    if init_method == "random":
        state = init_random(len(tiles), n_states=n_states, seed=42)
    else:
        state = init_by_index(len(tiles), n_states=n_states)
    
    max_step = max(capture_steps)
    for s in range(max_step + 1):
        if s in capture_steps:
            fname = os.path.join(OUT, f"{name}_step{s:04d}.png")
            render_state(tiles, state, palette, fname)
            count += 1
            print(f"    step {s} -> {fname} ({count}/{total})")
        state = step(state, adj, rule)

print(f"\nDone! Generated {count} images in {OUT}/")
