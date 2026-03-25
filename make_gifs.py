"""Generate full-frame GIFs for all automata experiments."""
import os
import subprocess
import colorsys
import time
from hat_monotile.tiling import generate_tiling
from hat_monotile.adjacency import build_adjacency
from hat_monotile.automata import (
    init_random, init_by_index, step,
    game_of_life_rule, majority_rule, make_cyclic_rule,
)
from hat_monotile.render import render_pillow

FRAMES_DIR = "automata_gifs_frames"
GIFS_DIR = "automata_gifs"
W, H = 1920, 1080  # 1080p for GIFs (4K GIFs would be enormous)
STROKE_WIDTH = 1
BG = (15, 15, 30, 255)
STROKE = (10, 10, 20, 255)
FPS = 10

def make_palette(n, saturation=0.75, value=0.9):
    return [
        tuple(int(c * 255) for c in colorsys.hsv_to_rgb(i / n, saturation, value)) + (255,)
        for i in range(n)
    ]

def make_warm_palette(n):
    return [
        tuple(int(c * 255) for c in colorsys.hsv_to_rgb((i/n) * 0.12, 0.6 + (i/n)*0.3, 0.95 - (i/n)*0.2)) + (255,)
        for i in range(n)
    ]

def make_cool_palette(n):
    return [
        tuple(int(c * 255) for c in colorsys.hsv_to_rgb(0.5 + (i/n) * 0.2, 0.5 + (i/n)*0.4, 0.9)) + (255,)
        for i in range(n)
    ]

def make_neon_palette(n):
    return [
        tuple(int(c * 255) for c in colorsys.hsv_to_rgb((i/n) * 0.85, 0.9, 1.0)) + (255,)
        for i in range(n)
    ]

def render_state(tiles, state, palette, filename):
    colored = [(t.vertices, palette[state[t.id] % len(palette)], STROKE) for t in tiles]
    render_pillow(colored, filename, width=W, height=H, background=BG, stroke_width=STROKE_WIDTH)

def make_gif(frame_dir, output_path, fps=FPS):
    """Use ffmpeg to assemble frames into a GIF via palettegen for quality."""
    palette_path = os.path.join(frame_dir, "palette.png")
    # Generate optimal palette
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps),
        "-i", os.path.join(frame_dir, "frame_%04d.png"),
        "-vf", "palettegen=stats_mode=diff",
        palette_path
    ], capture_output=True)
    # Render GIF with palette
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps),
        "-i", os.path.join(frame_dir, "frame_%04d.png"),
        "-i", palette_path,
        "-lavfi", "paletteuse=dither=bayer:bayer_scale=3",
        output_path
    ], capture_output=True)
    os.remove(palette_path)


print("Generating tiling at depth 3...")
tiles = generate_tiling(depth=3)
print(f"  {len(tiles)} tiles")

print("Building adjacency graph...")
adj = build_adjacency(tiles)
print(f"  avg {sum(len(n) for n in adj.values()) / len(adj):.1f} neighbors/tile")

experiments = [
    # (name, rule_factory, n_states, init_method, total_steps, palette_factory)
    ("cyclic_3s_rainbow",    lambda ns: make_cyclic_rule(ns), 3,  "random", 60,  make_palette),
    ("cyclic_4s_rainbow",    lambda ns: make_cyclic_rule(ns), 4,  "random", 60,  make_palette),
    ("cyclic_5s_rainbow",    lambda ns: make_cyclic_rule(ns), 5,  "random", 100, make_palette),
    ("cyclic_6s_rainbow",    lambda ns: make_cyclic_rule(ns), 6,  "random", 100, make_palette),
    ("cyclic_8s_rainbow",    lambda ns: make_cyclic_rule(ns), 8,  "random", 120, make_palette),
    ("cyclic_12s_rainbow",   lambda ns: make_cyclic_rule(ns), 12, "random", 150, make_palette),
    ("cyclic_16s_rainbow",   lambda ns: make_cyclic_rule(ns), 16, "random", 180, make_palette),
    ("cyclic_6s_neon",       lambda ns: make_cyclic_rule(ns), 6,  "random", 100, make_neon_palette),
    ("cyclic_8s_warm",       lambda ns: make_cyclic_rule(ns), 8,  "random", 120, make_warm_palette),
    ("cyclic_8s_cool",       lambda ns: make_cyclic_rule(ns), 8,  "random", 120, make_cool_palette),
    ("cyclic_5s_index",      lambda ns: make_cyclic_rule(ns), 5,  "index",  100, make_palette),
    ("cyclic_8s_index",      lambda ns: make_cyclic_rule(ns), 8,  "index",  120, make_palette),
    ("gol_2s",               lambda ns: game_of_life_rule,    2,  "random", 40,  make_palette),
    ("gol_2s_index",         lambda ns: game_of_life_rule,    2,  "index",  40,  make_palette),
    ("majority_2s",          lambda ns: majority_rule,        2,  "random", 25,  make_palette),
    ("majority_3s",          lambda ns: majority_rule,        3,  "random", 25,  make_palette),
    ("majority_4s",          lambda ns: majority_rule,        4,  "random", 25,  make_palette),
    ("majority_5s",          lambda ns: majority_rule,        5,  "random", 25,  make_palette),
    ("majority_3s_index",    lambda ns: majority_rule,        3,  "index",  25,  make_palette),
]

os.makedirs(GIFS_DIR, exist_ok=True)
total_frames = sum(e[4] for e in experiments)
print(f"\n{len(experiments)} experiments, {total_frames} total frames to render\n")

frame_count = 0
for name, rule_factory, n_states, init_method, total_steps, palette_fn in experiments:
    t0 = time.time()
    print(f"  {name} ({n_states} states, {total_steps} steps)...", end=" ", flush=True)

    frame_dir = os.path.join(FRAMES_DIR, name)
    os.makedirs(frame_dir, exist_ok=True)

    rule = rule_factory(n_states)
    palette = palette_fn(n_states)

    if init_method == "random":
        state = init_random(len(tiles), n_states=n_states, seed=42)
    else:
        state = init_by_index(len(tiles), n_states=n_states)

    for s in range(total_steps):
        fname = os.path.join(frame_dir, f"frame_{s:04d}.png")
        render_state(tiles, state, palette, fname)
        state = step(state, adj, rule)
        frame_count += 1

    # Assemble GIF
    gif_path = os.path.join(GIFS_DIR, f"{name}.gif")
    make_gif(frame_dir, gif_path)
    elapsed = time.time() - t0
    gif_size = os.path.getsize(gif_path) / (1024 * 1024)
    print(f"{elapsed:.0f}s, {gif_size:.1f}MB")

print(f"\nDone! {frame_count} frames rendered, {len(experiments)} GIFs in {GIFS_DIR}/")
