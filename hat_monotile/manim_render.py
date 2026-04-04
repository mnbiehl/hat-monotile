"""Manim-based animated visualizations for hat monotile tilings.

Provides several Scene classes:
  - HatTilingScene: Tiles fade in with a wave effect
  - SubstitutionScene: Shows recursive substitution growing level by level
  - AutomataScene: Smooth cellular automata evolution on the tiling
  - TileGrowthScene: Tiles spiral outward from the center
"""

from __future__ import annotations

import colorsys
from typing import Callable

import numpy as np
from manim import (
    DOWN, ORIGIN, UP, RIGHT, LEFT,
    BLACK, WHITE, GREY_A, GREY_E,
    Scene, VGroup, Polygon, Text, FadeIn, FadeOut,
    Create, AnimationGroup, LaggedStart, Transform,
    ReplacementTransform, rate_functions, config,
    ManimColor, linear, smooth,
)

from hat_monotile.tiling import generate_tiling, Tile
from hat_monotile.coloring import (
    color_by_label, color_by_orientation, color_by_position,
    color_by_depth, color_by_reflected, LABEL_COLORS, RGBA,
)
from hat_monotile.adjacency import build_adjacency
from hat_monotile.automata import (
    init_random, init_by_index, step,
    game_of_life_rule, majority_rule, make_cyclic_rule,
)


def _rgba_to_manim(rgba: RGBA) -> ManimColor:
    """Convert an (R, G, B, A) 0-255 tuple to a Manim color."""
    return ManimColor((rgba[0] / 255, rgba[1] / 255, rgba[2] / 255, rgba[3] / 255))


def _tile_to_polygon(tile: Tile, scale: float, offset: np.ndarray,
                     fill_rgba: RGBA, stroke_width: float = 1.0) -> Polygon:
    """Convert a Tile to a Manim Polygon, applying viewport transform."""
    pts = [(v[0] * scale + offset[0], v[1] * scale + offset[1], 0)
           for v in tile.vertices]
    color = _rgba_to_manim(fill_rgba)
    poly = Polygon(
        *pts,
        fill_color=color,
        fill_opacity=fill_rgba[3] / 255,
        stroke_color=_rgba_to_manim((40, 40, 40, 255)),
        stroke_width=stroke_width,
    )
    return poly


def _compute_viewport(tiles: list[Tile], target_width: float = 12.0,
                      target_height: float = 7.0, padding: float = 0.05):
    """Compute scale and offset to fit tiles into Manim's coordinate system."""
    all_pts = np.vstack([t.vertices for t in tiles])
    min_xy = all_pts.min(axis=0)
    max_xy = all_pts.max(axis=0)
    span = max_xy - min_xy
    span = np.where(span == 0, 1, span)
    pad = span * padding
    min_xy -= pad
    span += 2 * pad
    scale = min(target_width / span[0], target_height / span[1])
    center = (min_xy + span / 2) * scale
    offset = np.array([-center[0], -center[1]])
    return scale, offset


def _build_tile_group(tiles: list[Tile], strategy: Callable[[Tile], RGBA],
                      stroke_width: float = 1.0) -> tuple[VGroup, float, np.ndarray]:
    """Build a VGroup of polygons from tiles with given coloring strategy."""
    scale, offset = _compute_viewport(tiles)
    polys = VGroup()
    for tile in tiles:
        fill = strategy(tile)
        poly = _tile_to_polygon(tile, scale, offset, fill, stroke_width)
        polys.add(poly)
    return polys, scale, offset


class HatTilingScene(Scene):
    """Tiles appear with a radial wave animation, then gently pulse.

    Configure via class attributes before constructing:
        depth (int): Substitution depth (default 3)
        seed (str): Starting metatile (default "H")
        color_strategy (str): One of label/orientation/position/depth/reflected
    """

    depth: int = 3
    seed: str = "H"
    color_strategy: str = "label"

    def construct(self):
        config.background_color = GREY_E

        strategies = {
            "label": color_by_label,
            "orientation": color_by_orientation,
            "position": color_by_position,
            "depth": color_by_depth,
            "reflected": color_by_reflected,
        }
        strategy = strategies.get(self.color_strategy, color_by_label)

        tiles = generate_tiling(depth=self.depth, seed=self.seed)
        polys, scale, offset = _build_tile_group(tiles, strategy, stroke_width=0.8)

        # Sort polygons by distance from center for radial wave
        centers = [p.get_center() for p in polys]
        distances = [np.linalg.norm(c) for c in centers]
        sorted_indices = np.argsort(distances)
        sorted_polys = VGroup(*[polys[i] for i in sorted_indices])

        # Title
        title = Text("Hat Monotile — Aperiodic Tiling", font_size=36, color=WHITE)
        title.to_edge(UP, buff=0.3)

        self.play(FadeIn(title, shift=DOWN * 0.3), run_time=0.8)
        self.play(
            LaggedStart(
                *[FadeIn(p, scale=0.5) for p in sorted_polys],
                lag_ratio=0.003,
            ),
            run_time=4,
        )
        self.wait(1)

        # Subtitle with tile count
        subtitle = Text(
            f"{len(tiles)} tiles · depth {self.depth} · seed {self.seed}",
            font_size=24, color=GREY_A,
        )
        subtitle.to_edge(DOWN, buff=0.3)
        self.play(FadeIn(subtitle, shift=UP * 0.2), run_time=0.6)
        self.wait(2)


class SubstitutionScene(Scene):
    """Shows the tiling growing through successive substitution levels.

    Each level morphs into the next, revealing the recursive structure.
    """

    max_depth: int = 4
    seed: str = "H"

    def construct(self):
        config.background_color = GREY_E

        title = Text("Recursive Substitution", font_size=36, color=WHITE)
        title.to_edge(UP, buff=0.3)
        self.play(FadeIn(title, shift=DOWN * 0.3), run_time=0.6)

        prev_group = None

        for d in range(1, self.max_depth + 1):
            tiles = generate_tiling(depth=d, seed=self.seed)
            polys, _, _ = _build_tile_group(tiles, color_by_label, stroke_width=0.8)

            depth_label = Text(
                f"Depth {d} — {len(tiles)} tiles",
                font_size=28, color=GREY_A,
            )
            depth_label.to_edge(DOWN, buff=0.3)

            if prev_group is None:
                self.play(
                    LaggedStart(*[FadeIn(p, scale=0.3) for p in polys],
                                lag_ratio=0.01),
                    FadeIn(depth_label),
                    run_time=2,
                )
            else:
                self.play(
                    FadeOut(prev_group, scale=0.9),
                    FadeOut(prev_label),
                    run_time=0.6,
                )
                self.play(
                    LaggedStart(*[FadeIn(p, scale=0.5) for p in polys],
                                lag_ratio=0.005),
                    FadeIn(depth_label),
                    run_time=2.5,
                )

            prev_group = polys
            prev_label = depth_label
            self.wait(1.0)

        self.wait(2)


class AutomataScene(Scene):
    """Cellular automata evolving on the hat tiling with smooth color transitions.

    Configure via class attributes:
        depth (int): Tiling depth (default 3)
        rule (str): game_of_life / majority / cyclic
        n_states (int): Number of states for cyclic rule
        steps (int): Evolution steps to animate
    """

    depth: int = 3
    seed: str = "H"
    rule: str = "cyclic"
    n_states: int = 6
    steps: int = 30

    def construct(self):
        config.background_color = BLACK

        tiles = generate_tiling(depth=self.depth, seed=self.seed)
        scale, offset = _compute_viewport(tiles)

        # Build adjacency
        adj = build_adjacency(tiles)

        # Choose rule
        rules = {
            "game_of_life": game_of_life_rule,
            "majority": majority_rule,
            "cyclic": make_cyclic_rule(self.n_states),
        }
        rule_fn = rules[self.rule]

        # State palette — vibrant HSV rainbow
        palette = []
        for i in range(self.n_states):
            r, g, b = colorsys.hsv_to_rgb(i / self.n_states, 0.85, 0.95)
            palette.append((int(r * 255), int(g * 255), int(b * 255), 255))

        # Initialize state
        state = init_random(len(tiles), n_states=self.n_states, seed=42)

        # Build initial polygons
        polys = VGroup()
        for tile in tiles:
            fill = palette[state[tile.id]]
            poly = _tile_to_polygon(tile, scale, offset, fill, stroke_width=0.3)
            polys.add(poly)

        title = Text(
            f"Cellular Automata — {self.rule.replace('_', ' ').title()}",
            font_size=32, color=WHITE,
        )
        title.to_edge(UP, buff=0.3)

        step_counter = Text("Step 0", font_size=24, color=GREY_A)
        step_counter.to_edge(DOWN, buff=0.3)

        self.play(FadeIn(title), FadeIn(polys), FadeIn(step_counter), run_time=1.5)
        self.wait(0.5)

        # Evolve
        for s in range(self.steps):
            state = step(state, adj, rule_fn)

            anims = []
            for i, tile in enumerate(tiles):
                new_fill = palette[state[tile.id]]
                new_color = _rgba_to_manim(new_fill)
                anims.append(polys[i].animate.set_fill(new_color))

            new_counter = Text(f"Step {s + 1}", font_size=24, color=GREY_A)
            new_counter.to_edge(DOWN, buff=0.3)

            self.play(
                *anims,
                ReplacementTransform(step_counter, new_counter),
                run_time=0.3,
                rate_func=linear,
            )
            step_counter = new_counter

        self.wait(2)


class TileGrowthScene(Scene):
    """Tiles appear one by one, spiraling outward from the center.

    Creates a mesmerizing effect of the tiling growing organically.
    """

    depth: int = 3
    seed: str = "H"
    max_tiles: int = 200

    def construct(self):
        config.background_color = GREY_E

        tiles = generate_tiling(depth=self.depth, seed=self.seed)
        scale, offset = _compute_viewport(tiles)

        # Sort by distance from centroid of all tiles
        all_centers = np.array([t.vertices.mean(axis=0) for t in tiles])
        global_center = all_centers.mean(axis=0)
        distances = np.linalg.norm(all_centers - global_center, axis=1)
        sorted_indices = np.argsort(distances)

        n = min(self.max_tiles, len(tiles))
        sorted_tiles = [tiles[i] for i in sorted_indices[:n]]

        title = Text("Aperiodic Growth", font_size=36, color=WHITE)
        title.to_edge(UP, buff=0.3)
        self.play(FadeIn(title, shift=DOWN * 0.3), run_time=0.6)

        polys = VGroup()
        # Batch tiles for smoother animation
        batch_size = max(1, n // 40)
        for start in range(0, n, batch_size):
            batch = sorted_tiles[start:start + batch_size]
            batch_polys = VGroup()
            for tile in batch:
                fill = color_by_label(tile)
                poly = _tile_to_polygon(tile, scale, offset, fill, stroke_width=0.8)
                batch_polys.add(poly)
                polys.add(poly)

            self.play(
                LaggedStart(
                    *[FadeIn(p, scale=0.6) for p in batch_polys],
                    lag_ratio=0.1,
                ),
                run_time=0.15,
            )

        counter = Text(f"{n} tiles", font_size=24, color=GREY_A)
        counter.to_edge(DOWN, buff=0.3)
        self.play(FadeIn(counter), run_time=0.5)
        self.wait(2)


class ColorWaveScene(Scene):
    """A color wave sweeps across the tiling, cycling through hues.

    All tiles smoothly transition color based on their position.
    """

    depth: int = 3
    seed: str = "H"
    wave_cycles: int = 3

    def construct(self):
        config.background_color = BLACK

        tiles = generate_tiling(depth=self.depth, seed=self.seed)
        scale, offset = _compute_viewport(tiles)

        # Initial coloring by position
        all_pts = np.vstack([t.vertices for t in tiles])
        min_xy = all_pts.min(axis=0)
        max_xy = all_pts.max(axis=0)
        span = max_xy - min_xy
        span = np.where(span == 0, 1, span)

        # Build polygons with initial colors
        polys = VGroup()
        tile_positions = []  # normalized x-position for wave
        for tile in tiles:
            cx = tile.vertices.mean(axis=0)[0]
            norm_x = (cx - min_xy[0]) / span[0]
            tile_positions.append(norm_x)

            hue = norm_x * 0.8
            r, g, b = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
            fill = (int(r * 255), int(g * 255), int(b * 255), 255)
            poly = _tile_to_polygon(tile, scale, offset, fill, stroke_width=0.3)
            polys.add(poly)

        title = Text("Color Wave", font_size=36, color=WHITE)
        title.to_edge(UP, buff=0.3)

        self.play(FadeIn(title), FadeIn(polys), run_time=1.5)

        # Sweep waves
        n_frames = 20 * self.wave_cycles
        for frame in range(n_frames):
            phase = frame / 20  # one full hue cycle per 20 frames
            anims = []
            for i, tile in enumerate(tiles):
                hue = (tile_positions[i] + phase) % 1.0
                r, g, b = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
                fill = (int(r * 255), int(g * 255), int(b * 255), 255)
                color = _rgba_to_manim(fill)
                anims.append(polys[i].animate.set_fill(color))

            self.play(*anims, run_time=0.15, rate_func=linear)

        self.wait(1)


# Registry for CLI access
SCENES = {
    "tiling": HatTilingScene,
    "substitution": SubstitutionScene,
    "automata": AutomataScene,
    "growth": TileGrowthScene,
    "colorwave": ColorWaveScene,
}
