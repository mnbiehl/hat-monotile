"""Pluggable coloring strategies for hat tilings."""
from __future__ import annotations
from typing import Callable
import colorsys
import numpy as np
from numpy.typing import NDArray
from hat_monotile.tiling import Tile

RGBA = tuple[int, int, int, int]
ColorStrategy = Callable[[Tile], RGBA]

LABEL_COLORS: dict[str, RGBA] = {
    "H":  (70, 130, 180, 255),
    "H1": (220, 60, 60, 255),
    "T":  (60, 179, 113, 255),
    "P":  (255, 165, 0, 255),
    "F":  (147, 112, 219, 255),
}
DEFAULT_STROKE: RGBA = (40, 40, 40, 255)

def color_by_label(tile: Tile) -> RGBA:
    return LABEL_COLORS.get(tile.label, (200, 200, 200, 255))

def color_by_orientation(tile: Tile, n_colors: int = 12) -> RGBA:
    angle = tile.orientation % (2 * np.pi)
    hue = angle / (2 * np.pi)
    r, g, b = colorsys.hsv_to_rgb(hue, 0.7, 0.9)
    return (int(r * 255), int(g * 255), int(b * 255), 255)

def color_by_depth(tile: Tile, max_depth: int = 5) -> RGBA:
    hue = (tile.depth / max(max_depth, 1)) * 0.7
    r, g, b = colorsys.hsv_to_rgb(hue, 0.6, 0.85)
    return (int(r * 255), int(g * 255), int(b * 255), 255)

def color_by_reflected(tile: Tile) -> RGBA:
    if tile.reflected:
        return (220, 60, 60, 255)
    return (70, 130, 180, 255)

def color_by_position(tile: Tile, min_xy=None, max_xy=None) -> RGBA:
    center = tile.vertices.mean(axis=0)
    if min_xy is not None and max_xy is not None:
        span = max_xy - min_xy
        span = np.where(span == 0, 1, span)
        t = (center - min_xy) / span
    else:
        t = np.array([0.5, 0.5])
    hue = float(t[0] * 0.8)
    sat = 0.5 + float(t[1]) * 0.4
    r, g, b = colorsys.hsv_to_rgb(hue, sat, 0.85)
    return (int(r * 255), int(g * 255), int(b * 255), 255)

def load_palette(path: str) -> list[RGBA]:
    colors = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and line.startswith("#"):
                s = line.lstrip("#")
                r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
                colors.append((r, g, b, 255))
    return colors

def color_custom_palette(palette: list[RGBA], criterion: str = "label") -> ColorStrategy:
    label_order = ["H", "H1", "T", "P", "F"]
    def strategy(tile: Tile) -> RGBA:
        if criterion == "label":
            idx = label_order.index(tile.label) if tile.label in label_order else 0
        elif criterion == "orientation":
            angle = tile.orientation % (2 * np.pi)
            idx = int(angle / (2 * np.pi) * 12)
        else:
            idx = tile.id
        return palette[idx % len(palette)]
    return strategy

def apply_coloring(tiles, strategy, stroke=DEFAULT_STROKE, stroke_width=1):
    return [(t.vertices, strategy(t), stroke if stroke_width > 0 else (0,0,0,0)) for t in tiles]
