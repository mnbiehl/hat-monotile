"""Rendering backends for hat tilings."""
from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

ColoredTile = tuple[NDArray, tuple[int, ...], tuple[int, ...]]

def _compute_viewport(tiles, width, height, padding=0.05):
    """Compute scale and offset to fit all tiles in the viewport."""
    all_pts = np.vstack([t[0] for t in tiles])
    min_x, min_y = all_pts.min(axis=0)
    max_x, max_y = all_pts.max(axis=0)
    tile_w = max_x - min_x
    tile_h = max_y - min_y
    pad_x = tile_w * padding
    pad_y = tile_h * padding
    min_x -= pad_x
    min_y -= pad_y
    tile_w += 2 * pad_x
    tile_h += 2 * pad_y
    scale = min(width / tile_w, height / tile_h)
    offset_x = (width - tile_w * scale) / 2 - min_x * scale
    offset_y = (height - tile_h * scale) / 2 - min_y * scale
    return scale, offset_x, offset_y

def render_pillow(tiles, output_path, width=1920, height=1080,
                  background=(255, 255, 255), stroke_width=1):
    """Render tiles to PNG using Pillow."""
    img = Image.new("RGBA", (width, height), background)
    draw = ImageDraw.Draw(img)
    if not tiles:
        img.save(output_path)
        return
    scale, offset_x, offset_y = _compute_viewport(tiles, width, height)
    for vertices, fill, stroke in tiles:
        pts = [(v[0]*scale+offset_x, v[1]*scale+offset_y) for v in vertices]
        draw.polygon(pts, fill=fill,
                     outline=stroke if stroke_width > 0 else None,
                     width=stroke_width)
    img.save(output_path)

def render_svg(tiles, output_path, width=1920, height=1080,
               background=(255,255,255), stroke_width=1.0):
    """Render tiles to SVG. Tiles can be 3-tuples (vertices, fill, stroke)
    or 4-tuples (vertices, fill, stroke, metadata_dict)."""
    if not tiles:
        with open(output_path, "w") as f:
            f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"></svg>')
        return

    base_tiles = [(t[0], t[1], t[2]) for t in tiles]
    scale, offset_x, offset_y = _compute_viewport(base_tiles, width, height)

    def rgba_to_css(c):
        if len(c) == 4 and c[3] < 255:
            return f"rgba({c[0]},{c[1]},{c[2]},{c[3]/255:.2f})"
        return f"rgb({c[0]},{c[1]},{c[2]})"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="100%" height="100%" fill="{rgba_to_css(background)}"/>',
    ]

    for tile_data in tiles:
        vertices, fill, stroke = tile_data[0], tile_data[1], tile_data[2]
        attrs = tile_data[3] if len(tile_data) > 3 else {}
        pts = " ".join(f"{v[0]*scale+offset_x:.2f},{v[1]*scale+offset_y:.2f}" for v in vertices)
        attr_str = " ".join(f'{k}="{v}"' for k, v in attrs.items())
        if attr_str:
            attr_str = " " + attr_str
        stroke_attr = ""
        if stroke_width > 0:
            stroke_attr = f' stroke="{rgba_to_css(stroke)}" stroke-width="{stroke_width}"'
        lines.append(f'<polygon points="{pts}" fill="{rgba_to_css(fill)}"{stroke_attr}{attr_str}/>')

    lines.append("</svg>")
    with open(output_path, "w") as f:
        f.write("\n".join(lines))
