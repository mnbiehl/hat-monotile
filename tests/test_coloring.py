import numpy as np
from hat_monotile.tiling import Tile
from hat_monotile.coloring import (
    color_by_label, color_by_orientation, color_by_depth,
    color_by_reflected, color_by_position, apply_coloring,
    load_palette, color_custom_palette,
)

def _make_tile(**kwargs):
    defaults = dict(id=0, vertices=np.zeros((13,2)), orientation=0.0,
                    reflected=False, label="H", hierarchy_path=["H"], depth=1)
    defaults.update(kwargs)
    return Tile(**defaults)

def test_color_by_label():
    color = color_by_label(_make_tile(label="H"))
    assert len(color) == 4
    assert all(0 <= c <= 255 for c in color)

def test_color_by_label_different():
    h = color_by_label(_make_tile(label="H"))
    t = color_by_label(_make_tile(label="T"))
    assert h != t

def test_color_by_orientation():
    c1 = color_by_orientation(_make_tile(orientation=0.0))
    c2 = color_by_orientation(_make_tile(orientation=np.pi/3))
    assert c1 != c2

def test_color_by_reflected():
    cn = color_by_reflected(_make_tile(reflected=False))
    cr = color_by_reflected(_make_tile(reflected=True))
    assert cn != cr

def test_apply_coloring():
    tiles = [_make_tile(id=i, label=lab) for i, lab in enumerate(["H", "T", "P"])]
    colored = apply_coloring(tiles, color_by_label)
    assert len(colored) == 3
    assert all(len(c) == 3 for c in colored)

def test_load_palette(tmp_path):
    pal = tmp_path / "test.pal"
    pal.write_text("#ff0000\n#00ff00\n#0000ff\n")
    colors = load_palette(str(pal))
    assert len(colors) == 3
    assert colors[0] == (255, 0, 0, 255)

def test_custom_palette():
    palette = [(255,0,0,255), (0,255,0,255), (0,0,255,255)]
    strategy = color_custom_palette(palette, criterion="label")
    h = strategy(_make_tile(label="H"))
    t = strategy(_make_tile(label="T"))
    assert h == (255, 0, 0, 255)  # H is index 0
