from hat_monotile.render import render_pillow
from hat_monotile.tiling import generate_tiling

def test_render_pillow_creates_file(tmp_path):
    tiles = generate_tiling(depth=1)
    output = tmp_path / "test.png"
    colored = [(t.vertices, (200, 200, 200, 255), (0, 0, 0, 255)) for t in tiles]
    render_pillow(colored, str(output), width=800, height=600, background=(255, 255, 255))
    assert output.exists()
    assert output.stat().st_size > 0

def test_render_pillow_image_dimensions(tmp_path):
    from PIL import Image
    tiles = generate_tiling(depth=1)
    output = tmp_path / "test.png"
    colored = [(t.vertices, (200, 200, 200, 255), (0, 0, 0, 255)) for t in tiles]
    render_pillow(colored, str(output), width=1024, height=768)
    img = Image.open(output)
    assert img.size == (1024, 768)
