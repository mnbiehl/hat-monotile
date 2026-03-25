"""Command-line interface for hat-monotile."""
import click
from hat_monotile.tiling import generate_tiling
from hat_monotile.adjacency import build_adjacency
from hat_monotile.automata import (
    init_random, init_by_index, step,
    game_of_life_rule, majority_rule, make_cyclic_rule,
)
import os
import colorsys
from hat_monotile.coloring import (
    apply_coloring, color_by_label, color_by_orientation,
    color_by_depth, color_by_reflected, color_by_position,
    color_custom_palette, load_palette, DEFAULT_STROKE,
)
from hat_monotile.render import render_pillow, render_svg

STRATEGIES = {
    "label": color_by_label,
    "orientation": color_by_orientation,
    "depth": color_by_depth,
    "reflected": color_by_reflected,
    "position": color_by_position,
}

def parse_color(s):
    s = s.lstrip("#")
    if len(s) == 6:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), 255)
    elif len(s) == 8:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), int(s[6:8], 16))
    raise click.BadParameter(f"Invalid color: #{s}")

@click.command()
@click.option("--depth", default=4, help="Substitution depth (default: 4)")
@click.option("--color-by", "strategy_name", default="label",
              type=click.Choice(list(STRATEGIES.keys())), help="Coloring strategy")
@click.option("--size", default="1920x1080", help="Output dimensions WxH")
@click.option("--background", default="#ffffff", help="Background color (hex)")
@click.option("--stroke", "stroke_width", default=1.0, help="Stroke width (0 for none)")
@click.option("--stroke-color", default="#282828", help="Stroke color (hex)")
@click.option("--seed", default="H", type=click.Choice(["H", "T", "P", "F"]), help="Starting metatile")
@click.option("--palette", default=None, help="Custom palette file (one hex color per line)")
@click.option("--dpi", default=150, help="DPI for print output")
@click.option("--no-clip", is_flag=True, help="Render all tiles, even outside canvas")
@click.option("--allow-large", is_flag=True, help="Allow depth > 10")
@click.option("-o", "--output", default="tiling.png", help="Output path")
@click.option("--automata", "automata_rule", default=None,
              type=click.Choice(["game_of_life", "majority", "cyclic"]),
              help="Automata rule to run")
@click.option("--steps", default=10, help="Number of automata steps")
@click.option("--init-state", default="random",
              type=click.Choice(["random", "index"]),
              help="Initial state method")
@click.option("--n-states", default=2, help="Number of automata states")
@click.option("--frame-output", default=None, help="Directory for frame output")
def main(depth, strategy_name, size, background, stroke_width, stroke_color,
         seed, palette, dpi, no_clip, allow_large, output,
         automata_rule, steps, init_state, n_states, frame_output):
    """Generate an aperiodic hat monotile tiling."""
    if depth > 10 and not allow_large:
        raise click.UsageError("Depth > 10 may use excessive memory. Use --allow-large to proceed.")

    w, h = [int(x) for x in size.split("x")]
    bg = parse_color(background)
    stroke_rgba = parse_color(stroke_color)

    if palette:
        palette_colors = load_palette(palette)
        strategy = color_custom_palette(palette_colors, criterion=strategy_name)
    else:
        strategy = STRATEGIES[strategy_name]

    click.echo(f"Generating tiling at depth {depth} (seed={seed})...")
    tiles = generate_tiling(depth=depth, seed=seed)
    click.echo(f"Generated {len(tiles)} tiles")

    if automata_rule:
        rules = {
            "game_of_life": game_of_life_rule,
            "majority": majority_rule,
            "cyclic": make_cyclic_rule(n_states),
        }
        rule = rules[automata_rule]
        click.echo("Building adjacency graph...")
        adj = build_adjacency(tiles)

        if init_state == "random":
            state = init_random(len(tiles), n_states=n_states)
        else:
            state = init_by_index(len(tiles), n_states=n_states)

        def state_colors(n):
            return [
                tuple(int(c * 255) for c in colorsys.hsv_to_rgb(i / n, 0.7, 0.9)) + (255,)
                for i in range(n)
            ]
        palette_colors = state_colors(n_states)

        out_dir = frame_output or os.path.dirname(output) or "."
        if frame_output:
            os.makedirs(frame_output, exist_ok=True)

        for s in range(steps):
            colored = [(t.vertices, palette_colors[state[t.id]], stroke_rgba) for t in tiles]
            frame_path = os.path.join(out_dir, f"frame_{s:04d}.png")
            render_pillow(colored, frame_path, width=w, height=h,
                          background=bg, stroke_width=int(stroke_width))
            click.echo(f"  Step {s}: saved {frame_path}")
            state = step(state, adj, rule)

        click.echo(f"Wrote {steps} frames to {out_dir}")
        return

    click.echo(f"Applying coloring strategy: {strategy_name}")
    colored = apply_coloring(tiles, strategy, stroke=stroke_rgba, stroke_width=int(stroke_width))

    if output.endswith(".svg"):
        click.echo(f"Rendering SVG to {output}...")
        svg_colored = [
            (t.vertices, strategy(t), stroke_rgba,
             {"data-label": t.label, "data-orientation": f"{t.orientation:.4f}", "data-depth": str(t.depth)})
            for t in tiles
        ]
        render_svg(svg_colored, output, width=w, height=h, background=bg, stroke_width=stroke_width)
    else:
        click.echo(f"Rendering PNG to {output}...")
        render_pillow(colored, output, width=w, height=h, background=bg, stroke_width=int(stroke_width))

    click.echo("Done!")

if __name__ == "__main__":
    main()
