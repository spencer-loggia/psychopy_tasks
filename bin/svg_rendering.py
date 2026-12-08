"""Headless SVG rasterization shared by tasks and offline reconstruction."""

from pathlib import Path
from typing import Optional, Tuple
import io
from PIL import Image

DEBUG = False


def _rasterize_svg_to_rgba(
    svg_path: Path, size_px: Tuple[int, int], bg_rgb_255: Optional[Tuple[int, int, int]] = None
) -> Image.Image:
    """
    Rasterize an SVG file to a PIL RGBA image using cairosvg.
    size_px: (width, height) in pixels.
    """
    try:
        import cairosvg  # type: ignore
    except Exception as e:
        raise ImportError(
            "SVG support requires 'cairosvg'. Install with: pip install cairosvg"
        ) from e

    if not size_px or len(size_px) != 2 or size_px[0] <= 0 or size_px[1] <= 0:
        raise ValueError("svg_size must be a (width, height) tuple of positive ints")

    # Read file bytes and ask cairosvg to render with a transparent background.
    # Using an explicit transparent color avoids backend defaults that may fill
    # the canvas with an opaque color on some systems.
    svg_bytes = svg_path.read_bytes()
    # If a background color is provided, request cairosvg to rasterize with
    # that opaque background. Otherwise request a transparent background.
    if bg_rgb_255 is not None:
        r, g, b = (int(c) for c in bg_rgb_255)
        bg_token = f"rgb({r},{g},{b})"
    else:
        bg_token = "rgba(0,0,0,0)"

    png_bytes = cairosvg.svg2png(
        bytestring=svg_bytes,
        output_width=int(size_px[0]),
        output_height=int(size_px[1]),
        background_color=bg_token,
    )

    im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")

    # Save a debug copy so it's easy to verify that the rasterized SVG has
    # the expected background. Don't fail if logs/ can't be written; this
    # is purely diagnostic.
    # Save debug raster only when debugging is enabled
    try:
        if DEBUG:
            logs_dir = Path("logs")
            logs_dir.mkdir(parents=True, exist_ok=True)
            debug_path = logs_dir / f"debug_rasterized_svg_{svg_path.stem}.png"
            im.save(debug_path)
    except Exception:
        # ignore failures to write debug file
        pass

    return im


def rasterize_svg(
    svg_path: Path,
    size_px: Tuple[int, int],
    bg_rgb_255: Optional[Tuple[int, int, int]] = None,
) -> Image.Image:
    """Rasterize an SVG as authored, without overriding its fill or stroke."""
    return _rasterize_svg_to_rgba(
        Path(svg_path),
        size_px=size_px,
        bg_rgb_255=bg_rgb_255,
    )


def rasterize_svg_with_color(
    svg_path: Path,
    size_px: Tuple[int, int],
    color_rgb_255: Tuple[int, int, int],
    bg_rgb_255: Optional[Tuple[int, int, int]] = None,
    stroke_rgb_255: Optional[Tuple[int, int, int]] = None,
    stroke_width_px: Optional[float] = None,
    stroke_linejoin: Optional[str] = None,
    stroke_linecap: Optional[str] = None,
    flip: bool = False,
    outline_only: bool = False,
) -> Image.Image:
    """Rasterize an SVG and force its fill color to `color_rgb_255`.

    This reads the SVG text, injects a CSS rule to set fill color on common
    shape elements, preserves or sets stroke properties, then rasterizes via
    cairosvg to a PIL RGBA image.

    Parameters:
    - stroke_rgb_255: optional RGB tuple to set the stroke color. If None,
      defaults to black (0,0,0) per project convention.
    - stroke_width_px: optional stroke width in pixels. If None the SVG's
      original stroke-width is left unchanged.
    - stroke_linejoin: optional SVG/CSS line join override such as "round".
    - stroke_linecap: optional SVG/CSS line cap override such as "round".
    """
    try:
        import cairosvg  # type: ignore
    except Exception as e:
        raise ImportError(
            "SVG support requires 'cairosvg'. Install with: pip install cairosvg"
        ) from e

    if not size_px or len(size_px) != 2 or size_px[0] <= 0 or size_px[1] <= 0:
        raise ValueError("size_px must be a (width, height) tuple of positive ints")

    svg_text = svg_path.read_text(encoding="utf-8")

    r, g, b = (int(c) for c in color_rgb_255)

    # Determine stroke color (default to black if user didn't provide one).
    if stroke_rgb_255 is None:
        sr, sg, sb = (0, 0, 0)
    else:
        sr, sg, sb = (int(c) for c in stroke_rgb_255)

    # Build CSS rules. We always set fill to the requested color. For stroke
    # we set the requested color; if stroke_width_px is provided we also set
    # stroke-width. If stroke_width_px is None, the SVG's original stroke
    # width is preserved.
    if outline_only: 
        style_rules = ["fill:none !important", f"stroke:rgb({sr},{sg},{sb}) !important"]
    else: 
        style_rules = [f"fill:rgb({r},{g},{b}) !important", f"stroke:rgb({sr},{sg},{sb}) !important"]
    if stroke_width_px is not None:
        # ensure numeric formatting
        try:
            sw = float(stroke_width_px)
            style_rules.append(f"stroke-width:{sw}px !important")
        except Exception:
            # ignore invalid stroke width and leave it unspecified
            pass
    if stroke_linejoin is not None:
        join = str(stroke_linejoin).strip().lower()
        if join in {"miter", "round", "bevel"}:
            style_rules.append(f"stroke-linejoin:{join} !important")
    if stroke_linecap is not None:
        cap = str(stroke_linecap).strip().lower()
        if cap in {"butt", "round", "square"}:
            style_rules.append(f"stroke-linecap:{cap} !important")

    style_block = f"<style>path,rect,circle,polygon,ellipse,g,polyline{{{';'.join(style_rules)}}}</style>"

    # Find the end of the <svg ...> start tag to inject style immediately after it.
    idx = svg_text.find("<svg")
    if idx == -1:
        # fallback: just prepend the style
        mod_svg = style_block + svg_text
    else:
        # find the next '>' after the <svg
        gt = svg_text.find('>', idx)
        if gt == -1:
            mod_svg = style_block + svg_text
        else:
            mod_svg = svg_text[: gt + 1] + style_block + svg_text[gt + 1 :]

    # If a background color is provided, set the background token; else
    # request transparency.
    if bg_rgb_255 is not None:
        bg_token = f"rgb({int(bg_rgb_255[0])},{int(bg_rgb_255[1])},{int(bg_rgb_255[2])})"
    else:
        bg_token = "rgba(0,0,0,0)"

    png_bytes = cairosvg.svg2png(
        bytestring=mod_svg.encode("utf-8"),
        output_width=int(size_px[0]),
        output_height=int(size_px[1]),
        background_color=bg_token,
    )

    im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")

    if flip:
        im = im.transpose(Image.FLIP_TOP_BOTTOM)
    
    try:
        if DEBUG:
            logs_dir = Path("logs")
            logs_dir.mkdir(parents=True, exist_ok=True)
            debug_path = logs_dir / f"debug_rasterized_svg_colored_{svg_path.stem}_{r}_{g}_{b}.png"
            im.save(debug_path)
    except Exception:
        pass
    return im

