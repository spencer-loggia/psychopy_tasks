"""Shared color/shape stimulus-space helpers for AFC-style tasks."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image

from bin.stimulus_files import load_color_palette, load_shape_definitions


StimulusKey = Tuple[int, Optional[int]]
StimulusMeta = Tuple[int, Optional[int], Optional[int]]


def validate_luminance_levels(levels, n_lum_levels: int, *, field: str) -> tuple[int, ...]:
    """Keep the distinct, zero-based palette rows in config order."""
    if (not isinstance(levels, list) or not levels
            or any(type(level) is not int or not 0 <= level < n_lum_levels for level in levels)):
        raise ValueError(
            f"{field} must be a non-empty list of zero-based integer indices "
            f"from 0 to {n_lum_levels - 1}"
        )
    return tuple(dict.fromkeys(levels))


def luminance_probabilities(distribution, n_lum_levels: int, *, levels=None) -> tuple[float, ...] | None:
    """Validate palette-ordered probabilities and normalize over the allowed levels."""
    if distribution is None:
        return None
    if (not isinstance(distribution, (list, tuple)) or len(distribution) != n_lum_levels
            or any(type(p) not in (int, float) or not 0 <= p <= 1 for p in distribution)):
        raise ValueError(f"luminance_level_dist must contain {n_lum_levels} probabilities between 0 and 1")
    if not math.isclose(math.fsum(distribution), 1.0, rel_tol=1e-6):
        raise ValueError("luminance_level_dist probabilities must sum to 1")
    probabilities = distribution if levels is None else [distribution[level] for level in levels]
    total = math.fsum(probabilities)
    if total == 0:
        raise ValueError("luminance_level_dist must assign positive probability to at least one allowed level")
    return tuple(probability / total for probability in probabilities)


@dataclass(frozen=True)
class AFCStimulusSpace:
    bg: Tuple[int, int, int]
    shapes: Dict[int, Path]
    colors: Dict[int, Tuple[int, int, int]]
    n_colors: int
    n_lum_levels: int
    color_id_matrix: np.ndarray
    stimuli: Tuple[StimulusKey, ...]
    metadata: Dict[StimulusKey, StimulusMeta]

    @property
    def native_svg_mode(self) -> bool:
        return self.n_colors == 0


def load_afc_stimulus_space(
    *,
    colors_tsv: str | Path,
    shapes_tsv: str | Path,
    n_colors: int,
    n_shapes: int,
    n_lum_levels: int,
) -> AFCStimulusSpace:
    """Load and validate the full displayable stimulus space.

    ``n_colors == 0`` selects native-SVG mode: the color TSV must contain only
    the background row and SVG appearance is preserved as authored.
    """
    n_colors = int(n_colors)
    n_shapes = int(n_shapes)
    n_lum_levels = int(n_lum_levels)
    if n_colors < 0:
        raise ValueError("n_colors must be zero or greater")
    if n_shapes <= 0:
        raise ValueError("n_shapes must be a positive integer")
    if n_lum_levels < 0:
        raise ValueError("n_lum_levels must be zero or greater")

    palette = load_color_palette(Path(colors_tsv))
    if not palette:
        raise ValueError("colors_tsv must include one background row")
    ordered_palette = list(palette.items())
    bg = tuple(ordered_palette[0][1])
    colors = dict(ordered_palette[1:])
    shapes = load_shape_definitions(Path(shapes_tsv))
    if len(shapes) != n_shapes:
        raise ValueError(
            f"shapes_tsv has {len(shapes)} definitions, expected n_shapes={n_shapes}"
        )

    shape_ids = list(shapes)
    metadata: Dict[StimulusKey, StimulusMeta] = {}
    stimuli = []
    if n_colors == 0:
        if colors:
            raise ValueError(
                "n_colors=0 requires colors_tsv to contain only the background row"
            )
        color_id_matrix = np.empty((0, 0), dtype=int)
        for shape_idx, shape_id in enumerate(shape_ids):
            key = (int(shape_id), None)
            stimuli.append(key)
            metadata[key] = (shape_idx, None, None)
        effective_lum_levels = 0
    else:
        if n_lum_levels <= 0:
            raise ValueError("n_lum_levels must be positive when n_colors is positive")
        expected_colors = n_colors * n_lum_levels
        if len(colors) != expected_colors:
            raise ValueError(
                f"colors_tsv has {len(colors)} color definitions after the background row; "
                f"expected n_colors*n_lum_levels={n_colors}*{n_lum_levels}={expected_colors}"
            )
        color_id_matrix = np.array(list(colors), dtype=int).reshape(
            (n_lum_levels, n_colors)
        )
        for shape_idx, shape_id in enumerate(shape_ids):
            for lum_idx in range(n_lum_levels):
                for color_idx in range(n_colors):
                    color_id = int(color_id_matrix[lum_idx, color_idx])
                    key = (int(shape_id), color_id)
                    stimuli.append(key)
                    metadata[key] = (shape_idx, color_idx, lum_idx)
        effective_lum_levels = n_lum_levels

    return AFCStimulusSpace(
        bg=bg,
        shapes=shapes,
        colors=colors,
        n_colors=n_colors,
        n_lum_levels=effective_lum_levels,
        color_id_matrix=color_id_matrix,
        stimuli=tuple(stimuli),
        metadata=metadata,
    )


def render_afc_stimulus(
    stimulus: StimulusKey,
    *,
    shapes: Dict[int, Path],
    colors: Dict[int, Tuple[int, int, int]],
    image_size: Tuple[int, int],
    bg: Tuple[int, int, int],
    stroke_width: Optional[float] = None,
    stroke_color: Optional[Tuple[int, int, int]] = None,
    stroke_linejoin: Optional[str] = None,
    stroke_linecap: Optional[str] = None,
) -> Image.Image:
    """Render one colored stimulus or one native SVG stimulus."""
    from bin import utils

    shape_id, color_id = stimulus
    shape_path = shapes[int(shape_id)]
    if color_id is None:
        return utils.rasterize_svg(
            shape_path,
            size_px=image_size,
            bg_rgb_255=bg,
        )
    return utils.rasterize_svg_with_color(
        shape_path,
        size_px=image_size,
        color_rgb_255=colors[int(color_id)],
        bg_rgb_255=bg,
        stroke_rgb_255=stroke_color,
        stroke_width_px=stroke_width,
        stroke_linejoin=stroke_linejoin,
        stroke_linecap=stroke_linecap,
    )


def render_afc_stimuli(
    stimuli: Iterable[StimulusKey],
    **render_kwargs,
) -> Dict[StimulusKey, np.ndarray]:
    """Render unique stimuli to serializable RGBA arrays."""
    rendered: Dict[StimulusKey, np.ndarray] = {}
    for stimulus in stimuli:
        key = (int(stimulus[0]), None if stimulus[1] is None else int(stimulus[1]))
        if key not in rendered:
            rendered[key] = np.asarray(render_afc_stimulus(key, **render_kwargs))
    return rendered


def stimulus_to_json(stimulus: StimulusKey) -> list[Optional[int]]:
    return [int(stimulus[0]), None if stimulus[1] is None else int(stimulus[1])]


def stimulus_from_json(value) -> StimulusKey:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"Invalid serialized stimulus key: {value!r}")
    return int(value[0]), None if value[1] is None else int(value[1])


def stimulus_storage_key(stimulus: StimulusKey) -> str:
    return f"{int(stimulus[0])}:{'none' if stimulus[1] is None else int(stimulus[1])}"


def stimulus_from_storage_key(value: str) -> StimulusKey:
    shape_token, color_token = str(value).split(":", 1)
    return int(shape_token), None if color_token == "none" else int(color_token)


def generate_sampled_trial(
    trial_idx: int, config: dict, *, forced_option: Optional[Tuple[int, int, int]] = None,
) -> dict:
    """
    Sample base shape/color pairs and a luminance for each, then render a trial.
    Called by TrialBufferManager in a background process.

    Args:
        trial_idx: 1-based trial index
        config: Dictionary with all parameters needed for trial generation
        forced_option: Exact zero-based shape, color and luminance for RSVP replay

    Returns:
        Dictionary with trial data including trial_options, trial_option_meta, and rendered stimuli
    """
    # Extract config
    base_pairs = [tuple(x) for x in config["base_pairs"]]
    shape_ids = [int(x) for x in config["shape_ids"]]
    color_id_matrix = np.array(config["color_id_matrix"], dtype=int)
    flat_probs = np.array(config["flat_probs"], dtype=float)
    num_afc = int(config["num_afc"])
    luminance_levels = config.get("use_luminance_levels")
    if luminance_levels is None:
        luminance_levels = range(int(config["n_lum_levels"]))
    n_trials = int(config["n_trials"])
    image_size = tuple(config["image_size"])
    bg = tuple(config["bg"])
    total_nonzero = int(config["total_nonzero"])
    shapes = {int(k): Path(v) for k, v in config["shapes"].items()}
    colors = {int(k): tuple(v) for k, v in config["colors"].items()}
    seed = config.get("seed", None)
    stroke_width = config.get("stroke_width", None)
    stroke_color = tuple(config["stroke_color"]) if config.get("stroke_color") is not None else None
    stroke_linejoin = config.get("stroke_linejoin", None)
    stroke_linecap = config.get("stroke_linecap", None)

    # Initialize RNG (use seed + trial_idx for reproducibility per trial)
    rng_seed = None if seed is None else int(seed) + trial_idx
    rng = np.random.default_rng(rng_seed)

    # Check if we're done (when running with fixed n_trials)
    if n_trials > 0 and trial_idx > n_trials:
        return {"type": "done"}

    if forced_option is not None:
        if num_afc != 1:
            raise ValueError("A forced option requires a single-stimulus trial")
        # RSVP replay carries the luminance that was actually shown.
        samples = [forced_option]
    else:
        picks = rng.choice(len(base_pairs), size=num_afc, replace=total_nonzero < num_afc, p=flat_probs)
        probabilities = luminance_probabilities(
            config.get("luminance_level_dist"), len(color_id_matrix), levels=luminance_levels,
        )
        if probabilities is None:
            luminance_picks = [int(rng.integers(0, len(luminance_levels))) for _ in picks]
        else:
            luminance_picks = rng.choice(len(luminance_levels), size=num_afc, p=probabilities)
        samples = [
            (*base_pairs[int(i)], luminance_levels[j])
            for i, j in zip(picks, luminance_picks)
        ]

    trial_options: List[Tuple[int, int]] = []
    trial_option_meta: List[Tuple[int, int, int]] = []
    rendered: Dict[Tuple[int, int], np.ndarray] = {}

    for shape_idx, color_idx, lum_idx in samples:
        sid = int(shape_ids[shape_idx])
        cid = int(color_id_matrix[lum_idx, color_idx])
        pair = (sid, cid)
        trial_options.append([int(sid), int(cid)])  # Store as list for serialization
        trial_option_meta.append([int(shape_idx), int(color_idx), int(lum_idx)])  # Store as list

        # Rasterize if not already done
        if pair not in rendered:
            pil = render_afc_stimulus(
                pair,
                shapes=shapes,
                colors=colors,
                image_size=image_size,
                bg=bg,
                stroke_color=stroke_color,
                stroke_width=stroke_width,
                stroke_linejoin=stroke_linejoin,
                stroke_linecap=stroke_linecap,
            )
            rendered[pair] = np.asarray(pil)

    # Convert rendered dict keys to strings for serialization
    rendered_serializable = {f"{k[0]}_{k[1]}": v for k, v in rendered.items()}

    return {
        "type": "trial",
        "trial_idx": int(trial_idx),
        "trial_options": trial_options,
        "trial_option_meta": trial_option_meta,
        "rendered": rendered_serializable,
    }


def decode_sampled_trial(payload: dict) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int, int]], Dict[Tuple[int, int], Any]]:
    if payload.get("type") == "done":
        return [], [], {}
    if payload.get("type") != "trial":
        raise RuntimeError(f"Unexpected payload from trial buffer: {payload}")

    trial_options = [tuple(x) for x in payload["trial_options"]]
    trial_option_meta = [tuple(x) for x in payload["trial_option_meta"]]
    preloaded: Dict[Tuple[int, int], Any] = {}
    for key_str, arr in payload["rendered"].items():
        sid, cid = map(int, key_str.split('_'))
        preloaded[(sid, cid)] = arr
    return trial_options, trial_option_meta, preloaded
