"""Active-foraging reference order and the block's record of actual exposures."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import accumulate, groupby
from operator import itemgetter
from pathlib import Path
import random

from bin.afc_stimuli import validate_luminance_levels
from bin.config import resolve_subject_mapped_value
from bin.foraging_frequency import frequency_correction
from bin.reference_order import (
    ReferenceOrder, finish_order, plan_order, reference_probability, select_history,
)
from bin.stimulus_files import load_color_palette, load_shape_definitions


STATE_KEY = "active_foraging_reference"
EXPOSURE_PREFIX = "reference_option "
REFERENCE_GRID_MAX_SPACING_PX = 200
REFERENCE_EXCLUSION_RADIUS_PX = 400
_FIELDS = ("set_id", "shape_index", "color_index")
_identity = itemgetter(*_FIELDS)


def _position_key(row):
    return f"{row['shape_index']},{row['color_index']}"


def _record_position(history, exposure):
    key = _position_key(exposure)
    if exposure.get("position_cycle_reset"):
        history[key] = []
    history.setdefault(key, []).append(exposure["screen_px"])


def reference_luminance_levels(
    reference: dict, n_lum_levels: int, *, default_levels: tuple[int, ...] | None = None,
) -> tuple[int, ...]:
    """Resolve the palette indices available to reference options."""
    if n_lum_levels <= 0:
        raise ValueError("n_lum_levels must be positive for active foraging")
    if "luminance_levels" not in reference:
        return tuple(range(n_lum_levels)) if default_levels is None else default_levels
    return validate_luminance_levels(reference["luminance_levels"], n_lum_levels, field="reference.luminance_levels")


def validate_rows(rows, *, n_shapes, n_colors):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Reference stimuli must be a non-empty list")
    for index, row in enumerate(rows):
        if (not isinstance(row, dict) or not isinstance(row.get("set_id"), str)
                or not row["set_id"].strip()):
            raise ValueError(f"Missing set_id for reference {index}")
        for field, size in (("shape_index", n_shapes), ("color_index", n_colors)):
            value = row.get(field)
            if type(value) is not int or value < 0 or (size is not None and value >= size):
                raise ValueError(f"Invalid zero-based {field} for reference {index}: {value!r}")


def _load_rows(data: bytes, path: Path, *, n_shapes, n_colors) -> list[dict]:
    rows = []
    with io.StringIO(data.decode("utf-8-sig"), newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not set(_FIELDS).issubset(reader.fieldnames):
            raise ValueError(f"{path} must include columns {', '.join(_FIELDS)}")
        for row in reader:
            try:
                rows.append(dict(set_id=(row["set_id"] or "").strip(),
                                 shape_index=int(row["shape_index"]),
                                 color_index=int(row["color_index"])))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid reference indices in {path}, line {reader.line_num}") from exc
    validate_rows(rows, n_shapes=n_shapes, n_colors=n_colors)
    return rows


def plan_references(config: dict, state: dict | None, working_dir: Path, *, block_num=1) -> dict | None:
    """Save the starting order. The number of references is unknown until block end."""
    reference = config.get("reference")
    ref_prob = reference_probability(reference)
    if not ref_prob:
        return None
    n_lum_levels = config.get("n_lum_levels")
    n_lum_levels = 1 if n_lum_levels is None else int(n_lum_levels)
    if config.get("use_luminance_levels") is not None:
        validate_luminance_levels(config["use_luminance_levels"], n_lum_levels, field="use_luminance_levels")
    reference_luminance_levels(reference, n_lum_levels)
    definition = reference.get("definition")
    if not isinstance(definition, str) or not definition.strip():
        raise ValueError("reference.definition must be a CSV path")
    path = working_dir / definition
    data = path.read_bytes()
    definition_id = hashlib.sha256(data).hexdigest()
    n_shapes, n_colors = config.get("n_shapes"), config.get("n_colors")
    if n_shapes is None:
        n_shapes = len(load_shape_definitions(working_dir / config["shapes_tsv"]))
    if n_colors is None:
        colors = load_color_palette(working_dir / config["colors_tsv"])
        n_colors = (len(colors) - 1) // n_lum_levels
    rows = _load_rows(data, path, n_shapes=n_shapes, n_colors=n_colors)
    progress = select_history(state, STATE_KEY, definition_id)
    frequency_path = resolve_subject_mapped_value(
        config["freq_space_tsv"], subject=config["subject"], field_name="freq_space_tsv",
    )
    # A standalone launch may use an old block config with new CLI overrides.
    # The launcher always resumes from experiment state.
    saved = (config.get("reference_info") or {}) if state is None else {}
    cached = (saved or progress).get("frequency_correction")
    correction = frequency_correction(
        working_dir / frequency_path, rows, definition_id=definition_id,
        n_shapes=n_shapes, n_colors=n_colors, ref_prob=ref_prob,
        num_afc=config.get("num_afc", 4), cached=cached,
    )
    if not cached or cached.get("inputs", {}).get("definition_id") != definition_id:
        saved = None
    info = plan_order(rows, progress, identity=_identity, seed=config.get("seed"),
                      block_num=block_num, saved=saved if saved and saved.get("permutation") else None)
    info["luminance_seed"] = (saved or progress).get("luminance_seed", info["block_seed"])
    info["position_history"] = (saved or progress).get("position_history", {})
    # Only experiment state needs the full predicted distribution.
    info["frequency_correction"] = {k: v for k, v in correction.items() if k != "expected_probabilities"}
    if state is not None:
        state[STATE_KEY] = {**progress, "luminance_seed": info["luminance_seed"],
                            "frequency_correction": correction}
    return info


def finish_references(progress: dict, info: dict, message_log: Path) -> None:
    receipts = finish_order(progress, info, message_log, identity=_identity, prefix=EXPOSURE_PREFIX)
    for exposure in receipts:
        # A block produced before spatial scheduling has no position receipt.
        if "screen_px" in exposure:
            _record_position(progress.setdefault("position_history", {}), exposure)


class ReferenceGrid:
    """Prepare valid first-option centers and a fallback layout for each."""

    def __init__(self, placement):
        self.placement = placement
        left, bottom, right, top = placement.center_bounds
        self.points = tuple(
            (x, y) for x in self._axis(left, right) for y in self._axis(bottom, top)
            if placement.exclusion_center is None
            or math.dist((x, y), placement.exclusion_center) >= placement.exclusion_radius
        )
        self.spacing = None
        self.layouts = {}

    @staticmethod
    def _axis(start, stop):
        intervals = max(1, math.ceil((stop - start) / REFERENCE_GRID_MAX_SPACING_PX))
        step = (stop - start) / intervals
        return [start + i * step for i in range(intervals)] + [stop]

    def prepare(self, spacing):
        if spacing == self.spacing:
            return
        rng = random.Random(0)
        layouts = {}
        for point in self.points:
            try:
                layouts[point] = self.placement.sample(
                    rng=rng, first_position=point, min_center_distance_px=spacing, max_attempts=256,
                )
            except RuntimeError:
                continue
        if not layouts:
            raise ValueError("No reference grid positions can accommodate the other options")
        self.layouts = layouts
        self.spacing = spacing

    def validate_gaze_radius(self, radius):
        self.placement.validate_gaze_radius(radius)
        self.prepare(self.placement.gaze_spacing_px(radius))

    def sample(self, point):
        try:
            return self.placement.sample(
                first_position=point, min_center_distance_px=self.spacing, max_attempts=32,
            )
        except RuntimeError:
            # Use the prepared safe layout if the short random draw runs out.
            return self.layouts[point].copy()


class ReferenceLuminanceSchedule:
    """Counterbalance luminance across rows and successive reference permutations."""

    def __init__(self, rows, levels, probabilities, seed):
        rng = random.Random(f"reference-luminance:{seed}")
        weights = (1,) * len(levels) if probabilities is None else probabilities
        choices = sorted((level, weight) for level, weight in zip(levels, weights, strict=True) if weight > 0)
        rng.shuffle(choices)
        self.levels, weights = zip(*choices)
        self.uniform = min(weights) == max(weights)
        total = math.fsum(weights)
        self.cumulative = tuple(accumulate(weight / total for weight in weights))[:-1]

        # Assign consecutive ranks within each reference set. With uniform
        # weights, each set and the whole permutation differ by at most one
        # count across levels. The shuffle is independent of display order.
        self.ranks = defaultdict(list)
        rank = 0
        for _, group in groupby(sorted(map(_identity, rows)), key=itemgetter(0)):
            identities = list(group)
            rng.shuffle(identities)
            for identity in identities:
                self.ranks[identity].append(rank)
                rank += 1
        self.row_count = rank

    def for_permutation(self, rows, cycle):
        offsets = Counter()
        n_levels = len(self.levels)
        # For unequal weights, a golden-ratio step moves the stratified grid
        # through the palette quantiles without a short repeating period.
        rotation = (cycle * ((math.sqrt(5) - 1) / 2)) % 1
        assigned = []
        for row in rows:
            identity = _identity(row)
            rank = self.ranks[identity][offsets[identity]]
            offsets[identity] += 1
            if self.uniform:
                index = (rank + cycle) % n_levels
            else:
                index = bisect_right(self.cumulative, (rank / self.row_count + rotation) % 1)
            assigned.append(self.levels[index])
        return assigned


class ReferenceSchedule:
    """Make one independent first-option decision per decoded trial attempt."""

    def __init__(self, info: dict, *, ref_prob: float, shape_ids, color_id_matrix,
                 luminance_levels=None, luminance_probs=None):
        self.order = ReferenceOrder(info, _identity)
        self.ref_prob = ref_prob
        self.rng = random.Random(f"reference-decisions:{self.order.seed}")
        self.position_rng = random.Random(f"reference-positions:{self.order.seed}")
        self.position_history = {key: list(points) for key, points in info.get("position_history", {}).items()}
        self.shown = 0
        levels, n_colors = color_id_matrix.shape
        validate_rows(self.order.permutation, n_shapes=len(shape_ids), n_colors=n_colors)
        if luminance_levels is None:
            luminance_levels = range(levels)
        self.luminance = ReferenceLuminanceSchedule(
            self.order.permutation, luminance_levels, luminance_probs,
            seed=info.get("luminance_seed", self.order.seed),
        )
        self.levels_by_position = self.luminance.for_permutation(self.order.permutation, self.order.cycle)
        # Preload each supported variant once so permutation wraps never
        # rasterize images in the trial loop.
        self.stimuli = {}
        for row in self.order.permutation:
            s, c = row["shape_index"], row["color_index"]
            self.stimuli[_identity(row)] = {
                lum: ((int(shape_ids[s]), int(color_id_matrix[lum, c])), (s, c, lum))
                for lum in self.luminance.levels
            }
        self.pairs = list(dict.fromkeys(
            pair for variants in self.stimuli.values() for pair, _ in variants.values()
        ))

    def replace_first(self, options, metadata, preloaded, images):
        """Substitute option 1 in place, returning whether it is a reference."""
        if self.rng.random() >= self.ref_prob:
            return False
        lum = self.levels_by_position[self.order.position]
        pair, target = self.stimuli[_identity(self.order.current)][lum]
        # Preserve distinct base pairs if a later draw is the reference.
        for other, option in enumerate(metadata[1:], 1):
            if tuple(option[:2]) == target[:2]:
                options[other], metadata[other] = options[0], metadata[0]
                break
        options[0], metadata[0] = pair, target
        preloaded[pair] = images[pair]
        return True

    def choose_position(self, grid):
        """Propose a center and defer any cycle reset until the reveal."""
        prior = self.position_history.get(_position_key(self.order.current), ())
        available = [point for point in grid if all(
            math.dist(point, previous) > REFERENCE_EXCLUSION_RADIUS_PX for previous in prior
        )]
        return self.position_rng.choice(available or list(grid)), not available

    def record_reveal(self, *, trial_num, timestamp_perf_ns, reward_level, screen_px,
                      position_cycle_reset, message_logger):
        row = self.order.current
        lum = self.levels_by_position[self.order.position]
        exposure = dict(row, ref_index=self.shown, trial_num=trial_num, option_num=1,
                        lum_index=lum, reward_level=reward_level, screen_px=screen_px,
                        permutation_index=self.order.cycle, permutation_position=self.order.position)
        if position_cycle_reset:
            exposure["position_cycle_reset"] = True
        message_logger.log("INFO", EXPOSURE_PREFIX + json.dumps(exposure),
                           timestamp_perf_ns=timestamp_perf_ns)
        _record_position(self.position_history, exposure)
        self.shown += 1
        self.order.advance()
        if self.order.position == 0:
            self.levels_by_position = self.luminance.for_permutation(self.order.permutation, self.order.cycle)
        return row["set_id"]
