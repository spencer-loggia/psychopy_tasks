"""Carry actual active-foraging exposures into later RSVP blocks."""
from __future__ import annotations

import ast
import csv
import hashlib
from pathlib import Path
import random
import re

from .afc_stimuli import generate_sampled_trial
from .logger import BEHAVIOR_LOG_FILENAME, EVENT_LOG_FILENAME, MESSAGE_LOG_FILENAME
from .stimulus_files import load_color_palette


STATE_KEY = "active_foraging_re_presentation_set"
SPACE_KEY = "active_foraging_re_presentation_space"
_FEATURES = ("shape", "color", "lum")


def replay_probability(config):
    value = config.get("re_presentation_prob", 0)
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("re_presentation_prob must be a number between 0 and 1")
    return float(value)


def _validate_options(options, config):
    if not isinstance(options, list):
        raise ValueError(f"{STATE_KEY} must be a list of [shape, color, lum] indices")
    limits = [config.get(name) for name in ("n_shapes", "n_colors", "n_lum_levels")]
    for i, option in enumerate(options):
        if (not isinstance(option, (list, tuple)) or len(option) != 3
                or any(type(v) is not int or v < 0 or (limit is not None and v >= limit)
                       for v, limit in zip(option, limits))):
            raise ValueError(f"Invalid zero-based [shape, color, lum] at {STATE_KEY}[{i}]: {option!r}")


def _stimulus_space(config, working_dir):
    colors_path = config.get("colors_tsv")
    if not colors_path:
        return None
    palette = load_color_palette(working_dir / colors_path)
    levels = int(config.get("n_lum_levels") or 1)
    # Compare ordered RGB values, since identical palettes may have different IDs.
    colors = tuple(palette.values())
    shapes_path = config.get("shapes_tsv")
    return {
        "palette": hashlib.sha256(repr(colors).encode()).hexdigest(),
        "n_lum_levels": levels,
        "n_colors": config.get("n_colors") or (len(colors) - 1) // levels,
        "shapes": hashlib.sha256((working_dir / shapes_path).read_bytes()).hexdigest() if shapes_path else None,
    }


def _check_space(config, expected, working_dir):
    if expected is not None and _stimulus_space(config, working_dir) != expected:
        raise ValueError("Replay stimulus space differs from the pending pool. Use the matching color palette and shape definitions.")


def prepare_block(task, config, state, *, working_dir):
    """Discard stale snapshot data and give only RSVP a copy of the pending pool."""
    config.pop("re_presentation_info", None)
    config.pop(STATE_KEY, None)
    config.pop(SPACE_KEY, None)
    if task == "active_foraging":
        if type(config.get("add_re_present_stimuli", False)) is not bool:
            raise ValueError("add_re_present_stimuli must be a boolean")
        if config.get("add_re_present_stimuli") and STATE_KEY in state:
            _validate_options(state[STATE_KEY], config)
            if state[STATE_KEY]:
                _check_space(config, state.get(SPACE_KEY), working_dir)
    elif task == "rsvp" and replay_probability(config) and STATE_KEY in state:
        _validate_options(state[STATE_KEY], config)
        config[STATE_KEY] = state[STATE_KEY].copy()
        if config[STATE_KEY] and SPACE_KEY in state:
            _check_space(config, state[SPACE_KEY], working_dir)
            config[SPACE_KEY] = state[SPACE_KEY]


def _rows(path):
    # A block can exit before the task has opened any log files.
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream, delimiter="\t")


def _shown_options(directory):
    """Use logged flips as the exposure record, including partial/aborted trials."""
    trials = {}
    for row in _rows(directory / BEHAVIOR_LOG_FILENAME):
        options = []
        while row.get(f"shape_{len(options)}"):
            options.append([int(row[f"{name}_{len(options)}"]) for name in _FEATURES])
        if options:
            trials[int(row["trial_num"])] = options

    # A normal exit during the final trial can precede its behavior row.
    for row in _rows(directory / MESSAGE_LOG_FILENAME):
        match = re.match(r"trial_loaded trial_num=(\d+) trial_option_meta=(\[.*?\])(?=\s|$)", row["message"])
        if match and int(match[1]) not in trials:
            trials[int(match[1])] = [list(option) for option in ast.literal_eval(match[2])]

    for row in _rows(directory / EVENT_LOG_FILENAME):
        match = re.fullmatch(r"option_([1-9]\d*)_on", row["event"])
        if not match and row["event"] != "options_on":
            continue
        options = trials.get(int(row["trial_num"]))
        if not options or (match and int(match[1]) > len(options)):
            raise ValueError(f"Missing identity for trial {row['trial_num']} {row['event']} in {directory}")
        if match:
            yield options[int(match[1]) - 1]
        else:
            yield from options  # simultaneous, ungated presentation


def _completed_replays(directory, pool):
    consumed = set()
    for row in _rows(directory / BEHAVIOR_LOG_FILENAME):
        if row.get("completed") != "1" or row.get("is_re_presentation") != "1":
            continue
        index = int(row["re_presentation_index"])
        option = [int(row[f"{name}_0"]) for name in _FEATURES]
        if index in consumed or not 0 <= index < len(pool) or pool[index] != option:
            raise ValueError(f"Invalid completed replay index {index} in {directory}")
        consumed.add(index)
    return consumed


def finish_block(task: str, config: dict, state: dict, directory: Path, *, working_dir: Path) -> bool:
    """Commit only logged exposures or successful replays, once per block."""
    if "re_presentation_info" in config:
        return False
    pool = state.get(STATE_KEY, [])
    if task == "active_foraging" and config.get("add_re_present_stimuli"):
        added = list(_shown_options(directory))
        _validate_options(added, config)
        if added:
            if pool:
                _check_space(config, state.get(SPACE_KEY), working_dir)
            else:
                source = _stimulus_space(config, working_dir)
                if source is not None:
                    state[SPACE_KEY] = source
        # Keep duplicate exposures: each contributes one draw to the empirical distribution.
        state[STATE_KEY] = pool + added
        config["re_presentation_info"] = {"num_added": len(added), "remaining": len(pool) + len(added)}
    elif task == "rsvp" and config.get(STATE_KEY):
        if config[STATE_KEY] != pool:
            raise ValueError("RSVP replay pool changed during the block")
        consumed = _completed_replays(directory, pool)
        state[STATE_KEY] = [item for i, item in enumerate(pool) if i not in consumed]
        if not state[STATE_KEY]:
            state.pop(SPACE_KEY, None)
        config["re_presentation_info"] = {"num_consumed": len(consumed), "remaining": len(pool) - len(consumed)}
    else:
        return False
    return True


class RSVPSampler:
    """The trial worker reserves shuffled entries. Only finish_block consumes them."""

    def __init__(self, config):
        self.probability = replay_probability(config)
        self.pool = config.get(STATE_KEY, []) if self.probability else []
        _validate_options(self.pool, config)
        if self.pool:
            _check_space(config, config.get(SPACE_KEY), Path.cwd())
        seed = config.get("seed")
        self.rng = random.Random(None if seed is None else f"rsvp-replay:{seed}")
        self.order = list(range(len(self.pool)))
        self.rng.shuffle(self.order)

    def __call__(self, trial_idx, worker_config):
        index = self.order.pop() if self.order and self.rng.random() < self.probability else None
        option = tuple(self.pool[index]) if index is not None else None
        trial = generate_sampled_trial(trial_idx, worker_config, forced_option=option)
        trial["re_presentation_index"] = index
        trial["re_presentation_fallback"] = bool(self.pool and not self.order and index is None)
        return trial
