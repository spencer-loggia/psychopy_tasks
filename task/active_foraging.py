"""
Active foraging task.

- Loads a color palette TSV (ID, R, G, B) where the first data row is the
  background gray and the remaining rows are color definitions
- Loads a shape-definition TSV (ID, PATH) where PATH must point to an SVG
- Builds shape-color pairs (shape_id, color_id) and rasterizes SVGs recolored
  to each color at `image_size`.
- Each trial presents a cue, the available options, a choice period, the
  resulting reward or timeout, and an inter-trial interval (`iti`).

Config keys required/additional:
- colors_tsv: path to TSV file with ID, R, G, B
- shapes_tsv: path to TSV file with ID, PATH (SVG)
- image_size: [W, H]
- display_margin: full-image clearance in pixels; scalar or [left, right, top, bottom]
- num_afc, n, duration, isi, iti, choice_time, dot_size, dot_color, init_dot_color
- reference (optional): enabled (default false), ref_prob per attempt, definition CSV of zero-based
  base pairs and optional zero-based luminance_levels
- initiation_cue_center_position, initiation_cue_style, hold_before_choice,
  hold_cue_to_init_time_s
- choice_period_idicator_tone: optional 50 ms buzzer pulse at choice onset (default false)
- choice_delay: seconds or a list of seconds sampled per attempt (null/None means zero)
- isi: inter-offer gap in seconds or a list of seconds sampled per attempt
- dot_interval: the pre-offer dot interval, independently sampled from a list or
  linked to the current ISI draw with "isi" (default)
- pump_delay_time: delay in seconds between a rewarded choice and the first pump pulse
- inter_pump_interval: optional delay in seconds between pump pulses; defaults to pump_pulse_time_seconds
- The reward interval reserves the longest configured pump train for every non-timeout
  outcome. A timeout replaces that interval; the full ITI follows either interval.
- sync_pin is a Raspberry Pi BCM GPIO pin; pump_pin and buzz_pin are
  DAQC2 DOUT bits on the Pi-Plate.

"""
import argparse
import json
import os
import sys
import time
import random
import threading
import traceback
from pathlib import Path
from typing import Tuple, Optional, List, Dict, Any, Mapping
import pandas as pd

from psychopy import logging as pylogging, event

_project_root = Path(__file__).resolve().parents[1]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from bin import utils
from bin.affinity import (
    build_main_and_worker_affinity_plan,
    describe_cpu_set,
    set_process_cpu_affinity,
)
from bin.daqc2_outputs import DAQC2DigitalOutputs
from bin.choice_tone import ChoicePeriodTone, validate_choice_tone
from bin.afc_geometry import (
    DisplayMargin,
    normalize_placement_distribution,
    prepare_afc_placement,
)
from bin.afc_stimuli import (
    generate_sampled_trial as _generate_active_foraging_trial,
    decode_sampled_trial as _decode_trial_payload,
    luminance_probabilities,
    render_afc_stimuli,
    validate_luminance_levels,
)
from bin.foraging_references import (
    ReferenceGrid, ReferenceSchedule, plan_references, reference_luminance_levels, reference_probability,
)
from bin.frame_timing import (
    DEFAULT_FLIP_SUBMISSION_LEAD_FRACTION,
    plan_frame_duration,
    validate_requested_durations,
    wait_until,
)
from bin.eye_tracking_config import load_eye_tracking_settings
from bin.dot_fixation import (
    DotFixationGate, validate_dot_fixation_config,
    FIXATION_ACCEPT_FRACTION, FIXATION_RADIUS_EPSILON_PX,
)
from bin.touch_input import (
    AFC_HOLD_CONFIRMATION_WINDOW_S, AFC_HOLD_MAX_BREAK_S,
    AFC_INPUT_POLL_INTERVAL_S, AFC_TOUCH_ACQUIRE_WINDOW_S,
)
from bin.pump_control import PumpPulseControl
from bin.logger import EXACT_SESSION_DIR_ENV, SessionLogBundle, option_position_columns, option_position_values
from bin.automatic_recalibration import OffsetRecalibration, poll_manual_recalibration
from bin.network_events import load_network_event_settings
from bin.task_lifecycle import USER_EXIT_CODE
import numpy as np
from bin.config import choice_delay_values, isi_values, load_config, resolve_subject_mapped_value, validate_config, validate_sync_override
from bin.initiation import INITIATION_CONFIG_KEYS, initiation_cue_position, resolve_initiation_config
from bin.screen import (
    ExperimenterPreview,
    describe_screen,
    load_screen_config,
    oriented_size,
    resolve_scene_size,
    set_window_mouse_visible,
    software_stimulus_rotation,
)
from interface.rig_mode import IS_RIG_ENV_VAR, experimenter_cursor_visible_for_touchscreen
from task.active_foraging_timing import (
    duration_requires_visible_phase,
    reward_interval_duration,
    run_outcome_interval,
    validate_duration_for_presentation_mode,
)


INITIATION_CUE_SIZE_PX = 300
INITIATION_HITBOX_SIZE_PX = 350
INITIATION_HITBOX_SCALE = INITIATION_HITBOX_SIZE_PX / INITIATION_CUE_SIZE_PX


def _build_behavior_fieldnames(num_afc: int) -> List[str]:
    fieldnames = ["trial_num", "pump_pulse_time", "fixation_window_radius", "min_center_distance_px", "choice_delay_s",
                  "isi_s", "scheduled_isi_s", "isi_frames",
                  "dot_interval_s", "scheduled_dot_interval_s", "dot_interval_frames",
                  "initiation_task_time_ns", "initiation_cue_release_task_time_ns", "trial_status", "outcome_status"]
    for opt_idx in range(int(num_afc)):
        fieldnames.extend([
            f"shape_{opt_idx}", f"color_{opt_idx}", f"lum_{opt_idx}",
            *option_position_columns(opt_idx),
        ])
    fieldnames.extend(
        [
            "choice_made_index",
            "choice_made_color",
            "choice_made_shape",
            "choice_made_lum",
            "reward_level",
            "choice_touch_x",
            "choice_touch_y",
            "choice_reaction_time",
            "main_display_transition_count",
            "main_display_transition_misses",
            "main_display_max_transition_error_s",
        ]
    )
    return fieldnames


def parse_args():
    def dot_interval_argument(value):
        return value if value == "isi" else float(value)

    p = argparse.ArgumentParser(description="Active foraging task")
    p.add_argument(
        "--config",
        required=True,
        help="Path to JSON config file. CLI overrides non-map config keys.",
    )
    p.add_argument(
        "--colors_tsv",
        help=(
            "Path to color TSV (overrides config). First data row is background gray; "
            "remaining rows are ordered color definitions."
        ),
    )
    p.add_argument("--shapes_tsv", help="Path to shapes TSV (overrides config)")
    p.add_argument("--n", type=int, default=None, help="Number of completed trials with a registered choice (overrides config n)")
    p.add_argument("--num_afc", type=int, default=None, help="Number of options per trial")
    p.add_argument(
        "--duration",
        type=float,
        default=None,
        help=(
            "Stimulus duration (s). Must be positive when sequential=true or "
            "is_memory=true; must be 0 when both are false."
        ),
    )
    p.add_argument("--choice_time", type=float, default=None, help="Choice display duration (s)")
    p.add_argument("--choice_delay", type=float, nargs="+", metavar="SECONDS",
                   help="One delay after the last stimulus or several to sample per trial")
    p.add_argument(
        "--iti",
        "--ibi",
        dest="iti",
        type=float,
        default=None,
        help="Inter-trial interval (s); --ibi is a deprecated compatibility alias",
    )
    p.add_argument("--isi", type=float, nargs="+", metavar="SECONDS",
                   help="Inter-offer gap in seconds, or several values to sample per trial")
    p.add_argument("--dot_interval", type=dot_interval_argument, nargs="+", metavar="SECONDS",
                   help="Pre-offer dot duration in seconds, several values to sample, or 'isi' to link the draws")
    p.add_argument("--dot_size", type=int, default=None, help="Dot size in pixels")
    p.add_argument("--dot_color", type=int, nargs=3, default=None, help="Persistent dot RGB color 0-255")
    p.add_argument("--init_dot_color", type=int, nargs=3, default=None, help="Init pre-stimulus dot RGB color 0-255")
    p.add_argument("--output_dir", default=None, help="Output dir for logs")
    p.add_argument("--subject", default=None, help="Current subject name")
    p.add_argument("--seed", type=int, default=None, help="Random seed")
    p.add_argument("--fullscreen", action="store_true", default=None, help="Fullscreen")
    p.add_argument("--win_size", type=int, nargs=2, default=None, help="Window size when not fullscreen")
    p.add_argument("--image_size", type=int, nargs=2, default=None, help="Raster draw size (W H)")
    p.add_argument("--debug", action="store_true", default=None, help="Enable debug outputs (write debug images to logs/)")
    p.add_argument("--self_initiation", action="store_true", default=None, help="Require participant to self-initiate each trial by clicking an onset cue")
    p.add_argument("--fixation_size", type=int, help=argparse.SUPPRESS)  # Legacy launchers, ignored.
    p.add_argument("--fixed_positions", action="store_true", default=None, help="Fix option positions to evenly spaced locations on the stimulus circle")
    p.add_argument("--placement_distribution", choices=("circle", "uniform"), default=None, help="Option placement: circle (default) or uniform over the allowed screen area")
    p.add_argument("--center_point", type=int, nargs=2, default=None, help="Stimulus circle center in participant-centered pixels: X right, Y up; 0 0 is screen center")
    p.add_argument("--stim_range_radius", type=int, default=None, help="Stimulus circle radius in pixels")
    p.add_argument("--display_margin", type=float, nargs="+", metavar="PX", default=None,
                   help="Full-image clearance in participant pixels: one value or left right top bottom (default: 0)")
    p.add_argument("--is_memory", action="store_true", default=None, help="If set, items are removed and replaced by dots for the choice period (memory task). If not set, config value or default True is used")
    p.add_argument("--sequential", action="store_true", default=None, help="Present stimuli sequentially (one at a time). If not set, config value or default True is used")
    p.add_argument("--refresh_rate", type=float, default=None, help="Override detected display refresh rate (Hz); skip auto-detection if provided")
    p.add_argument("--touchscreen", action="store_true", default=None, help="Enable touchscreen mode (hide mouse cursor)")
    p.add_argument("--raspi", action="store_true", default=None, help="Enable DAQC2 DOUT pump/buzzer outputs")
    p.add_argument("--sync_pin", type=int, default=None, help="GPIO pin for display-synchronized sync bar signals (BCM numbering)")
    p.add_argument("--daq_address", type=int, default=None, help="DAQC2plate address for pump/buzzer DOUT outputs")
    p.add_argument("--pump_pin", type=int, default=None, help="DAQC2 DOUT bit for pump reward delivery (0-7)")
    p.add_argument("--buzz_pin", type=int, default=None, help="DAQC2 DOUT bit for timeout buzzer (0-7)")
    p.add_argument(
        "--pump_delay_time",
        type=float,
        default=None,
        help="Delay in seconds between a rewarded choice and the first pump pulse",
    )
    p.add_argument("--pump_pulse_time_seconds", type=float, default=None, help="Duration of pump pulse in seconds")
    p.add_argument(
        "--inter_pump_interval",
        type=float,
        default=None,
        help="Delay in seconds between pump pulses; defaults to pump_pulse_time_seconds",
    )
    p.add_argument("--timeout_duration_seconds", type=float, default=None, help="Duration of timeout period in seconds")
    p.add_argument("--n_colors", type=int, default=None, help="Expected number of base colors (excluding luminance levels)")
    p.add_argument("--n_shapes", type=int, default=None, help="Expected number of shapes")
    p.add_argument("--n_lum_levels", type=int, default=None, help="Expected number of luminance levels per base color")
    p.add_argument("--use_luminance_levels", type=int, nargs="+", help="Allowed zero-based luminance indices for ordinary options")
    p.add_argument("--buffer_len_trials", type=int, default=None, help="How many upcoming trials to keep buffered in a background process")
    p.add_argument("--stroke_width", type=float, default=None, help="Optional SVG stroke width override in output pixels")
    p.add_argument("--stroke_color", type=int, nargs=3, default=None, help="Optional SVG stroke RGB override 0-255")
    p.add_argument("--stroke_linejoin", default=None, help="Optional SVG stroke-linejoin override: miter, round, or bevel")
    p.add_argument("--stroke_linecap", default=None, help="Optional SVG stroke-linecap override: butt, round, or square")
    p.add_argument("--main_screen", default=None, help="Main task screen index or output name")
    p.add_argument("--experimenter_screen", default=None, help="Experimenter screen index or output name")
    args = p.parse_args()
    if args.choice_delay and len(args.choice_delay) == 1:
        args.choice_delay = args.choice_delay[0]
    if args.isi and len(args.isi) == 1:
        args.isi = args.isi[0]
    if args.dot_interval:
        if len(args.dot_interval) == 1:
            args.dot_interval = args.dot_interval[0]
        elif "isi" in args.dot_interval:
            p.error("--dot_interval accepts 'isi' as a single value")
    if args.display_margin is not None:
        if len(args.display_margin) not in (1, 4):
            p.error("--display_margin requires one value or four values: left right top bottom")
        if len(args.display_margin) == 1:
            args.display_margin = args.display_margin[0]
    return args


def run_task(
    colors_tsv: str,
    shapes_tsv: str,
    n_trials: int,
    num_afc: int,
    duration: float,
    choice_time: float,
    iti: float,
    isi: float | list[float],
    init_dot_color: Optional[Tuple[int, int, int]],
    dot_size: int,
    dot_color: Tuple[int, int, int],
    output_dir: str,
    subject: str,
    freq_space_tsv: Mapping[str, str],
    reward_space_tsv: Mapping[str, str],
    seed: Optional[int] = None,
    fullscreen: bool = True,
    win_size: Optional[Tuple[int, int]] = None,
    image_size: Optional[Tuple[int, int]] = None,
    debug: bool = False,
    self_initiation: bool = False,
    initiation_cue_center_position: Optional[Tuple[float, float]] = None,
    initiation_cue_style: str = "checker",
    hold_before_choice: bool = False,
    hold_cue_to_init_time_s: float = 0.0,
    fixation_size: Optional[int] = None,  # Accepted for legacy callers only.
    refresh_rate: Optional[float] = None,
    touchscreen: bool = False,
    raspi: bool = False,
    sync_pin: Optional[int] = 18,
    sync_bar: Optional[Dict[str, Any]] = None,
    daq_address: int = 0,
    daq_module_name: str = "piplates.DAQC2plate",
    pump_pin: int = 0,
    buzz_pin: int = 1,
    fixed_positions: bool = False,
    placement_distribution: str = "circle",
    center_point: Optional[Tuple[float, float]] = None,
    stim_range_radius: Optional[float] = None,
    sequential: bool = True,
    is_memory: bool = True,
    pump_delay_time: float = 0.0,
    pump_pulse_time_seconds: float = 0.25,
    inter_pump_interval: Optional[float] = None,
    timeout_duration_seconds: float = 3.0,
    reward_to_pulse_map: Optional[Dict[str, int]] = None,
    reward_to_timeout_map: Optional[Dict[str, int]] = None,
    n_colors_expected: Optional[int] = None,
    n_shapes_expected: Optional[int] = None,
    n_lum_levels: Optional[int] = None,
    config_name: Optional[str] = None,
    buffer_len_trials: int = 5,
    stroke_width: Optional[float] = None,
    stroke_color: Optional[Tuple[int, int, int]] = None,
    stroke_linejoin: Optional[str] = None,
    stroke_linecap: Optional[str] = None,
    screen_config: Optional[Dict[str, Any]] = None,
    eye_tracking_config=None,
    display_margin: DisplayMargin = 0.0,
    wait_for_saccade_on_dot: bool = False,
    saccade_wait_timeout_s: Optional[float] = 1.0,
    fixation_criteria_s: float = 0.1,
    fixation_window_radius: float = 150.0,
    choice_period_idicator_tone: bool = False,
    require_saccade_to_all_options: bool = True,
    network_events_config=None,
    block_context_symbol=None,
    choice_delay: Optional[float | list[float]] = None,
    reference: Optional[dict] = None,
    reference_info: Optional[dict] = None,
    use_luminance_levels: Optional[list[int]] = None,
    sync_override: bool = False,
    luminance_level_dist: Optional[list[float]] = None,
    dot_interval: float | list[float] | str = "isi",
):
    validate_choice_tone(choice_period_idicator_tone)
    validate_sync_override(sync_override)
    ref_prob = reference_probability(reference)
    n_lum_levels = 1 if n_lum_levels is None else int(n_lum_levels)
    ordinary_levels = (
        tuple(range(n_lum_levels)) if use_luminance_levels is None else
        validate_luminance_levels(use_luminance_levels, n_lum_levels, field="use_luminance_levels")
    )
    ordinary_probs = luminance_probabilities(luminance_level_dist, n_lum_levels, levels=ordinary_levels)
    reference_levels = reference_luminance_levels(
        reference, n_lum_levels, default_levels=ordinary_levels,
    ) if ref_prob else None
    reference_probs = ordinary_probs if ref_prob and "luminance_levels" not in reference else None
    delays = choice_delay_values(choice_delay)
    intervals = isi_values(isi)
    dot_linked_to_isi = dot_interval == "isi"
    dot_intervals = intervals if dot_linked_to_isi else isi_values(dot_interval, field="dot_interval")
    # Keep the timing draws independent from each other and from stimulus placement and selection.
    delay_rng = random.Random(None if seed is None else f"choice-delay:{seed}")
    isi_rng = random.Random(None if seed is None else f"isi:{seed}")
    dot_rng = random.Random(None if seed is None else f"dot-interval:{seed}")
    placement_distribution = normalize_placement_distribution(placement_distribution)
    validate_dot_fixation_config(
        wait_for_saccade_on_dot,
        isi=min(dot_intervals),
        eye_tracking_enabled=eye_tracking_config is not None,
        saccade_wait_timeout_s=saccade_wait_timeout_s,
        fixation_criteria_s=fixation_criteria_s,
        fixation_window_radius=fixation_window_radius,
        require_saccade_to_all_options=require_saccade_to_all_options,
        sequential=sequential,
        interval_field="isi" if dot_linked_to_isi else "dot_interval",
    )
    dot_fixation_gate = (
        DotFixationGate(
            eye_tracking_config,
            fixation_criteria_s=fixation_criteria_s,
            fixation_window_radius=fixation_window_radius,
            sustained=bool(sequential),
        )
        if wait_for_saccade_on_dot else None
    )
    recalibration = dot_fixation_gate.recalibration if dot_fixation_gate is not None else None
    if recalibration is None and eye_tracking_config is not None:
        recalibration = OffsetRecalibration(
            eye_tracking_config.calibration, max_gap_s=eye_tracking_config.uart.max_sample_age_s,
        )
    resolved_subject = "" if subject is None else str(subject).strip()
    freq_space_tsv = resolve_subject_mapped_value(
        freq_space_tsv,
        subject=resolved_subject,
        field_name="freq_space_tsv",
    )
    reward_space_tsv = resolve_subject_mapped_value(
        reward_space_tsv,
        subject=resolved_subject,
        field_name="reward_space_tsv",
    )

    # Set debug flag before rasterization if requested
    utils.set_debug(debug)

    if seed is not None:
        random.seed(seed)

    pump_control = PumpPulseControl(
        pump_pulse_time_seconds,
        fixation_window_radius=fixation_window_radius if wait_for_saccade_on_dot else None,
    )
    inter_pump_interval_seconds = float(
        pump_pulse_time_seconds if inter_pump_interval is None else inter_pump_interval
    )
    reward_interval_s = reward_interval_duration(
        pump_delay_time=pump_delay_time,
        pump_pulse_time_seconds=pump_pulse_time_seconds,
        inter_pump_interval=inter_pump_interval_seconds,
        reward_to_pulse_map=reward_to_pulse_map,
    )
    if raspi:
        DAQC2DigitalOutputs.validate_address(int(daq_address))
        DAQC2DigitalOutputs.validate_bit(int(pump_pin))
        DAQC2DigitalOutputs.validate_bit(int(buzz_pin))
        if int(pump_pin) == int(buzz_pin):
            raise ValueError("pump_pin and buzz_pin must refer to different DAQC2 DOUT bits")

    colors = utils.load_color_palette(Path(colors_tsv))
    shapes = utils.load_shape_definitions(Path(shapes_tsv))

    # First row of colors_tsv is reserved for background gray.
    bg, colors = utils.split_background_from_palette(colors)

    resolved_config_name = str(config_name).strip() if config_name else "active_foraging"
    behavior_fieldnames = _build_behavior_fieldnames(num_afc)
    if ref_prob:
        behavior_fieldnames.extend(["is_catch_trial", "reference_set_id"])
    session_logs = SessionLogBundle(
        network_events_config=network_events_config,
        eye_tracking_config=eye_tracking_config,
        on_eye_state=dot_fixation_gate.observe if dot_fixation_gate is not None else None,
        eye_recalibration=recalibration,
        output_root=output_dir,
        task_name="active_foraging",
        config_name=resolved_config_name,
        behavior_fieldnames=behavior_fieldnames,
        auto_flush=False,
        live_settings=pump_control.settings if pump_control is not None else None,
    )
    logger = session_logs.event_logger
    msg_logger = session_logs.message_logger
    behavior_logger = session_logs.behavior_logger
    if behavior_logger is None:
        raise RuntimeError("active_foraging requires a behavior logger")

    msg_logger.log(
        "INFO",
        (
            f"session_start task=active_foraging config_name={resolved_config_name} "
            f"subject={resolved_subject or 'not_set'} session_dir={session_logs.session_dir}"
        ),
    )

    try:
        validate_duration_for_presentation_mode(
            duration,
            sequential=bool(sequential),
            is_memory=bool(is_memory),
        )
        validate_requested_durations(
            {"choice_time": choice_time, "iti": iti,
             "timeout_duration_seconds": timeout_duration_seconds},
            positive={"choice_time"},
            context="active_foraging",
        )
    except ValueError as exc:
        msg_logger.log("ERROR", str(exc))
        raise

    affinity_plan = build_main_and_worker_affinity_plan(main_core=0)
    main_cpu_affinity = affinity_plan.get("main_cpu_affinity")
    worker_cpu_affinity = affinity_plan.get("worker_cpu_affinity")
    parent_staged_off_main_core = False
    if affinity_plan.get("supported"):
        msg_logger.log(
            "INFO",
            (
                "cpu_affinity_plan "
                f"current=[{describe_cpu_set(affinity_plan['current_affinity'])}] "
                f"main=[{describe_cpu_set(main_cpu_affinity)}] "
                f"workers=[{describe_cpu_set(worker_cpu_affinity) if worker_cpu_affinity else ''}]"
            ),
        )
        if affinity_plan.get("warning"):
            msg_logger.log("WARN", str(affinity_plan["warning"]))
        if worker_cpu_affinity:
            staged_ok, staged_detail = set_process_cpu_affinity(worker_cpu_affinity)
            if staged_ok:
                parent_staged_off_main_core = True
                msg_logger.log("INFO", f"cpu_affinity_spawn_phase {staged_detail}")
            else:
                msg_logger.log("WARN", f"cpu_affinity_spawn_phase_failed {staged_detail}")
    else:
        msg_logger.log("WARN", f"cpu_affinity_unavailable {affinity_plan.get('reason')}")

    # Keep TSV order (do not sort): color ordering defines luminance grouping.
    # `colors` excludes the first TSV row, which is used as background.
    color_ids = list(colors.keys())
    shape_ids = list(shapes.keys())

    n_color_defs = len(color_ids)
    n_shape_defs = len(shape_ids)

    # Resolve expected dimensions (supports legacy configs by inferring when omitted)
    if n_shapes_expected is None:
        n_shapes_expected = n_shape_defs
    if n_colors_expected is None:
        if n_color_defs % n_lum_levels != 0:
            raise ValueError(
                f"Cannot infer n_colors: color definitions={n_color_defs} not divisible by n_lum_levels={n_lum_levels}"
            )
        n_colors_expected = n_color_defs // n_lum_levels

    n_colors_expected = int(n_colors_expected)
    n_shapes_expected = int(n_shapes_expected)

    if n_colors_expected <= 0 or n_shapes_expected <= 0 or n_lum_levels <= 0:
        raise ValueError("n_colors, n_shapes, and n_lum_levels must all be positive integers")

    expected_color_defs = n_colors_expected * n_lum_levels
    if n_color_defs != expected_color_defs:
        raise ValueError(
            (
                f"colors_tsv has {n_color_defs} color definitions after background row; "
                f"expected n_colors*n_lum_levels={n_colors_expected}*{n_lum_levels}={expected_color_defs}"
            )
        )
    if n_shape_defs != n_shapes_expected:
        raise ValueError(
            f"shapes_tsv has {n_shape_defs} definitions, expected n_shapes={n_shapes_expected}"
        )

    # color_ids are ordered in TSV as:
    # (color_1_lum_1,...,color_n_lum_1),...,(color_1_lum_L,...,color_n_lum_L)
    # Build [lum_idx, base_color_idx] -> color_id table.
    color_id_matrix = np.array(color_ids, dtype=int).reshape((n_lum_levels, n_colors_expected))

    # Base pairs (shape_idx, base_color_idx) are what freq/reward spaces index.
    base_pairs: List[Tuple[int, int]] = []
    for shape_idx in range(n_shapes_expected):
        for color_idx in range(n_colors_expected):
            base_pairs.append((shape_idx, color_idx))

    # All displayable full pairs (shape_id, color_id including luminance)
    all_pairs: List[Tuple[int, int]] = []
    for sid in shape_ids:
        for cid in color_ids:
            all_pairs.append((sid, cid))

    if num_afc < 1:
        raise ValueError("num_afc must be >= 1")
    if num_afc > len(base_pairs):
        raise ValueError("num_afc cannot be larger than the number of available base color-shape pairs")

    # Expected number of color-shape pairs for validation
    expected_len = n_colors_expected * n_shapes_expected

    # Both the CSV and the worker use shape-major, color-fastest order.
    if ref_prob:
        if not reference_info or not os.environ.get(EXACT_SESSION_DIR_ENV):
            # The launcher already validated its block. Standalone runs must
            # check their effective CLI settings against any saved weights.
            reference_info = plan_references(dict(
                reference=reference, reference_info=reference_info, num_afc=num_afc, seed=seed,
                n_shapes=n_shapes_expected, n_colors=n_colors_expected, n_lum_levels=n_lum_levels,
                subject=resolved_subject, freq_space_tsv={resolved_subject: freq_space_tsv},
            ), None, Path.cwd())
        correction = reference_info["frequency_correction"]
        flat_probs = np.asarray(correction["corrected_probabilities"], dtype=float)
        if (flat_probs.shape != (expected_len,) or not np.isfinite(flat_probs).all()
                or (flat_probs < 0).any() or not np.isclose(flat_probs.sum(), 1.0)):
            raise ValueError("Invalid corrected reference probabilities")
        msg_logger.log("INFO", f"reference_frequency_correction source={freq_space_tsv} "
                       f"total_variation_distance={correction['total_variation_distance']:.9g}")
    else:
        # Disabled variants always use their own original subject map.
        freq_path = Path(freq_space_tsv)
        if not freq_path.exists():
            raise FileNotFoundError(f"freq_space_tsv not found: {freq_space_tsv}")
        flat_probs = pd.read_csv(freq_path).iloc[:, 0].to_numpy(dtype=float)
        if len(flat_probs) != expected_len:
            raise ValueError(
                f"freq_space has {len(flat_probs)} entries but expected n_colors*n_shapes={expected_len}"
            )
        total = float(flat_probs.sum())
        if total <= 0.0:
            msg_logger.log("WARN", "freq_space sums to zero; using uniform distribution")
            flat_probs = np.full(expected_len, 1.0 / expected_len)
        else:
            flat_probs = np.clip(flat_probs / total, 0.0, None)
        msg_logger.log("INFO", f"Loaded freq_space from {freq_space_tsv} (sum={total:.6f})")
    flat_probs = flat_probs / flat_probs.sum()
    total_nonzero = np.count_nonzero(flat_probs)

    # Load reward space (maps each color-shape pair to a reward level)
    # Initialize default: all pairs have reward 0
    reward_map: Dict[Tuple[int, int], int] = {}
    for pair in all_pairs:
        reward_map[pair] = 0
    
    reward_path = Path(reward_space_tsv)
    if not reward_path.exists():
        raise FileNotFoundError(f"reward_space_tsv not found: {reward_space_tsv}")
    reward_df = pd.read_csv(reward_path)
    reward_flat = reward_df.iloc[:, 0].values
    if len(reward_flat) != expected_len:
        raise ValueError(
            f"reward_space has {len(reward_flat)} entries but expected n_colors*n_shapes={n_colors_expected}*{n_shapes_expected}={expected_len}"
        )
    reward_matrix = reward_flat.reshape((n_shapes_expected, n_colors_expected)).T

    for shape_idx, sid in enumerate(shape_ids):
        for color_idx in range(n_colors_expected):
            reward_level = int(reward_matrix[color_idx, shape_idx])
            for lum_idx in range(n_lum_levels):
                cid = int(color_id_matrix[lum_idx, color_idx])
                reward_map[(sid, cid)] = reward_level

    unique_rewards = set(reward_map.values())
    if reward_to_pulse_map is not None:
        pulse_keys = set(int(k) for k in reward_to_pulse_map.keys())
        if not unique_rewards.issubset(pulse_keys):
            missing = unique_rewards - pulse_keys
            raise ValueError(f"reward_space contains reward levels {missing} not defined in reward_to_pulse_map")
    if reward_to_timeout_map is not None:
        timeout_keys = set(int(k) for k in reward_to_timeout_map.keys())
        if not unique_rewards.issubset(timeout_keys):
            missing = unique_rewards - timeout_keys
            raise ValueError(f"reward_space contains reward levels {missing} not defined in reward_to_timeout_map")

    msg_logger.log("INFO", f"Loaded reward_space from {reward_space_tsv}, unique rewards: {sorted(unique_rewards)}")

    # Prepare just the reference images once, outside time-sensitive trials.
    # Ordinary draws and their buffer are independent of actual reveal progress.
    references = None
    if ref_prob:
        references = ReferenceSchedule(
            reference_info, ref_prob=ref_prob, shape_ids=shape_ids, color_id_matrix=color_id_matrix,
            luminance_levels=reference_levels, luminance_probs=reference_probs,
        )
        reference_images = render_afc_stimuli(
            references.pairs, shapes=shapes, colors=colors, image_size=image_size, bg=bg,
            stroke_width=stroke_width, stroke_color=stroke_color,
            stroke_linejoin=stroke_linejoin, stroke_linecap=stroke_linecap,
        )
        msg_logger.log("INFO", "reference_info " + json.dumps({
            "ref_prob": ref_prob, "start_permutation": reference_info["start_permutation"],
            "start_position": reference_info["start_position"], "block_seed": reference_info["block_seed"],
            "luminance_seed": reference_info.get("luminance_seed", reference_info["block_seed"]),
            "luminance_levels": reference_levels,
            "luminance_probabilities": reference_probs,
        }))

    daqc2_outputs: Optional[DAQC2DigitalOutputs] = None
    pump_output_on = pump_output_off = buzzer_output_on = buzzer_output_off = None
    if raspi:
        try:
            daqc2_outputs = DAQC2DigitalOutputs(
                address=int(daq_address), module_name=str(daq_module_name),
            )
            daqc2_outputs.open()
            pump_output_on, pump_output_off = daqc2_outputs.bind_bit(int(pump_pin))
            buzzer_output_on, buzzer_output_off = daqc2_outputs.bind_bit(int(buzz_pin))
            pump_output_off()
            buzzer_output_off()
        except Exception as exc:
            msg_logger.log("ERROR", f"DAQC2 DOUT initialization failed: {exc}")
            for clear_output in (pump_output_off, buzzer_output_off):
                if clear_output is not None:
                    try:
                        clear_output()
                    except Exception:
                        pass
            session_logs.close()
            raise
        msg_logger.log("INFO", f"DAQC2 DOUT initialized address={int(daq_address)} "
                       f"pump_dout={int(pump_pin)} buzz_dout={int(buzz_pin)}")
    else:
        msg_logger.log("INFO", "raspi=False; pump/buzzer events represent simulated output")

    win, main_screen, experimenter_screen = utils.setup_task_window(
        screen_config,
        bg_rgb_255=bg,
        fullscreen=fullscreen,
        size=win_size,
        allow_same_screen=True,
    )
    try:
        msg_logger.log(
            "INFO",
            f"resolved_screens main={describe_screen(main_screen)} experimenter={describe_screen(experimenter_screen)}",
        )
    except Exception:
        pass

    def _close_display_and_logs():
        try:
            utils.close_task_window(win)
        except Exception:
            pass
        try:
            session_logs.close()
        except Exception:
            pass

    # Window placement has already been resolved and strictly verified by the
    # shared task-window path above.
    is_rig_raw = os.environ.get(IS_RIG_ENV_VAR)
    experimenter_mouse_visible = experimenter_cursor_visible_for_touchscreen(
        touchscreen=bool(touchscreen),
        is_rig=is_rig_raw,
    )
    experimenter_preview = None
    if touchscreen:
        set_window_mouse_visible(win, False)
    # Measure the isolated main window before starting the experimenter process.
    fps, frame_dur = utils.resolve_frame_rate(
        win,
        refresh_rate,
        msg_logger=msg_logger,
        context="active_foraging",
    )
    minimum_dot_frames = int(dot_fixation_gate is not None)
    isi_plans = {
        value: plan_frame_duration(value, fps, minimum_frames=minimum_dot_frames if dot_linked_to_isi else 0)
        for value in dict.fromkeys(intervals)
    }
    dot_plans = isi_plans if dot_linked_to_isi else {
        value: plan_frame_duration(value, fps, minimum_frames=minimum_dot_frames)
        for value in dict.fromkeys(dot_intervals)
    }
    main_scene_size = resolve_scene_size(
        main_screen,
        fullscreen=bool(fullscreen),
        requested_size=win_size,
        realized_size=tuple(win.size),
    )
    stimulus_rotation_degrees = software_stimulus_rotation(main_screen.rotation)
    subject_scene_size = oriented_size(
        main_scene_size,
        stimulus_rotation_degrees,
    )
    try:
        # Prepare participant-space geometry once; the display adapter alone
        # handles native framebuffer orientation.
        placement = prepare_afc_placement(
            fixed_positions=fixed_positions,
            num_afc=num_afc,
            center_point=center_point if placement_distribution == "circle" else None,
            stim_range_radius=stim_range_radius,
            stim_size=image_size,
            effective_win_size=subject_scene_size,
            display_margin=display_margin,
            placement_distribution=placement_distribution,
            choice_hitbox_scale=1.25 if touchscreen else 1.0,
            initiation_cue_position_px=initiation_cue_center_position or (0, 0),
            fixed_layout_rotation_degrees=stimulus_rotation_degrees,
        )
        reference_grid = ReferenceGrid(placement) if references is not None else None
        if dot_fixation_gate is not None:
            validate_radius = (reference_grid or placement).validate_gaze_radius
            validate_radius(fixation_window_radius)
            pump_control.settings.request_validators["fixation_window_radius"] = validate_radius
        elif reference_grid is not None:
            reference_grid.prepare(0.0)
    except ValueError as exc:
        msg_logger.log("ERROR", str(exc))
        _close_display_and_logs()
        raise

    if experimenter_screen is not None:
        experimenter_preview = ExperimenterPreview(
            experimenter_screen,
            eye_tracking_shared=session_logs.eye_tracking_preview,
            pump_control=pump_control,
            task_label=resolved_config_name,
            subject=resolved_subject or "(not set)",
            current_trial_num=1,
            total_trials=n_trials,
            start_perf_s=time.perf_counter(),
            update_interval_s=0.1,
            preserve_scene_transitions=True,
            mouse_visible=experimenter_mouse_visible,
        )
        utils.verify_task_window_vblank(win)
    if touchscreen:
        try:
            exp_cursor_state = "none"
            if experimenter_preview is not None:
                exp_cursor_state = "visible" if experimenter_mouse_visible else "hidden"
            msg_logger.log(
                "INFO",
                (
                    "touchscreen=True; main mouse cursor hidden "
                    f"experimenter_cursor={exp_cursor_state} "
                    f"{IS_RIG_ENV_VAR}={is_rig_raw if is_rig_raw is not None else 'unset'}"
                ),
            )
        except Exception:
            pass
    try:
        # Log global timing quantization once based on detected fps
        def _q(seconds: float, at_least_one: bool = False):
            plan = plan_frame_duration(
                seconds,
                fps,
                minimum_frames=1 if at_least_one else 0,
            )
            return plan.frame_count, plan.scheduled_s

        if duration_requires_visible_phase(
            sequential=bool(sequential),
            is_memory=bool(is_memory),
        ):
            dur_fr, dur_s = _q(duration, at_least_one=True)
        else:
            dur_fr, dur_s = (0, 0.0)
        isi_text = ", ".join(
            f"{plan.requested_s:.6f}s-> {plan.frame_count}fr({plan.scheduled_s:.6f}s)"
            for plan in isi_plans.values()
        )
        dot_text = ", ".join(
            f"{plan.requested_s:.6f}s-> {plan.frame_count}fr({plan.scheduled_s:.6f}s)"
            for plan in dot_plans.values()
        )
        ch_fr, ch_s = _q(choice_time, at_least_one=False)
        delay_plans = [plan_frame_duration(delay, fps) for delay in delays]
        delay_text = ", ".join(
            f"{plan.requested_s:.6f}s-> {plan.frame_count}fr({plan.scheduled_s:.6f}s)"
            for plan in delay_plans
        )
        iti_frames, iti_s = _q(iti, at_least_one=False)
        msg_logger.log(
            "INFO",
            (
                f"timing_quantization_global fps={fps:.6f} frame_dur_s={frame_dur:.9f} "
                f"duration={duration:.6f}s-> {dur_fr}fr({dur_s:.6f}s) "
                f"isi={isi_text} "
                f"dot_interval={dot_text} "
                f"choice_time={choice_time:.6f}s-> {ch_fr}fr({ch_s:.6f}s) "
                f"choice_delay={delay_text} "
                f"iti={iti:.6f}s-> {iti_frames}fr({iti_s:.6f}s)"
            ),
        )
    except Exception:
        pass
    session_logs.set_eye_tracking_screen(main_scene_size, stimulus_rotation_degrees)
    sync_display = utils.configure_sync_bar(
        win, sync_bar, sync_pin=sync_pin, event_logger=logger,
        block_context_symbol=block_context_symbol,
        session_logs=session_logs, screen_config=screen_config,
        experimenter_preview=experimenter_preview,
        rotation_degrees=stimulus_rotation_degrees,
        frame_duration_s=frame_dur, msg_logger=msg_logger, event_driven=sync_override,
        reset_random_on_task_flip=False,
    )
    trial_sync_active = sync_override and sync_display is not None
    if trial_sync_active:
        sync_display.set_intertrial_idle(True)
    reward_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    try:
        msg_logger.log(
            "INFO",
            f"resolved_main_scene_size native_size={main_scene_size[0]}x{main_scene_size[1]} "
            f"subject_size={subject_scene_size[0]}x{subject_scene_size[1]} "
            f"output_rotation={main_screen.rotation} stimulus_rotation_deg={stimulus_rotation_degrees} "
            f"fullscreen={int(bool(fullscreen))} requested_win_size={win_size} "
            f"realized_win_size={tuple(win.size)}",
        )
    except Exception:
        pass

    def _show_preview_idle() -> None:
        if experimenter_preview is None:
            return
        experimenter_preview.show_static_scene(
            bg_rgb_255=bg,
            main_size=subject_scene_size,
            images=[],
            dots=[],
            reward_counts=reward_counts,
            highlight_box=None,
            main_rotation_deg=0,
        )

    # If self-initiation requested, build an onset cue ImageStim via utility
    onset_stim = None
    pressed_onset_stim = None
    if self_initiation:
        onset_position = initiation_cue_position(
            initiation_cue_center_position, main_scene_size, stimulus_rotation_degrees,
        )
        onset_stim, pressed_onset_stim = utils.make_initiation_cue_stims(
            win,
            bg_rgb_255=bg,
            cue_color=init_dot_color if init_dot_color is not None else dot_color,
            style=initiation_cue_style,
            size_px=INITIATION_CUE_SIZE_PX,
            position=onset_position,
            ori=stimulus_rotation_degrees,
        )

    # Create background rectangle via utility
    bg_rect = utils.make_bg_rect(win, bg)
    _show_preview_idle()
    pylogging.console.setLevel(pylogging.CRITICAL)

    daq_output_lock = threading.Lock()

    def _set_daqc2_output(bit: int, active: bool, *, signal_name: str, context: str) -> None:
        if raspi and daqc2_outputs is not None:
            if signal_name == "pump":
                output_fn = pump_output_on if active else pump_output_off
            elif signal_name == "buzzer":
                output_fn = buzzer_output_on if active else buzzer_output_off
            else:
                output_fn = None
            if output_fn is None:
                return
            try:
                with daq_output_lock:
                    output_fn()
            except Exception as e:
                state = "on" if active else "off"
                msg_logger.log(
                    "ERROR",
                    (
                        f"Failed to turn {signal_name} {state} on DAQC2 "
                        f"DOUT{int(bit)} during {context}: {e}"
                    ),
                )
                raise

    def _set_pump_pin(value: int, *, context: str) -> None:
        _set_daqc2_output(pump_pin, bool(value), signal_name="pump", context=context)

    def _set_buzzer_pin(value: int, *, context: str) -> None:
        _set_daqc2_output(buzz_pin, bool(value), signal_name="buzzer", context=context)

    def _set_choice_buzzer(active):
        with daq_output_lock:
            if daqc2_outputs is not None:
                (buzzer_output_on if active else buzzer_output_off)()

    choice_tone = ChoicePeriodTone(_set_choice_buzzer) if choice_period_idicator_tone else None

    def _deliver_manual_reward() -> None:
        pulse_duration = max(0.0, float(pump_pulse_time_seconds))
        start_requested_perf = time.perf_counter_ns()
        _set_pump_pin(1, context="manual_reward")
        start_perf = time.perf_counter_ns()
        try:
            logger.log_signal(
                trial_num=None,
                event="pump_on",
                timestamp_perf_ns=start_perf,
                requested_timestamp_perf_ns=start_requested_perf,
                requested_duration=pulse_duration,
            )
            wait_until(time.perf_counter() + pulse_duration)
        finally:
            end_requested_perf = time.perf_counter_ns()
            _set_pump_pin(0, context="manual_reward")
            end_perf = time.perf_counter_ns()
            logger.log_signal(
                trial_num=None,
                event="pump_off",
                timestamp_perf_ns=end_perf,
                requested_timestamp_perf_ns=end_requested_perf,
            )

    def _poll_experimenter_controls(*, allow_manual_reward=True, service_sync=True) -> bool:
        if choice_tone is not None:
            choice_tone.flush_events(logger)
        if experimenter_preview is not None:
            experimenter_preview.poll_settings_keyboard()
        if service_sync:
            utils.service_sync_bar(win)
        poll_manual_recalibration(win, session_logs.eye_tracking, event=event,
                                  preview=experimenter_preview, message_logger=msg_logger)
        manual_reward_requested = False
        try:
            if allow_manual_reward:
                manual_reward_requested = bool(event.getKeys(keyList=["r"]))
        except Exception:
            pass
        if experimenter_preview is not None and allow_manual_reward:
            manual_reward_requested = (
                experimenter_preview.consume_manual_reward_request()
                or manual_reward_requested
            )
        if manual_reward_requested:
            _deliver_manual_reward()
        return bool(experimenter_preview is not None and experimenter_preview.poll())

    # Configure background trial buffer worker (separate process/core).
    run_indefinitely = int(n_trials) <= 0
    buffer_len_trials = max(1, int(buffer_len_trials) if buffer_len_trials is not None else 5)

    worker_cfg = {
        "base_pairs": [list(pair) for pair in base_pairs],  # Convert tuples to lists for serialization
        "shape_ids": list(shape_ids),
        "color_id_matrix": color_id_matrix.tolist(),
        "flat_probs": flat_probs.tolist(),
        "num_afc": int(num_afc),
        "n_lum_levels": int(n_lum_levels),
        "use_luminance_levels": ordinary_levels,
        "luminance_level_dist": luminance_level_dist,
        # Attempts continue until n registered choices, including replacement
        # attempts after hold failures, gaze timeouts and unanswered choices.
        "n_trials": 0,
        "image_size": list(image_size),
        "bg": list(bg),
        "total_nonzero": int(total_nonzero),
        "shapes": {str(k): str(v) for k, v in shapes.items()},
        "colors": {str(k): list(v) for k, v in colors.items()},
        "seed": seed,
        "stroke_width": stroke_width,
        "stroke_color": list(stroke_color) if stroke_color is not None else None,
        "stroke_linejoin": stroke_linejoin,
        "stroke_linecap": stroke_linecap,
    }

    # Initialize TrialBufferManager for background trial generation
    buffer_mgr = utils.TrialBufferManager(
        trial_generator_func=_generate_active_foraging_trial,
        config=worker_cfg,
        buffer_size=buffer_len_trials,
        start_idx=1,
    )

    if main_cpu_affinity:
        main_ok, main_detail = set_process_cpu_affinity(main_cpu_affinity)
        if main_ok:
            msg_logger.log("INFO", f"cpu_affinity_main_phase {main_detail}")
        else:
            msg_logger.log("WARN", f"cpu_affinity_main_phase_failed {main_detail}")
            restore_affinity = affinity_plan.get("current_affinity")
            if parent_staged_off_main_core and restore_affinity:
                restore_ok, restore_detail = set_process_cpu_affinity(restore_affinity)
                if restore_ok:
                    msg_logger.log("WARN", f"cpu_affinity_restore_after_failure {restore_detail}")
                else:
                    msg_logger.log("WARN", f"cpu_affinity_restore_failed {restore_detail}")

    has_reference = False
    trial_meta: Dict[str, Any] = {}

    def _record_reference() -> str:
        # Log after the timed outcome, or during cleanup if the trial stopped
        # early. Pop the timestamp so the last trial can never count twice.
        if has_reference:
            onset = trial_meta.pop("option_1_on_perf_ns", None)
            if onset is not None:
                return references.record_reveal(
                    trial_num=trial_num, timestamp_perf_ns=onset,
                    reward_level=reward_map[trial_options[0]], screen_px=positions[0],
                    position_cycle_reset=position_cycle_reset, message_logger=msg_logger,
                )
        return ""

    def _flush_between_trials() -> None:
        try:
            if choice_tone is not None:
                choice_tone.flush_events(logger)
            session_logs.flush()
        except Exception:
            pass
    task_end_notes = "done"
    iti_plan = plan_frame_duration(iti, fps)
    iti_frames = iti_plan.frame_count
    msg_logger.log("INFO", f"outcome_timing reward_interval_s={reward_interval_s:.9f} "
                   f"timeout_interval_s={timeout_duration_seconds:.9f} "
                   f"iti_s={iti_plan.scheduled_s:.9f}")
    # Record resolved defaults and implementation constants once per block.
    # Applied live values belong to each trial row; edits retain their existing
    # initial/confirmed/applied timestamped message history.
    gate_enabled = dot_fixation_gate is not None
    msg_logger.log("INFO", "active_foraging_settings " + json.dumps({
        "gate": {
            "wait_for_saccade_on_dot": gate_enabled,
            "fixation_criteria_s": dot_fixation_gate.fixation_criteria_s if gate_enabled else None,
            "initial_fixation_window_radius_px": dot_fixation_gate.fixation_window_radius if gate_enabled else None,
            "max_sample_age_s": eye_tracking_config.uart.max_sample_age_s if gate_enabled else None,
            "saccade_wait_timeout_s": saccade_wait_timeout_s if gate_enabled else None,
            "require_saccade_to_all_options": require_saccade_to_all_options if gate_enabled and sequential else None,
        },
        "hold": {
            "self_initiation": bool(self_initiation),
            "hold_before_choice": bool(self_initiation and hold_before_choice),
            "hold_cue_to_init_time_s": float(hold_cue_to_init_time_s) if self_initiation else 0.0,
        },
        "presentation": {
            "sequential": bool(sequential), "is_memory": bool(is_memory),
            "isi_s": list(intervals) if isinstance(isi, list) else intervals[0],
            "dot_interval_s": dot_interval,
            "duration_s": float(duration), "choice_time_s": float(choice_time),
            "choice_delay_s": list(delays) if isinstance(choice_delay, list) else delays[0],
            "fixation_size": 0,
            "choice_hitbox_scale": 1.25 if touchscreen else 1.0,
        },
        "implementation": {
            "hold_max_break_s": AFC_HOLD_MAX_BREAK_S,
            "hold_confirmation_window_s": AFC_HOLD_CONFIRMATION_WINDOW_S,
            "hold_hitbox_scale": INITIATION_HITBOX_SCALE,
            "initiation_cue_size_px": INITIATION_CUE_SIZE_PX,
            "initiation_hitbox_size_px": INITIATION_HITBOX_SIZE_PX,
            "input_poll_interval_s": AFC_INPUT_POLL_INTERVAL_S,
            "touch_acquire_window_s": AFC_TOUCH_ACQUIRE_WINDOW_S,
            "fixation_accept_fraction": FIXATION_ACCEPT_FRACTION,
            "fixation_radius_epsilon_px": FIXATION_RADIUS_EPSILON_PX,
            "flip_submission_lead_fraction": DEFAULT_FLIP_SUBMISSION_LEAD_FRACTION,
        },
    }, sort_keys=True, separators=(",", ":")))

    def _fmt_optional(value: Any) -> str:
        if value == "" or value is None:
            return ""
        return f"{float(value):.9f}"

    def _write_trial_behavior(*, choice, reward_level, trial_status, outcome_status):
        chosen_idx = choice["chosen_index"] - 1 if choice is not None else ""
        chosen_metadata = trial_option_meta[chosen_idx] if chosen_idx != "" else ("", "", "")
        behavior_row = {
            "trial_num": trial_num,
            "pump_pulse_time": pump_pulse_time_seconds,
            "fixation_window_radius": trial_fixation_radius,
            "min_center_distance_px": spacing,
            "choice_delay_s": trial_delay if sequential or is_memory else 0.0,
            "isi_s": trial_isi.requested_s,
            "scheduled_isi_s": trial_isi.scheduled_s,
            "isi_frames": trial_isi.frame_count,
            "dot_interval_s": trial_dot_interval.requested_s,
            "scheduled_dot_interval_s": trial_dot_interval.scheduled_s,
            "dot_interval_frames": trial_dot_interval.frame_count,
            "initiation_task_time_ns": trial_meta.get("initiation_task_time_ns", ""),
            "initiation_cue_release_task_time_ns": trial_meta.get("initiation_cue_release_task_time_ns", ""),
            "trial_status": trial_status,
            "outcome_status": outcome_status,
            "choice_made_index": chosen_idx,
            "choice_made_shape": chosen_metadata[0],
            "choice_made_color": chosen_metadata[1],
            "choice_made_lum": chosen_metadata[2],
            "reward_level": reward_level,
            "choice_touch_x": _fmt_optional(choice.get("touch_x") if choice is not None else None),
            "choice_touch_y": _fmt_optional(choice.get("touch_y") if choice is not None else None),
            "choice_reaction_time": _fmt_optional(choice.get("reaction_time_s") if choice is not None else None),
            "main_display_transition_count": trial_meta.get("main_display_transition_count", 0),
            "main_display_transition_misses": trial_meta.get("main_display_transition_misses", 0),
            "main_display_max_transition_error_s": _fmt_optional(trial_meta.get("main_display_max_transition_error_s", 0)),
        }
        for opt_idx, (shape_idx, base_color_idx, lum_idx) in enumerate(trial_option_meta):
            behavior_row[f"shape_{opt_idx}"] = int(shape_idx)
            behavior_row[f"color_{opt_idx}"] = int(base_color_idx)
            behavior_row[f"lum_{opt_idx}"] = int(lum_idx)
        if references is not None:
            reference_set = _record_reference()
            behavior_row["is_catch_trial"] = int(bool(reference_set))
            behavior_row["reference_set_id"] = reference_set
        behavior_row.update(option_position_values(positions))
        behavior_logger.writerow(behavior_row)

    try:
        msg_logger.log(
            "INFO",
            f"stimulus_placement distribution={placement_distribution} "
            f"subject_center={center_point if placement_distribution == 'circle' else None} "
            f"center_px={placement.center_px} radius_px={placement.radius_px} "
            f"stim_size={tuple(image_size)} display_margin={display_margin} "
            f"valid_arcs_rad={placement.valid_arcs} center_bounds_px={placement.center_bounds}",
        )
        msg_logger.log(
            "INFO",
            (
                f"task_ready n_trials={n_trials} num_afc={num_afc} "
                f"run_indefinitely={int(run_indefinitely)} buffer_len_trials={buffer_len_trials}"
            ),
        )

        trial_num = 1
        completed_trials = 0
        while run_indefinitely or completed_trials < n_trials:
            settings = pump_control.settings.apply_pending(msg_logger)
            pump_pulse_time_seconds = settings["pump_pulse_time"]
            if dot_fixation_gate is not None:
                # The gate is stopped between trials. Its next start creates
                # fresh histories; detection and preview use this same radius.
                dot_fixation_gate.fixation_window_radius = settings["fixation_window_radius"]
            trial_fixation_radius = dot_fixation_gate.fixation_window_radius if gate_enabled else ""
            if inter_pump_interval is None:
                inter_pump_interval_seconds = pump_pulse_time_seconds
            reward_interval_s = reward_interval_duration(
                pump_delay_time=pump_delay_time, pump_pulse_time_seconds=pump_pulse_time_seconds,
                inter_pump_interval=inter_pump_interval_seconds, reward_to_pulse_map=reward_to_pulse_map,
            )
            if experimenter_preview is not None:
                experimenter_preview.set_trial_progress(trial_num, n_trials, completed_trials=completed_trials)
            # The preceding ITI has already serviced the idle train. Give a
            # ready trial its cue without starting a standalone sync swap.
            if _poll_experimenter_controls(service_sync=not trial_sync_active):
                task_end_notes = "experimenter_exit"
                msg_logger.log("WARN", "experimenter_exit_before_trial_start")
                break
            payload = buffer_mgr.get_next_trial(timeout=0)
            deadline = time.perf_counter() + 30.0
            while payload is None:
                if _poll_experimenter_controls():
                    task_end_notes = "experimenter_exit"
                    msg_logger.log("WARN", "experimenter_exit_before_trial_start")
                    break
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise RuntimeError("Trial generation worker timed out")
                payload = buffer_mgr.get_next_trial(timeout=min(0.01, remaining))
            if payload is None:
                break
            if payload.get("type") == "done":
                break
            trial_options, trial_option_meta, preloaded = _decode_trial_payload(payload)
            trial_num = int(payload.get("trial_idx", trial_num))
            trial_meta = {}
            has_reference = references is not None and references.replace_first(
                trial_options, trial_option_meta, preloaded, reference_images,
            )
            trial_isi = isi_plans[isi_rng.choice(intervals) if len(intervals) > 1 else intervals[0]]
            trial_dot_interval = trial_isi if dot_linked_to_isi else dot_plans[
                dot_rng.choice(dot_intervals) if len(dot_intervals) > 1 else dot_intervals[0]
            ]
            msg_logger.log(
                "INFO",
                f"trial_loaded trial_num={trial_num} trial_option_meta={trial_option_meta} "
                f"isi_s={trial_isi.requested_s:.9f} scheduled_isi_s={trial_isi.scheduled_s:.9f} "
                f"isi_frames={trial_isi.frame_count} dot_interval_s={trial_dot_interval.requested_s:.9f} "
                f"scheduled_dot_interval_s={trial_dot_interval.scheduled_s:.9f} "
                f"dot_interval_frames={trial_dot_interval.frame_count}",
            )

            trial_delay = delay_rng.choice(delays) if len(delays) > 1 else delays[0]
            spacing = placement.gaze_spacing_px(trial_fixation_radius) if gate_enabled else 0.0
            if has_reference:
                reference_grid.prepare(spacing)
                reference_position, position_cycle_reset = references.choose_position(reference_grid.layouts)
                positions = reference_grid.sample(reference_position)
            else:
                positions = placement.sample(min_center_distance_px=spacing)

            for i, pos in enumerate(positions, start=1):
                msg_logger.log("INFO", f"position_assigned trial_num={trial_num} option_num={i} screen_px={pos}")

            _show_preview_idle()
            if trial_sync_active:
                sync_display.set_intertrial_idle(False)
            aborted, choice_info = utils.present_trial_with_persistent_dots(
                win=win,
                preloaded=preloaded,
                trial_options=trial_options,
                positions=positions,
                duration=duration,
                choice_time=choice_time,
                choice_delay=trial_delay,
                dot_size=dot_size,
                dot_color=dot_color,
                bg_rect=bg_rect,
                fix=None,
                logger=logger,
                trial_num=trial_num,
                isi=trial_isi.requested_s,
                dot_interval=None if dot_linked_to_isi else trial_dot_interval.requested_s,
                init_dot_color=init_dot_color,
                bg_rgb_255=bg,
                onset_cue=onset_stim,
                pressed_onset_cue=pressed_onset_stim,
                initiation_hitbox_scale=INITIATION_HITBOX_SCALE,
                hold_before_choice=hold_before_choice,
                hold_cue_to_init_time_s=hold_cue_to_init_time_s,
                msg_logger=msg_logger,
                fps=fps,
                sequential=sequential,
                is_memory=is_memory,
                choice_hitbox_scale=1.25 if touchscreen else 1.0,
                trial_meta=trial_meta,
                experimenter_preview=experimenter_preview,
                external_abort_checker=lambda: _poll_experimenter_controls(service_sync=False),
                scene_main_size=subject_scene_size,
                event_profile="active_foraging",
                reward_levels=[reward_map.get(pair, 0) for pair in trial_options],
                stimulus_rotation_degrees=stimulus_rotation_degrees,
                dot_fixation_gate=dot_fixation_gate,
                saccade_wait_timeout_s=saccade_wait_timeout_s,
                require_saccade_to_all_options=require_saccade_to_all_options,
                on_choice_start=(lambda: choice_tone.start(trial_num)) if choice_tone is not None else None,
                sync_override=trial_sync_active,
            )
            if aborted:
                if task_end_notes == "done" and _poll_experimenter_controls():
                    task_end_notes = "experimenter_exit"
                    msg_logger.log("WARN", f"experimenter_exit_during_trial trial_num={trial_num}")
                elif task_end_notes == "done":
                    task_end_notes = "aborted"
                    msg_logger.log("WARN", f"trial_aborted trial_num={trial_num}")
                _write_trial_behavior(choice=None, reward_level="", trial_status=task_end_notes, outcome_status="")
                break
            if trial_sync_active:
                sync_display.set_intertrial_idle(True)

            chosen_idx_row_1based = choice_info.get("chosen_index") if choice_info is not None else None
            if chosen_idx_row_1based is not None:
                completed_trials += 1
            if experimenter_preview is not None:
                experimenter_preview.set_trial_progress(trial_num, n_trials, completed_trials=completed_trials)
            reward_level_row = ""
            num_pulses = 0
            apply_timeout = 0

            if choice_info is not None:
                chosen_idx = choice_info["chosen_index"]
                chosen_pair = trial_options[chosen_idx - 1]
                reward_level = reward_map.get(chosen_pair, 0)
                chosen_shape_idx, chosen_color_idx, chosen_lum_idx = trial_option_meta[chosen_idx - 1]
                reward_level_row = reward_level
                reward_counts[int(reward_level)] = reward_counts.get(int(reward_level), 0) + 1
                if experimenter_preview is not None:
                    experimenter_preview.set_reward_counts(reward_counts)

                if reward_to_pulse_map is not None:
                    num_pulses = reward_to_pulse_map.get(str(reward_level), 0)
                if reward_to_timeout_map is not None:
                    apply_timeout = reward_to_timeout_map.get(str(reward_level), 0)

            outcome_duration_s = (
                timeout_duration_seconds if apply_timeout > 0 else reward_interval_s
            )
            gray_start_ns = trial_meta["gray_flip_perf_ns"]
            if choice_tone is not None and apply_timeout > 0:
                # A pending tone offset must never switch off the timeout buzzer.
                choice_tone.stop()
                choice_tone.flush_events(logger)
            if choice_info is not None:
                trial_status = "choice"
            else:
                trial_status = next((
                    reason for reason in ("fixation_broken", "saccade_timeout", "initiation_cue_released")
                    if trial_meta.get(reason)
                ), "no_choice")
            outcome_status = "error"
            try:
                iti_start_ns = run_outcome_interval(
                    trial_num=trial_num, onset_perf_ns=gray_start_ns,
                    onset_requested_perf_ns=trial_meta.get("gray_flip_requested_perf_ns"),
                    num_pulses=num_pulses, apply_timeout=apply_timeout > 0,
                    reward_interval_s=reward_interval_s, timeout_duration_s=timeout_duration_seconds,
                    pump_delay_s=pump_delay_time, pump_pulse_s=pump_pulse_time_seconds,
                    inter_pump_interval_s=inter_pump_interval_seconds, logger=logger,
                    set_pump=lambda value: _set_pump_pin(value, context="task_reward"),
                    set_buzzer=lambda value: _set_buzzer_pin(value, context="timeout"),
                    # Manual rewards wait until automated outputs are off; a nested
                    # manual pulse must not truncate or lengthen the trial's pulse.
                    poll_callback=lambda: _poll_experimenter_controls(allow_manual_reward=False),
                )
                outcome_status = "interrupted" if iti_start_ns is None else "completed"
            finally:
                _write_trial_behavior(choice=choice_info, reward_level=reward_level_row,
                                      trial_status=trial_status, outcome_status=outcome_status)
            if iti_start_ns is None:
                task_end_notes = "experimenter_exit"
                msg_logger.log("WARN", f"experimenter_exit_during_outcome_interval trial_num={trial_num}")
                break
            if iti_frames > 0:
                logger.log_event(
                    trial_num=trial_num, event="inter_trial_interval", event_type="lifecycle",
                    timestamp_perf_ns=iti_start_ns, requested_duration=iti,
                )
            outcome_overrun_s = (iti_start_ns - gray_start_ns) / 1_000_000_000 - outcome_duration_s
            if outcome_overrun_s > 0.001:
                msg_logger.log(
                    "WARN", f"outcome_interval_overrun trial_num={trial_num} "
                    f"overrun_s={outcome_overrun_s:.9f}; full ITI preserved",
                )

            if choice_info is not None:
                msg_logger.log(
                    "INFO",
                    (
                        f"choice_registered trial_num={trial_num} idx={chosen_idx} pair={chosen_pair} "
                        f"base_color_idx={chosen_color_idx} shape_idx={chosen_shape_idx} "
                        f"lum_idx={chosen_lum_idx} reward_level={reward_level}"
                    ),
                )

            msg_logger.log(
                "INFO",
                (
                    f"main_display_timing trial_num={trial_num} "
                    f"transitions={trial_meta.get('main_display_transition_count', '')} "
                    f"misses={trial_meta.get('main_display_transition_misses', '')} "
                    f"max_abs_error_s={trial_meta.get('main_display_max_transition_error_s', '')} "
                    "scope=scheduled_visual_transitions"
                ),
            )
            if _poll_experimenter_controls(service_sync=not trial_sync_active):
                task_end_notes = "experimenter_exit"
                msg_logger.log("WARN", f"experimenter_exit_after_outcome trial_num={trial_num}")
                break

            _flush_between_trials()
            if iti_frames > 0:
                _show_preview_idle()
                # Preview updates and log flushing consume the existing ITI,
                # rather than adding another outcome-dependent pause after it.
                if not wait_until(
                    (iti_start_ns + round(iti_plan.scheduled_s * 1_000_000_000)) / 1_000_000_000,
                    # wait_until services sync against the ITI deadline.
                    poll_callback=lambda: _poll_experimenter_controls(service_sync=False),
                ):
                    task_end_notes = "experimenter_exit"
                    msg_logger.log("WARN", f"experimenter_exit_during_iti trial_num={trial_num}")
                    break
            trial_num += 1

    except Exception:
        task_end_notes = "error"
        raise
    finally:
        if choice_tone is not None:
            try:
                choice_tone.stop()
                choice_tone.flush_events(logger)
            except Exception as exc:
                msg_logger.log("ERROR", f"choice_tone_cleanup_failed: {exc}")
        if dot_fixation_gate is not None:
            dot_fixation_gate.stop()
        for clear_output in (_set_pump_pin, _set_buzzer_pin):
            try:
                clear_output(0, context="task_cleanup")
            except Exception:
                pass
        utils.finish_block_sync(win, suppress_errors=True)
        _record_reference()
        _flush_between_trials()
        try:
            buffer_mgr.close()
        except Exception:
            pass
        try:
            if references is not None:
                msg_logger.log("INFO", f"reference_summary shown={references.shown} ref_prob={ref_prob}")
            msg_logger.log("INFO", f"session_end status={task_end_notes}")
        except Exception:
            pass
        try:
            if experimenter_preview is not None:
                experimenter_preview.close()
        except Exception:
            pass
        _close_display_and_logs()
    return task_end_notes


def main():
    args = parse_args()
    cfg = load_config(args.config)
    self_initiation = bool(
        args.self_initiation if args.self_initiation is not None else cfg.get("self_initiation", False)
    )
    validate_config(
        cfg,
        required=[
            "config_name",
            "subject",
            "colors_tsv",
            "shapes_tsv",
            "freq_space_tsv",
            "reward_space_tsv",
            "n",
            *(INITIATION_CONFIG_KEYS if self_initiation else ()),
        ],
        allow_zero_duration=True,
        allow_isi_list=True,
    )

    def _get(name, default=None):
        val = getattr(args, name, None)
        if val is not None:
            return val
        return cfg.get(name, default)

    sync_bar = cfg.get("sync_bar")
    if args.sync_pin is not None:
        sync_bar = {**(sync_bar or {}), "sync_pin": args.sync_pin}

    screen_config = load_screen_config(
        cfg,
        cli_main=args.main_screen,
        cli_experimenter=args.experimenter_screen,
    )
    initiation_config = resolve_initiation_config(
        cfg if self_initiation else {}, require_keys=self_initiation,
    )

    colors_tsv = _get("colors_tsv", cfg.get("colors_tsv"))
    shapes_tsv = _get("shapes_tsv", cfg.get("shapes_tsv"))
    n_trials = int(_get("n", cfg.get("n")))
    num_afc = int(_get("num_afc", cfg.get("num_afc", 4)))
    sequential = bool(_get("sequential", True))
    is_memory = bool(_get("is_memory", True))
    duration_raw = _get("duration", None if sequential or is_memory else 0.0)
    if duration_raw is None:
        print("ERROR: missing required args: --duration or config", file=sys.stderr)
        sys.exit(2)
    duration = float(duration_raw)
    choice_time = float(_get("choice_time", cfg.get("choice_time", 0.75)))
    iti = float(_get("iti", cfg.get("iti", cfg.get("ibi", 1.0))))
    isi = _get("isi", 0.5)
    init_dot_color = tuple(_get("init_dot_color", cfg.get("init_dot_color", None))) if _get("init_dot_color", None) else None
    dot_size = int(_get("dot_size", cfg.get("dot_size", 10)))
    dot_color = tuple(_get("dot_color", cfg.get("dot_color", (155, 155, 155))))
    output_dir = _get("output_dir", cfg.get("output_dir", "./logs"))
    subject = _get("subject", cfg.get("subject", None))
    seed = _get("seed", cfg.get("seed", None))
    fullscreen = bool(_get("fullscreen", cfg.get("fullscreen", True)))
    win_size = tuple(_get("win_size", cfg.get("win_size", None))) if _get("win_size", None) else None
    image_size = tuple(_get("image_size", cfg.get("image_size", None))) if _get("image_size", None) else None
    debug = bool(_get("debug", cfg.get("debug", False)))
    # Accept both 'refresh_rate' and the common misspelling 'refrech_rate' from config
    refresh_rate = _get("refresh_rate", cfg.get("refresh_rate", cfg.get("refrech_rate", None)))
    touchscreen = bool(_get("touchscreen", cfg.get("touchscreen", False)))
    sync_pin = _get("sync_pin", 18)
    daq_cfg = cfg.get("daq", {}) if isinstance(cfg.get("daq", {}), dict) else {}
    daq_address = int(_get("daq_address", daq_cfg.get("address", cfg.get("daq_address", 0))))
    daq_module_name = str(daq_cfg.get("module_name", cfg.get("daq_module_name", "piplates.DAQC2plate")))
    pump_pin = int(_get("pump_pin", cfg.get("pump_pin", 0)))
    buzz_pin = int(_get("buzz_pin", cfg.get("buzz_pin", 1)))
    fixed_positions = bool(_get("fixed_positions", cfg.get("fixed_positions", False)))
    placement_distribution = normalize_placement_distribution(_get("placement_distribution", "circle"))
    center_point_val = _get("center_point") if placement_distribution == "circle" else None
    center_point = tuple(center_point_val) if center_point_val is not None else None
    stim_range_radius_val = _get("stim_range_radius")
    stim_range_radius = float(stim_range_radius_val) if stim_range_radius_val is not None else None
    display_margin = _get("display_margin", 0.0)
    
    # New reward system parameters
    freq_space_tsv = cfg.get("freq_space_tsv")
    reward_space_tsv = cfg.get("reward_space_tsv")
    pump_delay_time = float(_get("pump_delay_time", cfg.get("pump_delay_time", 0.0)))
    pump_pulse_time_seconds = float(_get("pump_pulse_time_seconds", cfg.get("pump_pulse_time_seconds", 0.25)))
    inter_pump_interval_val = _get("inter_pump_interval", cfg.get("inter_pump_interval", None))
    inter_pump_interval = float(inter_pump_interval_val) if inter_pump_interval_val is not None else None
    timeout_duration_seconds = float(_get("timeout_duration_seconds", cfg.get("timeout_duration_seconds", 3.0)))
    reward_to_pulse_map = cfg.get("reward_to_pulse_map", None)
    reward_to_timeout_map = cfg.get("reward_to_timeout_map", None)
    n_colors_expected = _get("n_colors", cfg.get("n_colors", None))
    n_shapes_expected = _get("n_shapes", cfg.get("n_shapes", None))
    n_lum_levels = _get("n_lum_levels", cfg.get("n_lum_levels", None))
    config_name = cfg.get("config_name", "active_foraging")
    buffer_len_trials = int(_get("buffer_len_trials", cfg.get("buffer_len_trials", 5)))
    stroke_width = _get("stroke_width", cfg.get("stroke_width", None))
    stroke_width = float(stroke_width) if stroke_width is not None else None
    stroke_color_val = _get("stroke_color", cfg.get("stroke_color", None))
    stroke_color = tuple(stroke_color_val) if stroke_color_val is not None else None
    stroke_linejoin = _get("stroke_linejoin", cfg.get("stroke_linejoin", None))
    stroke_linecap = _get("stroke_linecap", cfg.get("stroke_linecap", None))

    try:
        task_end_status = run_task(
            block_context_symbol=cfg.get("block_context_symbol"),
            reference=cfg.get("reference"),
            reference_info=cfg.get("reference_info"),
            network_events_config=load_network_event_settings({**cfg, "subject": subject}, config_path=args.config),
            eye_tracking_config=load_eye_tracking_settings(cfg),
            colors_tsv=colors_tsv,
            shapes_tsv=shapes_tsv,
            n_trials=n_trials,
            num_afc=num_afc,
            duration=duration,
            choice_time=choice_time,
            choice_delay=_get("choice_delay"),
            iti=iti,
            isi=isi,
            dot_interval=_get("dot_interval", "isi"),
            wait_for_saccade_on_dot=cfg.get("wait_for_saccade_on_dot", False),
            saccade_wait_timeout_s=cfg.get("saccade_wait_timeout_s", 1.0),
            require_saccade_to_all_options=cfg.get("require_saccade_to_all_options", True),
            fixation_criteria_s=cfg.get("fixation_criteria_s", 0.1),
            fixation_window_radius=cfg.get("fixation_window_radius", 150.0),
            init_dot_color=init_dot_color,
            dot_size=dot_size,
            dot_color=dot_color,
            output_dir=output_dir,
            subject=subject,
            seed=seed,
            fullscreen=fullscreen,
            win_size=win_size,
            image_size=image_size,
            debug=debug,
            self_initiation=self_initiation,
            initiation_cue_center_position=initiation_config.cue_center_position,
            initiation_cue_style=initiation_config.cue_style,
            hold_before_choice=initiation_config.hold_before_choice,
            choice_period_idicator_tone=cfg.get("choice_period_idicator_tone", False),
            hold_cue_to_init_time_s=initiation_config.hold_cue_to_init_time_s,
            refresh_rate=refresh_rate,
            touchscreen=touchscreen,
            raspi=_get("raspi", cfg.get("raspi", False)),
            sync_pin=sync_pin,
            sync_bar=sync_bar,
            sync_override=cfg.get("sync_override", False),
            daq_address=daq_address,
            daq_module_name=daq_module_name,
            pump_pin=pump_pin,
            buzz_pin=buzz_pin,
            fixed_positions=fixed_positions,
            placement_distribution=placement_distribution,
            center_point=center_point,
            stim_range_radius=stim_range_radius,
            display_margin=display_margin,
            sequential=sequential,
            is_memory=is_memory,
            freq_space_tsv=freq_space_tsv,
            reward_space_tsv=reward_space_tsv,
            pump_delay_time=pump_delay_time,
            pump_pulse_time_seconds=pump_pulse_time_seconds,
            inter_pump_interval=inter_pump_interval,
            timeout_duration_seconds=timeout_duration_seconds,
            reward_to_pulse_map=reward_to_pulse_map,
            reward_to_timeout_map=reward_to_timeout_map,
            n_colors_expected=n_colors_expected,
            n_shapes_expected=n_shapes_expected,
            n_lum_levels=n_lum_levels,
            use_luminance_levels=_get("use_luminance_levels"),
            luminance_level_dist=cfg.get("luminance_level_dist"),
            config_name=config_name,
            buffer_len_trials=buffer_len_trials,
            stroke_width=stroke_width,
            stroke_color=stroke_color,
            stroke_linejoin=stroke_linejoin,
            stroke_linecap=stroke_linecap,
            screen_config=screen_config,
        )
        if task_end_status != "done":
            sys.exit(USER_EXIT_CODE)
    except Exception as e:
        traceback.print_exc()
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
