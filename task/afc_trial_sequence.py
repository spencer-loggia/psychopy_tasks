"""
AFC trial sequence task.

- Each trial samples `num_afc` unique options without replacement.
- Stimuli are shown one at a time for `duration` seconds at random non-overlapping
  screen positions. After a stimulus disappears a faint dot is left at its location
  (controlled by `dot_size` and `dot_color`). Dots remain visible for the trial.
- After all options have been presented, the dots remain visible for `choice_time`
  seconds. Then dots are cleared, the task waits `iti` seconds, and the next trial
  starts.

Configuration keys used (in addition to common ones):
- num_afc: number of options per trial
- iti: inter-trial interval (seconds)
- dot_size: pixels
- dot_color: [r,g,b] 0-255
- choice_time: seconds to show all dots before clearing
- n: number of completed trials with a registered choice

Usage example:
python task/afc_trial_sequence.py --config test_configs/csc_shape_config

"""
import argparse
import math
import sys
import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from psychopy import logging as pylogging

# Ensure project root on sys.path for local imports (same pattern as other tasks)
_project_root = Path(__file__).resolve().parents[1]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from bin import utils
from bin.frame_timing import flip_with_timestamps, plan_frame_duration, wait_until
from bin.eye_tracking_config import load_eye_tracking_settings
from bin.logger import SessionLogBundle, option_position_columns, option_position_values
from bin.network_events import load_network_event_settings
from bin.task_lifecycle import USER_EXIT_CODE
from bin.config import load_config, validate_config
from bin.screen import (
    oriented_size,
    ExperimenterPreview,
    describe_screen,
    load_screen_config,
    resolve_scene_size,
    software_stimulus_rotation,
)


def parse_args():
    p = argparse.ArgumentParser(description="AFC trial sequence task")
    p.add_argument("--config", help="Path to JSON config file. CLI overrides config keys.")
    p.add_argument("--images_dir", help="Path to images dir (overrides config)")
    p.add_argument("--n", type=int, default=None, help="Number of completed trials with a registered choice (overrides config n)")
    p.add_argument("--num_afc", type=int, default=None, help="Number of options per trial")
    p.add_argument("--duration", type=float, default=None, help="Stimulus duration (s)")
    p.add_argument("--choice_time", type=float, default=None, help="Choice display duration (s)")
    p.add_argument(
        "--iti",
        "--ibi",
        dest="iti",
        type=float,
        default=None,
        help="Inter-trial interval (s); --ibi is a deprecated compatibility alias",
    )
    p.add_argument("--isi", type=float, default=None, help="Pre-stimulus cue duration (s)")
    p.add_argument("--dot_size", type=int, default=None, help="Dot size in pixels")
    p.add_argument("--dot_color", type=int, nargs=3, default=None, help="Dot RGB color 0-255")
    p.add_argument("--bg", type=int, nargs=3, default=None, help="Background RGB (0-255)")
    p.add_argument("--margin", type=int, default=None, help="Margin from window edge in pixels (overrides default 50)")
    p.add_argument("--output_dir", default=None, help="Output dir for logs")
    p.add_argument("--init_dot_color", type=int, nargs=3, default=None, help="Initial pre-stimulus dot RGB color 0-255")
    p.add_argument("--seed", type=int, default=None, help="Random seed")
    p.add_argument("--fullscreen", action="store_true", default=None, help="Fullscreen")
    p.add_argument("--win_size", type=int, nargs=2, default=None, help="Window size when not fullscreen")
    p.add_argument("--image_size", type=int, nargs=2, default=None, help="Raster draw size (W H)")
    p.add_argument("--debug", action="store_true", default=None, help="Enable debug outputs (write debug images to logs/)")
    p.add_argument("--refresh_rate", type=float, default=None, help="Override detected display refresh rate (Hz); skip auto-detection if provided")
    p.add_argument("--sync_pin", type=int, default=None, help="BCM GPIO pin for display sync pulses")
    p.add_argument("--main_screen", default=None, help="Main task screen index or output name")
    p.add_argument("--experimenter_screen", default=None, help="Experimenter screen index or output name")
    # svg_size removed; use --image_size for both rasters and SVG rasterization
    return p.parse_args()


# non-overlap placement helper moved to `bin.utils.sample_non_overlapping_positions`


def run_task(
    images_dir: str,
    n_trials: int,
    num_afc: int,
    duration: float,
    choice_time: float,
    iti: float,
    isi: float,
    dot_size: int,
    dot_color: Tuple[int, int, int],
    bg: Tuple[int, int, int],
    output_dir: str,
    seed: Optional[int] = None,
    fullscreen: bool = True,
    win_size: Optional[Tuple[int, int]] = None,
    image_size: Optional[Tuple[int, int]] = None,
    svg_size: Optional[Tuple[int, int]] = None,
    margin: int = 50,
    init_dot_color: Optional[Tuple[int, int, int]] = None,
    debug: bool = False,
    refresh_rate: Optional[float] = None,
    sync_pin: int = 18,
    config_name: Optional[str] = None,
    screen_config: Optional[Dict[str, Any]] = None,
    eye_tracking_config=None,
    sync_bar=None,
    network_events_config=None,
    block_context_symbol=None,
):
    # Configure debug behavior before any rasterization
    utils.set_debug(debug)
    duration = float(duration)
    choice_time = float(choice_time)
    iti = float(iti)
    isi = float(isi)
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration must be a positive finite value")
    if not math.isfinite(choice_time) or choice_time <= 0.0:
        raise ValueError("choice_time must be a positive finite value")
    for label, seconds in (("isi", isi), ("iti", iti)):
        if not math.isfinite(seconds) or seconds < 0.0:
            raise ValueError(f"{label} must be a finite non-negative value")
    if int(n_trials) < 1:
        raise ValueError("n must be at least 1")
    if seed is not None:
        random.seed(seed)

    image_files = utils.find_image_files(images_dir, recursive=False)
    if not image_files:
        raise FileNotFoundError(f"No images found in {images_dir}")
    if num_afc < 1:
        raise ValueError("num_afc must be >= 1")
    if num_afc > len(image_files):
        raise ValueError("num_afc cannot be larger than the number of available images")

    # Preload images; rasterize SVGs to image_size and flatten to bg if needed
    preloaded = utils.load_image_assets(image_files, raster_size=image_size, bg_rgb_255=bg)

    # Window + background + fixation
    win, main_screen, experimenter_screen = utils.setup_task_window(
        screen_config,
        bg_rgb_255=bg,
        fullscreen=fullscreen,
        size=win_size,
        allow_same_screen=True,
    )
    fix = utils.make_fixation_cross(win, size=32)
    bg_rect = utils.make_bg_rect(win, bg)

    resolved_config_name = str(config_name).strip() if config_name else "afc_trial_sequence"
    behavior_fieldnames = ["trial_num"]
    for idx in range(int(num_afc)):
        behavior_fieldnames.extend([f"stimulus_{idx}", *option_position_columns(idx)])
    behavior_fieldnames.extend([
        "choice_made_index",
        "choice_touch_x",
        "choice_touch_y",
        "choice_reaction_time",
        "main_display_transition_count",
        "main_display_transition_misses",
        "main_display_max_transition_error_s",
    ])
    session_logs = SessionLogBundle(
        network_events_config=network_events_config,
        eye_tracking_config=eye_tracking_config,
        output_root=output_dir,
        task_name="afc_trial_sequence",
        config_name=resolved_config_name,
        behavior_fieldnames=behavior_fieldnames,
        auto_flush=False,
    )
    effective_win_size = resolve_scene_size(
        main_screen,
        fullscreen=bool(fullscreen),
        requested_size=win_size,
        realized_size=tuple(win.size),
    )
    rotation = software_stimulus_rotation(main_screen.rotation)
    session_logs.set_eye_tracking_screen(effective_win_size, rotation)
    subject_size = oriented_size(effective_win_size, rotation)
    logger = session_logs.event_logger
    msg_logger = session_logs.message_logger
    behavior_logger = session_logs.behavior_logger
    if behavior_logger is None:
        raise RuntimeError("afc_trial_sequence requires a behavior logger")
    pylogging.console.setLevel(pylogging.CRITICAL)
    msg_logger.log(
        "INFO",
        f"session_start task=afc_trial_sequence config_name={resolved_config_name} session_dir={session_logs.session_dir}",
    )
    msg_logger.log("INFO", f"resolved_screens main={describe_screen(main_screen)}")

    # Detect or override frame rate once per task
    fps, frame_dur = utils.resolve_frame_rate(
        win,
        refresh_rate,
        msg_logger=msg_logger,
        context="afc_trial_sequence",
    )
    preview = None
    if experimenter_screen is not None:
        preview = ExperimenterPreview(
            experimenter_screen, task_label=resolved_config_name, total_trials=n_trials,
            eye_tracking_shared=session_logs.eye_tracking_preview,
        )
        utils.verify_task_window_vblank(win)
    utils.configure_sync_bar(
        win, sync_bar, sync_pin=sync_pin, event_logger=logger,
        block_context_symbol=block_context_symbol,
        session_logs=session_logs, screen_config=screen_config,
        experimenter_preview=preview, rotation_degrees=rotation,
        frame_duration_s=frame_dur, msg_logger=msg_logger,
    )

    def poll_exit():
        return preview is not None and preview.poll()

    duration_plan = plan_frame_duration(duration, fps, minimum_frames=1)
    isi_plan = plan_frame_duration(isi, fps)
    choice_plan = plan_frame_duration(choice_time, fps, minimum_frames=1)
    iti_plan = plan_frame_duration(iti, fps)
    dur_fr, dur_s = duration_plan.frame_count, duration_plan.scheduled_s
    isi_fr, isi_s = isi_plan.frame_count, isi_plan.scheduled_s
    ch_fr, ch_s = choice_plan.frame_count, choice_plan.scheduled_s
    iti_frames, iti_s = iti_plan.frame_count, iti_plan.scheduled_s
    try:
        msg_logger.log(
            "INFO",
            (
                f"timing_quantization_global fps={fps:.6f} frame_dur_s={frame_dur:.9f} "
                f"duration={duration:.6f}s-> {dur_fr}fr({dur_s:.6f}s) "
                f"isi={isi:.6f}s-> {isi_fr}fr({isi_s:.6f}s) "
                f"choice_time={choice_time:.6f}s-> {ch_fr}fr({ch_s:.6f}s) "
                f"iti={iti:.6f}s-> {iti_frames}fr({iti_s:.6f}s)"
            ),
        )
    except Exception:
        pass

    # A local RNG can generate replacement attempts without a finite trial cap.
    option_rng = random.Random(seed)
    if not 1 <= num_afc <= len(image_files):
        raise ValueError("num_afc must be between 1 and the number of available images")

    msg_logger.log("INFO", f"task_ready n_trials={n_trials} num_afc={num_afc}")

    # Main trial loop
    aborted_task = False
    trial_num = 1
    completed_trials = 0
    while completed_trials < n_trials:
        if preview is not None:
            preview.set_trial_progress(trial_num, n_trials, completed_trials=completed_trials)
        if isi_fr > 0:
            bg_rect.draw()
            if fix is not None:
                fix.draw()
            cue_timing = flip_with_timestamps(win)
            logger.log_frame_flip(
                trial_num=trial_num,
                event="trial_cue",
                timestamp_perf_ns=cue_timing.actual_perf_ns,
                requested_timestamp_perf_ns=cue_timing.requested_perf_ns,
                requested_duration=isi,
            )
            if preview is not None:
                preview.show_static_scene(
                    bg_rgb_255=bg, main_size=subject_size,
                    main_rotation_deg=0, fixation_size=32,
                )
            if not wait_until(cue_timing.actual_perf_s + isi_plan.scheduled_s, poll_callback=poll_exit):
                aborted_task = True
                break

        trial_options = option_rng.sample(image_files, num_afc)
        msg_logger.log("INFO", f"trial_loaded trial_num={trial_num} stimuli={[p.name for p in trial_options]}")

        # compute native stim size from preloaded images (we will use same size for all)
        # Preserve this task's existing artwork orientation in the framebuffer;
        # its participant-facing footprint is quarter-turned on mounted screens.
        stim_size = oriented_size(
            tuple(max(preloaded[p].size[axis] for p in trial_options) for axis in (0, 1)), rotation,
        )

        # Compute non-overlapping positions for all options in this trial.
        sampled_positions = utils.sample_non_overlapping_positions(
            num_afc, stim_size, subject_size, margin=margin
        )

        # Defensive clamp via utility (keeps behavior identical but centralizes logic)
        positions = utils.clamp_positions(sampled_positions, stim_size, subject_size, margin=margin)

        # Log sampled vs clamped positions for debugging (one row per assign).
        for i, (spos, cpos) in enumerate(zip(sampled_positions, positions), start=1):
            # Non-task diagnostic: log to message logger
            try:
                img = trial_options[i - 1].name if i - 1 < len(trial_options) else ""
            except Exception:
                img = ""
            msg_logger.log("INFO", f"position_assigned trial_num={trial_num} option_num={i} image={img} "
                           f"sampled={spos} clamped={cpos}")

        trial_meta = {}
        aborted, choice_info = utils.present_trial_with_persistent_dots(
            win=win,
            preloaded=preloaded,
            trial_options=trial_options,
            positions=positions,
            duration=duration,
            choice_time=choice_time,
            dot_size=dot_size,
            dot_color=dot_color,
            bg_rect=bg_rect,
            fix=fix,
            logger=logger,
            trial_num=trial_num,
            isi=isi,
            init_dot_color=init_dot_color,
            bg_rgb_255=bg,
            msg_logger=msg_logger,
            fps=fps,
            experimenter_preview=preview,
            external_abort_checker=poll_exit,
            scene_main_size=subject_size,
            stimulus_rotation_degrees=rotation,
            stimulus_orientation_degrees=-rotation,
            trial_meta=trial_meta,
        )
        if aborted:
            aborted_task = True
            msg_logger.log("WARN", f"trial_aborted trial_num={trial_num}")
            break

        gray_start_perf = trial_meta.get("gray_flip_perf_s", None)
        if gray_start_perf is not None:
            logger.log_frame_flip(
                trial_num=trial_num,
                event="gray_inter_trial_interval",
                timestamp_perf_ns=trial_meta["gray_flip_perf_ns"],
                requested_timestamp_perf_ns=trial_meta.get(
                    "gray_flip_requested_perf_ns"
                ),
                requested_duration=iti if iti > 0.0 else None,
            )

        behavior_row = {"trial_num": trial_num}
        for idx, path in enumerate(trial_options):
            behavior_row[f"stimulus_{idx}"] = path.name
        chosen_idx = choice_info.get("chosen_index") if choice_info is not None else None
        if chosen_idx is not None:
            completed_trials += 1
        if preview is not None:
            preview.set_trial_progress(trial_num, n_trials, completed_trials=completed_trials)
        behavior_row["choice_made_index"] = int(chosen_idx - 1) if chosen_idx is not None else ""
        behavior_row["choice_touch_x"] = (
            f"{float(choice_info['touch_x']):.9f}" if choice_info is not None and choice_info.get("touch_x") is not None else ""
        )
        behavior_row["choice_touch_y"] = (
            f"{float(choice_info['touch_y']):.9f}" if choice_info is not None and choice_info.get("touch_y") is not None else ""
        )
        behavior_row["choice_reaction_time"] = (
            f"{float(choice_info['reaction_time_s']):.9f}" if choice_info is not None and choice_info.get("reaction_time_s") is not None else ""
        )
        behavior_row["main_display_transition_count"] = trial_meta.get(
            "main_display_transition_count",
            "",
        )
        behavior_row["main_display_transition_misses"] = trial_meta.get(
            "main_display_transition_misses",
            "",
        )
        maximum_transition_error_s = trial_meta.get(
            "main_display_max_transition_error_s"
        )
        behavior_row["main_display_max_transition_error_s"] = (
            ""
            if maximum_transition_error_s is None
            else f"{float(maximum_transition_error_s):.9f}"
        )
        behavior_row.update(option_position_values(positions))
        behavior_logger.writerow(behavior_row)

        if iti_frames > 0:
            msg_logger.log("INFO", f"timing_quantization trial_num={trial_num} iti={iti:.6f}s-> {iti_frames}fr({iti_s:.6f}s)")
            if gray_start_perf is not None:
                if not wait_until(float(gray_start_perf) + iti_plan.scheduled_s, poll_callback=poll_exit):
                    aborted_task = True
                    break

        trial_num += 1

    utils.finish_block_sync(win, suppress_errors=True)
    # finished
    msg_logger.log("INFO", f"session_end status={'aborted' if aborted_task else 'done'}")
    if preview is not None:
        preview.close()
    utils.close_task_window(win)
    session_logs.close()
    return aborted_task


def main():
    args = parse_args()
    cfg = {}
    if args.config:
        cfg = load_config(args.config)
        # validate some required keys for this task
        validate_config(cfg, required=["config_name", "images_dir", "output_dir", "duration", "n"])  # basic
    else:
        missing = []
        if not args.images_dir:
            missing.append("--images_dir or config")
        if args.n is None:
            missing.append("--n or config")
        if args.duration is None:
            missing.append("--duration or config")
        if missing:
            print(f"ERROR: missing required args: {', '.join(missing)}", file=sys.stderr)
            sys.exit(2)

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

    # gather parameters (use config defaults where CLI doesn't override)
    images_dir = _get("images_dir", cfg.get("images_dir"))
    n_trials = int(_get("n", cfg.get("n")))
    num_afc = int(_get("num_afc", cfg.get("num_afc", 2)))
    duration = float(_get("duration", cfg.get("duration")))
    choice_time = float(_get("choice_time", cfg.get("choice_time", 2.0)))
    iti = float(_get("iti", cfg.get("iti", cfg.get("ibi", 1.0))))
    dot_size = int(_get("dot_size", cfg.get("dot_size", 8)))
    dot_color = tuple(_get("dot_color", cfg.get("dot_color", (180, 180, 180))))
    init_dot_color = tuple(_get("init_dot_color", cfg.get("init_dot_color", None))) if _get("init_dot_color", None) else None
    bg = tuple(_get("bg", cfg.get("bg", (128, 128, 128))))
    output_dir = _get("output_dir", cfg.get("output_dir", "./logs"))
    isi = float(_get("isi", cfg.get("isi", 0.0)))
    raw_margin = _get("margin", cfg.get("margin", 50))
    margin = int(raw_margin) if raw_margin is not None else 50
    seed = _get("seed", cfg.get("seed", None))
    fullscreen = bool(_get("fullscreen", cfg.get("fullscreen", True)))
    win_size = tuple(_get("win_size", cfg.get("win_size", None))) if _get("win_size", None) else None
    image_size = tuple(_get("image_size", cfg.get("image_size", None))) if _get("image_size", None) else None
    svg_size = None
    refresh_rate = _get("refresh_rate", cfg.get("refresh_rate", cfg.get("refrech_rate", None)))
    config_name = cfg.get("config_name", "afc_trial_sequence")

    try:
        aborted_by_user = run_task(
            block_context_symbol=cfg.get("block_context_symbol"),
            network_events_config=load_network_event_settings(cfg, config_path=args.config),
            eye_tracking_config=load_eye_tracking_settings(cfg),
            images_dir=images_dir,
            n_trials=n_trials,
            num_afc=num_afc,
            duration=duration,
            choice_time=choice_time,
            iti=iti,
            isi=isi,
            margin=margin,
            init_dot_color=init_dot_color,
            dot_size=dot_size,
            dot_color=dot_color,
            bg=bg,
            output_dir=output_dir,
            seed=seed,
            fullscreen=fullscreen,
            win_size=win_size,
            image_size=image_size,
            svg_size=svg_size,
            refresh_rate=refresh_rate,
            sync_pin=_get("sync_pin", cfg.get("sync_pin", 18)),
            sync_bar=sync_bar,
            config_name=config_name,
            screen_config=screen_config,
        )
        if aborted_by_user:
            sys.exit(USER_EXIT_CODE)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
