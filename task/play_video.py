"""Play random or named reference clips from explicitly configured video files."""
import argparse
import math
import random
import sys
import time
from pathlib import Path
from typing import Mapping, Optional, Sequence, Tuple

from psychopy import event, logging as pylogging

_project_root = Path(__file__).resolve().parents[1]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from bin import utils
from bin.affinity import (
    build_main_and_worker_affinity_plan,
    describe_cpu_set,
    set_process_cpu_affinity,
)
from bin.config import load_config, validate_config
from bin.daqc2_outputs import DAQC2DigitalOutputs, PeriodicDOUTPulseController
from bin.buffered_video import DEFAULT_BUFFER_BYTES
from bin.frame_timing import plan_frame_duration
from bin.eye_tracking_config import load_eye_tracking_settings
from bin.fixation_reward import ScreenAutoReward
from bin.pump_control import PumpPulseControl
from bin.sync_bar import SyncBarConfig
from bin.logger import SessionLogBundle
from bin.network_events import load_network_event_settings
from bin.task_lifecycle import USER_EXIT_CODE
from bin.video_references import VideoReferenceSchedule, plan_references
from bin.video_playback import (
    SharedVideoFrameBuffer,
    VideoPlaybackFailure,
    VideoSourceSpec,
    center_crop_bounds,
    is_raspberry_pi,
    parse_video_frame_rate,
    plan_video_clip,
    plan_video_refresh_cadence,
    probe_video_stream,
    resolve_video_sources,
    select_random_video_clip,
    validate_video_source,
    video_clip_bounds,
    video_clip_start_frames,
)
from bin.screen import (
    ExperimenterPreview,
    describe_screen,
    load_screen_config,
    oriented_size,
    resolve_scene_size,
    software_stimulus_rotation,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Play random or named reference video clips")
    parser.add_argument("--config", help="Path to JSON config file. CLI overrides config keys.")
    parser.add_argument("--video_files", nargs="+", default=None, help="Explicit paths to source video files")
    parser.add_argument("--clip_duration_seconds", type=float, default=None, help="Duration of each clip/trial")
    parser.add_argument("--num_clips", type=int, default=None, help="Number of clips/trials to play")
    parser.add_argument("--seek_timeout_seconds", type=float, default=None, help="Maximum wait for a network source seek and first decoded frame")
    parser.add_argument("--output_dir", default=None, help="Directory to save logs")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--fullscreen", action="store_true", default=None, help="Run fullscreen")
    parser.add_argument("--win_size", type=int, nargs=2, default=None, help="Window size when not fullscreen")
    parser.add_argument("--bg", type=int, nargs=3, default=None, help="Background RGB color")
    parser.add_argument("--refresh_rate", type=float, default=None, help="Override detected display refresh rate (Hz)")
    parser.add_argument("--frame_rate", type=parse_video_frame_rate, default=None,
                        help="Required frame rate in Hz, or 'source' to use each video's native rate")
    parser.add_argument("--video_buffer_megabytes", type=float, default=None, help="Maximum shared-memory budget for prepared RGB video chunks")
    parser.add_argument("--ffprobe", default=None, help="Path to ffprobe for codec probing")
    parser.add_argument("--raspi", action="store_true", default=None, help="Enable Raspberry Pi DAQC2 pump behavior")
    parser.add_argument("--no_raspi", action="store_false", dest="raspi", help="Disable Raspberry Pi hardware behavior")
    parser.add_argument("--sync_pin", type=int, default=None, help="BCM GPIO pin for display-synchronized sync bar signals")
    parser.add_argument("--daq_address", type=int, default=None, help="Pi-Plates DAQC2plate address (0-7)")
    parser.add_argument("--daq_module", default=None, help="Python module for the DAQC2plate driver")
    parser.add_argument("--pump_pin", type=int, default=None, help="DAQC2 DOUT bit for the periodic pump pulse (0-7)")
    parser.add_argument("--pump_pulse_time_seconds", type=float, default=None, help="Duration of each pump pulse")
    parser.add_argument("--reward_interval", type=float, default=None, help="Seconds between reward onsets; requires on-screen fixation when eye tracking is enabled")
    parser.add_argument("--main_screen", default=None, help="Main task screen index or output name")
    parser.add_argument("--experimenter_screen", default=None, help="Experimenter screen index or output name")
    return parser.parse_args()


def run_task(
    video_files: Sequence[VideoSourceSpec] | Mapping[str, VideoSourceSpec],
    clip_duration_seconds: Optional[float],
    output_dir: str,
    num_clips: int,
    seed: Optional[int] = None,
    fullscreen: bool = True,
    win_size: Optional[Tuple[int, int]] = None,
    bg: Tuple[int, int, int] = (0, 0, 0),
    refresh_rate: Optional[float] = None,
    config_name: Optional[str] = None,
    ffprobe_bin: str = "ffprobe",
    screen_config=None,
    raspi: bool = False,
    sync_pin: Optional[int] = 18,
    sync_bar: Optional[dict] = None,
    seek_timeout_seconds: float = 30.0,
    daq_address: int = 0,
    daq_module_name: str = "piplates.DAQC2plate",
    pump_pin: int = 0,
    pump_pulse_time_seconds: Optional[float] = None,
    reward_interval: Optional[float] = None,
    frame_rate: float | str = 30.0,
    video_buffer_megabytes: float = DEFAULT_BUFFER_BYTES / (1024 * 1024),
    eye_tracking_config=None,
    network_events_config=None,
    block_context_symbol=None,
    reference=None,
    reference_info=None,
):
    sync_pin = SyncBarConfig.from_mapping(sync_bar, sync_pin=sync_pin).sync_pin
    if isinstance(num_clips, bool) or not isinstance(num_clips, int) or num_clips <= 0:
        raise ValueError("num_clips must be a positive integer")
    if clip_duration_seconds is None:
        raise ValueError("clip_duration_seconds is required")
    clip_duration_seconds = float(clip_duration_seconds)
    if not math.isfinite(clip_duration_seconds) or clip_duration_seconds <= 0.0:
        raise ValueError("clip_duration_seconds must be a positive finite value")
    seek_timeout_seconds = float(seek_timeout_seconds)
    if not math.isfinite(seek_timeout_seconds) or seek_timeout_seconds <= 0.0:
        raise ValueError("seek_timeout_seconds must be a positive finite value")
    frame_rate = parse_video_frame_rate(frame_rate)
    required_frame_rate = None if frame_rate == "source" else frame_rate
    frame_rate_setting = "source" if required_frame_rate is None else f"{required_frame_rate:.6f}"
    video_buffer_megabytes = float(video_buffer_megabytes)
    if (
        not math.isfinite(video_buffer_megabytes)
        or video_buffer_megabytes <= 0.0
    ):
        raise ValueError("video_buffer_megabytes must be positive and finite")
    video_buffer_bytes = int(round(video_buffer_megabytes * 1024 * 1024))
    selection_rng = random.Random(seed)
    daq_address = DAQC2DigitalOutputs.validate_address(int(daq_address))
    pump_pin = DAQC2DigitalOutputs.validate_bit(int(pump_pin))
    if raspi:
        if reward_interval is None or pump_pulse_time_seconds is None:
            raise ValueError(
                "reward_interval and pump_pulse_time_seconds are required when raspi=true"
            )

    reference_info = plan_references(dict(
        video_files=video_files, reference=reference, reference_info=reference_info,
        clip_duration_seconds=clip_duration_seconds, frame_rate=frame_rate, seed=seed,
    ), None, Path.cwd())
    video_sources = resolve_video_sources(video_files)
    resolved_video_files = [source.path for source in video_sources]

    video_streams = {}
    source_rates = {}
    for video_path in dict.fromkeys(resolved_video_files):
        stream = probe_video_stream(video_path, ffprobe_bin=ffprobe_bin, timeout_s=seek_timeout_seconds)
        if not stream:
            raise RuntimeError(f"Could not probe video stream within {seek_timeout_seconds:g}s: {video_path}")
        source_rates[video_path] = validate_video_source(
            video_path, stream, clip_duration_seconds=clip_duration_seconds,
            frame_rate=required_frame_rate, require_pi5_compatible=bool(raspi),
        )
        video_streams[video_path] = stream

    clip_frame_counts = {
        rate: plan_frame_duration(clip_duration_seconds, rate, minimum_frames=1).frame_count
        for rate in dict.fromkeys(source_rates.values())
    }
    source_weights = []
    for source in video_sources:
        bounds = video_clip_bounds(video_streams[source.path], source.bounds_s)
        source_rate = source_rates[source.path]
        try:
            video_clip_start_frames(bounds, clip_frame_counts[source_rate], source_rate)
        except ValueError as exc:
            raise ValueError(f"Invalid clip range for {source.path}: {exc}") from exc
        source_weights.append(bounds[1] - bounds[0])

    # Validate every fixed start before opening the subject display, including
    # clips which might not be drawn during this particular block.
    references = None
    reference_clips = {}
    if reference_info:
        references = VideoReferenceSchedule(reference_info)
        named_sources = dict(zip(video_files, video_sources))
        for row in reference_info["permutation"]:
            source = named_sources[row["video_name"]]
            try:
                clip = plan_video_clip(
                    video_streams[source.path], clip_duration_seconds,
                    start_time_s=row["start_time"], frame_rate=source_rates[source.path], bounds_s=source.bounds_s,
                )
            except ValueError as exc:
                raise ValueError(f"Invalid reference clip {row['clip_name']!r} in {source.path}: {exc}") from exc
            reference_clips[row["clip_name"]] = source.path, clip

    win = None
    experimenter_preview = None
    frame_publisher = None
    pump_outputs = None
    pump_controller = None
    pump_control = (
        PumpPulseControl(pump_pulse_time_seconds, reward_interval=float(reward_interval),
                         boundary="clip", interval_label="Fix interval" if eye_tracking_config is not None else "Reward interval")
        if raspi else None
    )
    screen_reward = (
        ScreenAutoReward(
            reward_interval=float(reward_interval),
            calibration=eye_tracking_config.calibration,
            max_sample_age_s=eye_tracking_config.uart.max_sample_age_s,
        )
        if raspi and eye_tracking_config is not None
        else None
    )
    resolved_config_name = str(config_name).strip() if config_name else "play_video"
    session_logs = SessionLogBundle(
        network_events_config=network_events_config,
        eye_tracking_config=eye_tracking_config,
        on_eye_state=screen_reward.observe if screen_reward is not None else None,
        output_root=output_dir,
        task_name="play_video",
        config_name=resolved_config_name,
        behavior_fieldnames=[
            "trial_num",
            "pump_pulse_time",
            "reward_interval",
            "source_video_path",
            "source_video_name",
            *(["reference_clip_name", "reference_video_name", "reference_shown"] if references else []),
            "source_duration_seconds",
            "source_clip_start_seconds",
            "source_clip_end_seconds",
            "requested_clip_duration_seconds",
            "scheduled_clip_duration_seconds",
            "configured_video_frame_rate",
            "scheduled_video_frames",
            "actual_source_start_seconds",
            "actual_source_last_frame_seconds",
            "first_frame_task_time_ns",
            "last_frame_end_task_time_ns",
            "displayed_duration_seconds",
            "display_frames",
            "aborted",
            "stop_reason",
            "dropped_frames",
            "timing_misses",
            "timing_validation_status",
            "timing_error_p95_milliseconds",
            "timing_error_maximum_milliseconds",
            "cadence_mismatches",
            "source_pts_contiguous",
            "realized_refresh_hold_histogram",
            "main_vblank_validation_status",
            "glx_swap_interval",
            "main_vblank_delta_msc",
            "main_vblank_expected_delta_msc",
            "main_vblank_delta_sbc",
            "main_vblank_expected_delta_sbc",
            "scheduled_video_slots_skipped",
        ],
        additional_table_fieldnames={
            "video_frame_timing": [
                "trial_num",
                "source_frame_index",
                "source_media_time_seconds",
                "expected_source_time_seconds",
                "source_pts_error_seconds",
                "expected_time_since_video_start_seconds",
                "requested_task_time_ns",
                "expected_task_time_ns",
                "task_time_ns",
                "timing_error_seconds",
                "planned_hold_refreshes",
                "realized_hold_refreshes",
                "realized_hold_seconds",
                "boundary_status",
            ]
        },
        auto_flush=False,
        live_settings=pump_control.settings if pump_control is not None else None,
    )
    # Session creation starts the UART worker. Display setup can take seconds,
    # especially on the first block, and must not postpone START_TRACKING.
    def close_main_window():
        nonlocal win
        if win is None:
            return None
        closing, win = win, None
        return utils.close_task_window(closing)

    try:
        win, main_screen, experimenter_screen = utils.setup_task_window(
            screen_config,
            bg_rgb_255=bg,
            fullscreen=fullscreen,
            size=win_size,
            allow_same_screen=True,
        )
        bg_rect = utils.make_bg_rect(win, bg)
        mouse = event.Mouse(win=win)
        native_main_size = resolve_scene_size(
            main_screen,
            fullscreen=bool(fullscreen),
            requested_size=win_size,
            realized_size=tuple(win.size),
        )
        main_rotation_deg = software_stimulus_rotation(main_screen.rotation)
        subject_main_size = oriented_size(native_main_size, main_rotation_deg)
        maximum_frame_bytes = 0
        minimum_runtime_crop_fraction = 1.0
        for stream in video_streams.values():
            source_size = (int(stream["width"]), int(stream["height"]))
            crop_bounds = center_crop_bounds(
                source_size,
                subject_main_size,
                alignment=2,
            )
            cropped_width = crop_bounds[2] - crop_bounds[0]
            cropped_height = crop_bounds[3] - crop_bounds[1]
            maximum_frame_bytes = max(
                maximum_frame_bytes,
                cropped_width * cropped_height * 3,
            )
            minimum_runtime_crop_fraction = min(
                minimum_runtime_crop_fraction,
                (cropped_width * cropped_height)
                / float(source_size[0] * source_size[1]),
            )
        session_logs.set_eye_tracking_screen(native_main_size, main_rotation_deg)
    except BaseException:
        try:
            close_main_window()
        finally:
            session_logs.close()
        raise
    logger = session_logs.event_logger
    msg_logger = session_logs.message_logger
    behavior_logger = session_logs.behavior_logger
    frame_timing_logger = getattr(
        session_logs,
        "table_loggers",
        {},
    ).get("video_frame_timing")
    if behavior_logger is None:
        raise RuntimeError("play_video requires a behavior logger")
    pylogging.console.setLevel(pylogging.CRITICAL)

    pump_failure_logged = False

    def _drain_pump_edges() -> None:
        nonlocal pump_failure_logged
        if pump_controller is None:
            return
        for edge in pump_controller.drain_edges():
            logger.log_signal(
                trial_num=None,
                event="pump_on" if edge.active else "pump_off",
                timestamp_perf_ns=edge.actual_perf_ns,
                requested_timestamp_perf_ns=edge.requested_perf_ns,
                requested_duration=(
                    edge.pulse_duration_s if edge.active else None
                ),
            )
        if pump_controller.failure is not None and not pump_failure_logged:
            pump_failure_logged = True
            msg_logger.log(
                "ERROR",
                f"periodic_pump_failure error={pump_controller.failure}",
            )

    def _write_video_behavior_row(
        *,
        trial_num: int,
        chosen_video: Path,
        selected_clip,
        playback_info=None,
        failure_reason: str = "",
    ) -> None:
        playback = dict(playback_info or {})
        first_frame_time = (
            logger.task_time_ns(timestamp_perf_ns=playback["start_flip_perf_ns"])
            if playback.get("start_flip_perf_ns") is not None
            else None
        )
        last_frame_end_time = (
            logger.task_time_ns(timestamp_perf_ns=playback["last_frame_end_perf_ns"])
            if playback.get("last_frame_end_perf_ns") is not None
            else None
        )
        behavior_logger.writerow(
            {
                "trial_num": int(trial_num),
                **({
                    "reference_clip_name": reference_row["clip_name"] if reference_row else "",
                    "reference_video_name": reference_row["video_name"] if reference_row else "",
                    "reference_shown": int(reference_shown),
                } if references else {}),
                "pump_pulse_time": pump_pulse_time_seconds if pump_control is not None else "",
                "reward_interval": reward_interval if pump_control is not None else "",
                "source_video_path": str(
                    playback.get("video_path", chosen_video)
                ),
                "source_video_name": str(
                    playback.get("video_name", chosen_video.name)
                ),
                "source_duration_seconds": (
                    f"{float(playback.get('source_duration_s', selected_clip.source_duration_s)):.9f}"
                ),
                "source_clip_start_seconds": (
                    f"{float(playback.get('clip_start_s', selected_clip.start_s)):.9f}"
                ),
                "source_clip_end_seconds": (
                    f"{float(playback.get('clip_end_s', selected_clip.end_s)):.9f}"
                ),
                "requested_clip_duration_seconds": (
                    f"{float(selected_clip.requested_duration_s):.9f}"
                ),
                "scheduled_clip_duration_seconds": (
                    f"{float(selected_clip.duration_s):.9f}"
                ),
                "configured_video_frame_rate": (
                    f"{float(selected_clip.frame_rate):.9f}"
                ),
                "scheduled_video_frames": int(selected_clip.frame_count),
                "actual_source_start_seconds": (
                    f"{float(playback['actual_source_start_s']):.9f}"
                    if playback.get("actual_source_start_s") is not None
                    else ""
                ),
                "actual_source_last_frame_seconds": (
                    f"{float(playback['actual_source_last_frame_s']):.9f}"
                    if playback.get("actual_source_last_frame_s") is not None
                    else ""
                ),
                "first_frame_task_time_ns": (
                    str(first_frame_time)
                    if first_frame_time is not None
                    else ""
                ),
                "last_frame_end_task_time_ns": (
                    str(last_frame_end_time)
                    if last_frame_end_time is not None
                    else ""
                ),
                "displayed_duration_seconds": (
                    f"{float(playback['displayed_duration_s']):.9f}"
                    if playback.get("displayed_duration_s") is not None
                    else ""
                ),
                "display_frames": playback.get("frames_presented", ""),
                "aborted": int(
                    True if failure_reason else playback.get("aborted", False)
                ),
                "stop_reason": (
                    failure_reason
                    or playback.get("abort_reason")
                    or "completed"
                ),
                "dropped_frames": playback.get("dropped_frames", ""),
                "timing_misses": playback.get("late_frame_count", ""),
                "timing_validation_status": playback.get(
                    "timing_validation_status",
                    "",
                ),
                "timing_error_p95_milliseconds": (
                    f"{1000.0 * float(playback['timing_error_p95_s']):.6f}"
                    if playback.get("timing_error_p95_s") is not None
                    else ""
                ),
                "timing_error_maximum_milliseconds": (
                    f"{1000.0 * float(playback['timing_error_maximum_s']):.6f}"
                    if playback.get("timing_error_maximum_s") is not None
                    else ""
                ),
                "cadence_mismatches": playback.get(
                    "cadence_mismatch_count",
                    "",
                ),
                "source_pts_contiguous": (
                    int(bool(playback["source_pts_contiguous"]))
                    if "source_pts_contiguous" in playback
                    else ""
                ),
                "realized_refresh_hold_histogram": str(
                    playback.get("realized_refresh_hold_histogram", "")
                ),
                "main_vblank_validation_status": playback.get(
                    "main_vblank_validation_status",
                    "",
                ),
                "glx_swap_interval": (
                    playback.get("glx_swap_interval")
                    if playback.get("glx_swap_interval") is not None
                    else ""
                ),
                "main_vblank_delta_msc": (
                    playback.get("main_vblank_delta_msc")
                    if playback.get("main_vblank_delta_msc") is not None
                    else ""
                ),
                "main_vblank_expected_delta_msc": (
                    playback.get("main_vblank_expected_delta_msc")
                    if playback.get("main_vblank_expected_delta_msc")
                    is not None
                    else ""
                ),
                "main_vblank_delta_sbc": (
                    playback.get("main_vblank_delta_sbc")
                    if playback.get("main_vblank_delta_sbc") is not None
                    else ""
                ),
                "main_vblank_expected_delta_sbc": (
                    playback.get("main_vblank_expected_delta_sbc")
                    if playback.get("main_vblank_expected_delta_sbc")
                    is not None
                    else ""
                ),
                "scheduled_video_slots_skipped": playback.get(
                    "scheduled_video_slots_skipped",
                    "",
                ),
            }
        )

    def _write_video_frame_timing_rows(
        *,
        trial_num: int,
        playback_info,
    ) -> None:
        if frame_timing_logger is None:
            return
        playback = dict(playback_info or {})
        video_fps = float(
            playback.get("configured_video_frame_rate", 0.0) or 0.0
        )
        for record in playback.get("frame_timing_records", ()):
            source_frame_index = int(record["source_frame_index"])
            frame_timing_logger.writerow(
                {
                    "trial_num": int(trial_num),
                    "source_frame_index": source_frame_index,
                    "source_media_time_seconds": (
                        f"{float(record['source_media_time_s']):.9f}"
                    ),
                    "expected_source_time_seconds": (
                        f"{float(record['expected_source_pts_s']):.9f}"
                    ),
                    "source_pts_error_seconds": (
                        f"{float(record['source_pts_error_s']):.9f}"
                    ),
                    "expected_time_since_video_start_seconds": (
                        f"{source_frame_index / video_fps:.9f}"
                        if video_fps > 0.0
                        else ""
                    ),
                    "requested_task_time_ns": (
                        str(logger.task_time_ns(timestamp_perf_ns=record['flip_requested_perf_ns']))
                    ),
                    "expected_task_time_ns": (
                        str(logger.task_time_ns(float(record['expected_flip_perf_s'])))
                    ),
                    "task_time_ns": (
                        str(logger.task_time_ns(timestamp_perf_ns=record['actual_flip_perf_ns']))
                    ),
                    "timing_error_seconds": (
                        f"{float(record['timing_error_s']):.9f}"
                    ),
                    "planned_hold_refreshes": record.get(
                        "planned_hold_refreshes",
                        "",
                    ),
                    "realized_hold_refreshes": (
                        record.get("realized_hold_refreshes")
                        if record.get("realized_hold_refreshes") is not None
                        else ""
                    ),
                    "realized_hold_seconds": (
                        f"{float(record['realized_hold_s']):.9f}"
                        if record.get("realized_hold_s") is not None
                        else ""
                    ),
                    "boundary_status": record.get(
                        "boundary_status",
                        "",
                    ),
                }
            )

    task_failed = False
    try:
        if raspi:
            pump_outputs = DAQC2DigitalOutputs(
                address=daq_address,
                module_name=daq_module_name,
            )
            pump_controller = PeriodicDOUTPulseController(
                pump_outputs,
                bit=pump_pin,
                interval_s=float(reward_interval),
                pulse_duration_s=float(pump_pulse_time_seconds),
                reward_policy=screen_reward,
            )

        msg_logger.log(
            "INFO",
            f"session_start task=play_video config_name={resolved_config_name} session_dir={session_logs.session_dir}",
        )
        # Keep CPU 0 free while multiprocessing children and decoder threads
        # are created. The preview and ffpyplayer worker inherit this worker-only
        # mask. Only the main presentation thread is later moved to CPU 0.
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

        if pump_controller is not None:
            reward_anchor_s = time.perf_counter()
            if screen_reward is not None:
                screen_reward.toggle(now_s=reward_anchor_s)
            pump_controller.start(anchor_perf_s=reward_anchor_s)
            msg_logger.log(
                "INFO",
                (
                    f"periodic_pump_started daq_module={daq_module_name} "
                    f"daq_address={daq_address} pump_dout={pump_pin} "
                    f"reward_interval_s={float(reward_interval):.6f} "
                    f"pulse_duration_s={float(pump_pulse_time_seconds):.6f} "
                    f"schedule={'screen_fixation' if screen_reward is not None else 'absolute_onset'} "
                    "skip_missed_intervals=1"
                ),
            )
            if screen_reward is not None:
                msg_logger.log(
                    "INFO",
                    "reward_fixation area=subject_screen window_mode=rolling reset_on_reward=1 "
                    f"recent_seconds={screen_reward.RECENT_SECONDS} "
                    f"recent_fraction_gt={screen_reward.RECENT_THRESHOLD} "
                    f"interval_fraction_gt={screen_reward.INTERVAL_THRESHOLD}",
                )

        msg_logger.log(
            "INFO",
            f"resolved_screens main={describe_screen(main_screen)} experimenter={describe_screen(experimenter_screen)}",
        )
        for video_path, stream in video_streams.items():
            msg_logger.log(
                "INFO",
                (
                    f"video_source_validation file={video_path.name} "
                    f"codec={stream.get('codec_name')} "
                    f"profile={stream.get('profile')} "
                    f"pix_fmt={stream.get('pix_fmt')} "
                    f"size={stream.get('width')}x{stream.get('height')} "
                    f"avg_frame_rate={stream.get('avg_frame_rate')} "
                    f"r_frame_rate={stream.get('r_frame_rate')} "
                    f"playback_frame_rate={source_rates[video_path]:.6f} "
                    f"field_order={stream.get('field_order', 'unknown')} "
                    f"has_b_frames={stream.get('has_b_frames', 'unknown')} "
                    f"start_time={stream.get('start_time')} "
                    f"status=accepted"
                ),
            )
        msg_logger.log(
            "INFO",
            (
                f"video_requirements codec=hevc profile=Main pix_fmt=yuv420p "
                f"probed_once=1 n_video_paths={len(resolved_video_files)} "
                f"n_unique_videos={len(video_streams)} clip_duration_s={clip_duration_seconds:.6f} "
                f"num_clips={num_clips} "
                f"configured_video_fps={frame_rate_setting} "
                f"video_buffer_megabytes={video_buffer_megabytes:.3f} "
                f"minimum_runtime_crop_fraction="
                f"{minimum_runtime_crop_fraction:.6f} "
                f"seek_timeout_s={seek_timeout_seconds:.3f}"
            ),
        )
        if minimum_runtime_crop_fraction < 0.8:
            msg_logger.log(
                "WARN",
                (
                    "video_decode_efficiency runtime_crop_discards_pixels "
                    f"minimum_retained_fraction="
                    f"{minimum_runtime_crop_fraction:.6f} "
                    "recommendation=preprocess_to_subject_screen_aspect "
                    f"subject_size={int(subject_main_size[0])}x"
                    f"{int(subject_main_size[1])}"
                ),
            )
        if raspi:
            msg_logger.log(
                "INFO",
                (
                    "pi5_video_mode decoder=ffpyplayer "
                    f"sync_pin={sync_pin} pump_dout={pump_pin}"
                ),
            )
        msg_logger.log(
            "INFO",
            (
                "resolved_main_scene_size "
                f"native_size={native_main_size[0]}x{native_main_size[1]} "
                f"subject_size={subject_main_size[0]}x{subject_main_size[1]} "
                f"output_rotation={main_screen.rotation} "
                f"stimulus_rotation_deg={main_rotation_deg} "
                f"fullscreen={int(bool(fullscreen))} requested_win_size={win_size} "
                f"realized_win_size={tuple(win.size)}"
            ),
        )
        fps, frame_duration = utils.resolve_frame_rate(
            win,
            refresh_rate,
            msg_logger=msg_logger,
            context="play_video",
        )
        refresh_cadences = {}
        for rate, frame_count in clip_frame_counts.items():
            try:
                cadence = plan_video_refresh_cadence(frame_count, rate, fps)
            except ValueError as exc:
                msg_logger.log(
                    "ERROR",
                    f"video_monitor_cadence_unusable "
                    f"configured_video_fps={rate:.6f} "
                    f"monitor_fps={fps:.6f} error={exc}",
                )
                raise
            refresh_cadences[rate] = cadence
            effective_video_fps = frame_count / cadence.scheduled_display_duration_s
            cadence_error_hz = effective_video_fps - rate
            msg_logger.log(
                "INFO",
                (
                    f"video_cadence configured_video_fps={rate:.6f} "
                    f"monitor_fps={fps:.6f} nominal_refreshes_per_video_frame="
                    f"{cadence.nominal_refreshes_per_video_frame:.9f} "
                    f"refresh_hold_histogram="
                    f"{dict(cadence.refresh_count_histogram)} "
                    f"total_refreshes={cadence.total_refreshes} "
                    f"maximum_phase_error_s="
                    f"{cadence.maximum_absolute_phase_error_s:.9f} "
                    f"final_phase_error_s="
                    f"{cadence.final_phase_error_s:.9f} "
                    f"effective_video_fps={effective_video_fps:.9f} "
                    f"cadence_error_hz={cadence_error_hz:.9f} "
                    "schedule=absolute_source_time_nearest_vbl "
                    "source_frames=never_skip"
                ),
            )
        if experimenter_screen is not None:
            frame_publisher = SharedVideoFrameBuffer(maximum_frame_bytes)
            experimenter_preview = ExperimenterPreview(
                experimenter_screen,
                eye_tracking_shared=session_logs.eye_tracking_preview,
                pump_control=pump_control,
                task_label=resolved_config_name,
                start_perf_s=time.perf_counter(),
                update_interval_s=0.1,
            )
            experimenter_preview.clear_scene(
                bg_rgb_255=bg,
                main_size=native_main_size,
                main_rotation_deg=main_rotation_deg,
            )
            msg_logger.log(
                "INFO",
                (
                    f"experimenter_video_mirror mode=single_decode_latest_frame_wins "
                    f"shared_memory={frame_publisher.name} capacity_bytes={maximum_frame_bytes}"
                    f" slots={frame_publisher.slot_count} publish_interval_s=0.1 "
                    "vsync=disabled_on_experimenter_output "
                    "main_swap_reference_unchanged=1 "
                    "frame_pacing=new_source_frame"
                ),
            )

        utils.configure_sync_bar(
            win, sync_bar, sync_pin=sync_pin, event_logger=logger,
            block_context_symbol=block_context_symbol,
            session_logs=session_logs, screen_config=screen_config,
            experimenter_preview=experimenter_preview,
            rotation_degrees=main_rotation_deg,
            frame_duration_s=frame_duration, msg_logger=msg_logger,
        )
        main_vblank = utils.verify_task_window_vblank(win)
        primary_lease = main_vblank.primary_lease
        main_vblank_status = (
            "confirmed"
            if main_vblank.swap_interval == 1
            else "platform_not_applicable"
        )
        msg_logger.log(
            "INFO",
            (
                "main_vblank_reference phase=post_preview "
                f"output={main_screen.name} "
                f"refresh_sync_requested="
                f"{int(main_vblank.refresh_sync_requested)} "
                f"xrandr_primary_changed={int(primary_lease.changed)} "
                f"xrandr_detail={main_vblank.primary_verification_detail} "
                f"swap_interval={main_vblank.swap_interval!r} "
                f"swap_interval_detail={main_vblank.swap_interval_detail} "
                "secondary_drawable_independent=1 "
                f"status={main_vblank_status}"
            ),
        )

        def _pin_main_for_playback() -> None:
            if not main_cpu_affinity:
                return
            main_ok, main_detail = set_process_cpu_affinity(main_cpu_affinity)
            if main_ok:
                msg_logger.log("INFO", f"cpu_affinity_main_phase {main_detail}")
                return

            msg_logger.log("WARN", f"cpu_affinity_main_phase_failed {main_detail}")
            restore_affinity = affinity_plan.get("current_affinity")
            if parent_staged_off_main_core and restore_affinity:
                restore_ok, restore_detail = set_process_cpu_affinity(restore_affinity)
                if restore_ok:
                    msg_logger.log("WARN", f"cpu_affinity_restore_after_failure {restore_detail}")
                else:
                    msg_logger.log("WARN", f"cpu_affinity_restore_failed {restore_detail}")

        def _stage_main_for_decoder() -> None:
            if not worker_cpu_affinity:
                return
            staged_ok, staged_detail = set_process_cpu_affinity(worker_cpu_affinity)
            if staged_ok:
                msg_logger.log("INFO", f"cpu_affinity_decoder_phase {staged_detail}")
                return

            msg_logger.log("WARN", f"cpu_affinity_decoder_phase_failed {staged_detail}")
            restore_affinity = affinity_plan.get("current_affinity")
            if restore_affinity:
                restore_ok, restore_detail = set_process_cpu_affinity(restore_affinity)
                if restore_ok:
                    msg_logger.log("WARN", f"cpu_affinity_restore_after_decoder_failure {restore_detail}")
                else:
                    msg_logger.log("WARN", f"cpu_affinity_restore_failed {restore_detail}")

        msg_logger.log(
            "INFO",
            f"task_ready monitor_fps={fps:.6f} video_fps={frame_rate_setting} n_video_paths={len(resolved_video_files)} clip_duration_s={clip_duration_seconds:.6f} num_clips={num_clips}",
        )

        try:
            event.clearEvents(eventType="mouse")
            mouse.clickReset()
        except Exception:
            pass
        playback_info = None
        played_videos = 0
        stop_reason = "done"

        def _external_abort_reason():
            if pump_controller is not None and pump_controller.failed:
                return "pump_failure"
            if experimenter_preview is not None and experimenter_preview.poll():
                return "experimenter_exit"
            tracker = getattr(session_logs, "eye_tracking", None)
            if tracker is not None:
                tracker.check_recording_error()
            return False

        def apply_reward_settings(values, timestamp_ns):
            def publish_timing():
                pump_controller.set_timing(
                    interval_s=values["reward_interval"], pulse_duration_s=values["pump_pulse_time"],
                )

            if screen_reward is not None:
                # Never wait for the gaze worker. Publish timing only after
                # acquiring its policy without blocking, then reset history.
                return screen_reward.try_configure(
                    reward_interval=values["reward_interval"], now_s=timestamp_ns / 1e9,
                    before_update=publish_timing,
                ) is not None
            publish_timing()
            return True

        def _clip_onset(perf_s):
            # Retain the first flip even if the decoder later fails. Defer
            # cadence logging and shuffle advancement until playback stops.
            nonlocal clip_onset_s
            clip_onset_s = perf_s
            if experimenter_preview is not None:
                experimenter_preview.mark_video_started(perf_s)

        while played_videos < num_clips:
            utils.service_sync_bar(win)
            if pump_control is not None:
                values = pump_control.settings.apply_pending(msg_logger, on_apply=apply_reward_settings)
                pump_pulse_time_seconds, reward_interval = values["pump_pulse_time"], values["reward_interval"]
            _drain_pump_edges()
            if pump_controller is not None and pump_controller.failed:
                raise RuntimeError(
                    f"Periodic pump output failed: {pump_controller.failure}"
                )
            if experimenter_preview is not None and experimenter_preview.poll():
                stop_reason = "experimenter_exit"
                msg_logger.log("WARN", "experimenter_exit_before_video")
                break
            reference_row = references.choose() if references else None
            clip_onset_s = None
            reference_shown = False
            playback_info = None
            if reference_row:
                chosen_video, selected_clip = reference_clips[reference_row["clip_name"]]
            else:
                source = selection_rng.choices(video_sources, weights=source_weights, k=1)[0]
                chosen_video = source.path
                selected_clip = select_random_video_clip(
                    video_streams[chosen_video], clip_duration_seconds,
                    rng=selection_rng, frame_rate=source_rates[chosen_video], bounds_s=source.bounds_s,
                )
            chosen_stream = video_streams[chosen_video]
            if experimenter_preview is not None and frame_publisher is not None:
                preview_crop_bounds = center_crop_bounds(
                    (
                        int(chosen_stream["width"]),
                        int(chosen_stream["height"]),
                    ),
                    subject_main_size,
                    alignment=2,
                )
                preview_frame_size = (
                    preview_crop_bounds[2] - preview_crop_bounds[0],
                    preview_crop_bounds[3] - preview_crop_bounds[1],
                )
                experimenter_preview.play_shared_video(
                    shared_frame_buffer=frame_publisher.descriptor(),
                    minimum_sequence=frame_publisher.sequence + 1,
                    video_size=preview_frame_size,
                    bg_rgb_255=bg,
                    main_size=native_main_size,
                    main_rotation_deg=main_rotation_deg,
                )
            try:
                try:
                    playback_info = utils.play_video_fill_screen(
                        win=win,
                        video_path=chosen_video,
                        logger=logger,
                        bg_rect=bg_rect,
                        msg_logger=msg_logger,
                        allow_escape=True,
                        stop_on_mouse_click=False,
                        mouse=mouse,
                        ffprobe_bin=ffprobe_bin,
                        external_abort_checker=_external_abort_reason,
                        trial_num=played_videos + 1,
                        stream_info=chosen_stream,
                        frame_publisher=frame_publisher,
                        frame_publish_interval_s=0.1,
                        clip_start_s=selected_clip.start_s,
                        clip_duration_s=selected_clip.duration_s,
                        requested_clip_duration_s=(
                            selected_clip.requested_duration_s
                        ),
                        video_frame_rate=selected_clip.frame_rate,
                        video_frame_count=selected_clip.frame_count,
                        display_refresh_rate=fps,
                        refresh_cadence=refresh_cadences[selected_clip.frame_rate],
                        video_buffer_bytes=video_buffer_bytes,
                        seek_timeout_s=seek_timeout_seconds,
                        decoder_ready_callback=_pin_main_for_playback,
                        video_onset_callback=(
                            _clip_onset if references else
                            experimenter_preview.mark_video_started
                            if experimenter_preview is not None
                            else None
                        ),
                        stimulus_rotation_degrees=main_rotation_deg,
                        native_target_size=native_main_size,
                    )
                except VideoPlaybackFailure as exc:
                    playback_info = exc.playback_info
                    raise
                finally:
                    # Keep future children off the reserved presentation core.
                    _stage_main_for_decoder()
                    if references:
                        playback = playback_info or {}
                        onset_ns = playback.get("start_flip_perf_ns")
                        if onset_ns is None and clip_onset_s is not None:
                            onset_ns = round(clip_onset_s * 1e9)
                        if onset_ns is not None or (playback.get("frames_presented") or 0) > 0:
                            reference_shown = reference_row is not None
                            references.record_reveal(
                                trial_num=played_videos + 1, onset_ns=onset_ns,
                                selected_clip=selected_clip, message_logger=msg_logger,
                            )
            except Exception as exc:
                failure_reason = exc.reason if isinstance(exc, VideoPlaybackFailure) else f"playback_error:{type(exc).__name__}"
                msg_logger.log(
                    "ERROR",
                    f"video_trial_failed trial_num={played_videos + 1} "
                    f"file={chosen_video.name} reason={failure_reason} "
                    f"error={exc}",
                )
                _write_video_frame_timing_rows(trial_num=played_videos + 1, playback_info=playback_info)
                _write_video_behavior_row(
                    trial_num=played_videos + 1,
                    chosen_video=chosen_video,
                    selected_clip=selected_clip,
                    playback_info=playback_info,
                    failure_reason=failure_reason,
                )
                session_logs.flush()
                raise
            _write_video_frame_timing_rows(
                trial_num=played_videos + 1,
                playback_info=playback_info,
            )
            _drain_pump_edges()
            if playback_info.get("abort_reason") == "pump_failure":
                _write_video_behavior_row(
                    trial_num=played_videos + 1,
                    chosen_video=chosen_video,
                    selected_clip=selected_clip,
                    playback_info=playback_info,
                )
                session_logs.flush()
                raise RuntimeError(
                    f"Periodic pump output failed: {pump_controller.failure if pump_controller is not None else 'unknown error'}"
                )
            played_videos += 1
            _write_video_behavior_row(
                trial_num=played_videos,
                chosen_video=chosen_video,
                selected_clip=selected_clip,
                playback_info=playback_info,
            )
            if experimenter_preview is not None:
                experimenter_preview.clear_scene(
                    bg_rgb_255=bg,
                    main_size=native_main_size,
                    main_rotation_deg=main_rotation_deg,
                )
            session_logs.flush()
            if playback_info["aborted"]:
                stop_reason = playback_info.get("abort_reason") or "aborted"
                break

        msg_logger.log(
            "INFO",
            (
                f"session_end status={stop_reason} played_videos={played_videos} "
                f"stop_reason={stop_reason} "
                f"last_video={playback_info['video_name'] if playback_info is not None else ''}"
            ),
        )
        return stop_reason
    except BaseException:
        task_failed = True
        raise
    finally:
        cleanup_error = None
        if pump_controller is not None:
            try:
                pump_controller.stop()
            except Exception as exc:
                cleanup_error = exc
                msg_logger.log("ERROR", f"periodic_pump_cleanup_failed error={exc}")
            _drain_pump_edges()
        utils.finish_block_sync(win, suppress_errors=True)
        if experimenter_preview is not None:
            try:
                experimenter_preview.close()
            except Exception:
                pass
        if frame_publisher is not None:
            try:
                frame_publisher.close()
            except Exception:
                pass
        try:
            restore_detail = close_main_window()
            msg_logger.log(
                "INFO",
                f"main_vblank_reference_restored detail={restore_detail}",
            )
        except Exception as exc:
            msg_logger.log(
                "WARN",
                "main_vblank_reference_restore_failed "
                f"error={type(exc).__name__}: {exc}",
            )
        try:
            session_logs.close()
        except Exception as exc:
            if cleanup_error is None:
                cleanup_error = exc
        if cleanup_error is not None and not task_failed:
            raise cleanup_error


def main():
    args = parse_args()
    cfg = {}
    if args.config:
        cfg = load_config(args.config)
        validate_config(
            cfg,
            required=[
                "config_name",
                "output_dir",
                "video_files",
                "clip_duration_seconds",
                "num_clips",
            ],
        )

    def _get(name, default=None):
        val = getattr(args, name, None)
        if val is not None:
            return val
        return cfg.get(name, default)

    sync_bar = cfg.get("sync_bar")
    if args.sync_pin is not None:
        sync_bar = {**(sync_bar or {}), "sync_pin": args.sync_pin}

    def _optional_float(name):
        value = _get(name, None)
        return None if value is None else float(value)

    screen_config = load_screen_config(
        cfg,
        cli_main=args.main_screen,
        cli_experimenter=args.experimenter_screen,
    )
    daq_cfg = cfg.get("daq", {})

    try:
        stop_reason = run_task(
            block_context_symbol=cfg.get("block_context_symbol"),
            reference=cfg.get("reference"),
            reference_info=cfg.get("reference_info"),
            network_events_config=load_network_event_settings(cfg, config_path=args.config),
            eye_tracking_config=load_eye_tracking_settings(cfg),
            video_files=_get("video_files", []),
            clip_duration_seconds=_get("clip_duration_seconds", None),
            output_dir=_get("output_dir", "./logs"),
            num_clips=_get("num_clips", None),
            seed=_get("seed", None),
            fullscreen=bool(_get("fullscreen", cfg.get("fullscreen", True))),
            win_size=tuple(_get("win_size", cfg.get("win_size", None))) if _get("win_size", None) else None,
            bg=tuple(_get("bg", cfg.get("bg", (0, 0, 0)))),
            refresh_rate=_get("refresh_rate", cfg.get("refresh_rate", cfg.get("refrech_rate", None))),
            frame_rate=_get("frame_rate", 30.0),
            video_buffer_megabytes=float(
                _get(
                    "video_buffer_megabytes",
                    cfg.get(
                        "video_buffer_megabytes",
                        DEFAULT_BUFFER_BYTES / (1024 * 1024),
                    ),
                )
            ),
            config_name=_get("config_name", cfg.get("config_name", "play_video")),
            ffprobe_bin=_get("ffprobe", cfg.get("ffprobe", "ffprobe")),
            screen_config=screen_config,
            raspi=bool(_get("raspi", is_raspberry_pi())),
            sync_pin=_get("sync_pin", 18),
            sync_bar=sync_bar,
            seek_timeout_seconds=float(
                _get("seek_timeout_seconds", cfg.get("seek_timeout_seconds", 30.0))
            ),
            daq_address=int(
                _get("daq_address", daq_cfg.get("address", cfg.get("daq_address", 0)))
            ),
            daq_module_name=str(
                _get(
                    "daq_module",
                    daq_cfg.get(
                        "module_name",
                        cfg.get("daq_module_name", "piplates.DAQC2plate"),
                    ),
                )
            ),
            pump_pin=int(_get("pump_pin", cfg.get("pump_pin", 0))),
            pump_pulse_time_seconds=_optional_float("pump_pulse_time_seconds"),
            reward_interval=_optional_float("reward_interval"),
        )
        if stop_reason != "done":
            sys.exit(USER_EXIT_CODE)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
