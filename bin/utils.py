"""
Utility helpers for PsychoPy tasks (simplified).
Robust transparency on all platforms by using RGB + alpha MASK for ImageStim.
Also supports loading SVG by rasterizing to a requested pixel size (via cairosvg).

Modularity helpers included:
- make_bg_rect: create a full-window background rect in one call.
- make_onset_cue_stim: build a checker, dotted checker, or blob ImageStim with a Gaussian alpha mask.
- make_initiation_cue_stims: build matched idle and pressed initiation cues.
"""
from pathlib import Path
import math
import random
from typing import List, Tuple, Optional, Dict, Union, Callable, Any, Sequence
import io
import multiprocessing as mp
import queue
import traceback

import numpy as np
from PIL import Image
from psychopy import visual, event
import time
from .screen import (
    build_reward_hit_boxes,
    compute_aspect_cover_size,
    enforce_window_vsync,
    initialize_psychopy_window,
    MainDisplayVBlankSession,
    oriented_size,
    resolve_task_screens,
    resolve_window_frame_rate,
    serialize_preview_image,
)
from .frame_timing import (
    FrameTransitionScheduler,
    arm_flip_timestamp,
    capture_perf_counter_on_flip,
    flip_submission_time,
    flip_with_timestamps,
    plan_frame_duration,
    wait_until_flip_submission,
)
from .glx_timing import query_glx_swap_interval, query_glx_sync_values
from .buffered_video import (
    BufferedVideoFrameStream,
    DEFAULT_BUFFER_BYTES,
    VideoBufferUnderrun,
    VideoPreparationAborted,
)
from .video_playback import (
    SharedVideoFrameBuffer,
    VideoPlaybackFailure,
    VideoRefreshCadence,
    center_crop_bounds,
    make_rgb_video_stim,
    plan_video_refresh_cadence,
    probe_video_stream,
    upload_rgb_texture,
    video_duration_seconds,
    video_time_origin_seconds,
)
from . import svg_rendering
from .svg_rendering import _rasterize_svg_to_rgba, rasterize_svg, rasterize_svg_with_color
from .stimulus_files import (
    load_color_palette as _load_color_palette,
    load_shape_definitions as _load_shape_definitions,
    split_background_from_palette as _split_background_from_palette,
)
from .touch_input import (
    AFC_HOLD_CONFIRMATION_WINDOW_S,
    AFC_HOLD_HITBOX_SCALE,
    AFC_HOLD_MAX_BREAK_S,
    AFC_INPUT_POLL_INTERVAL_S,
    AFC_TOUCH_ACQUIRE_WINDOW_S,
    MousePressTracker,
    TouchHoldTracker,
)
from .dot_fixation import FIXATION_UNAVAILABLE
from .automatic_recalibration import set_recalibration_targets
from .initiation import build_initiation_cue_image
from .participant_view import ParticipantView
from .afc_geometry import prepare_afc_placement
from .image_stim import make_image_stim

# Global debug flag: when True, utilities may write debug files (PNG) to logs/
# Default is False; tasks can enable it via CLI (--debug) or config.
DEBUG = False


def set_debug(value: bool):
    global DEBUG
    DEBUG = bool(value)
    svg_rendering.DEBUG = DEBUG

# File types
RASTER_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
VECTOR_EXTS = {".svg"}
IMAGE_EXTS = RASTER_EXTS | VECTOR_EXTS  # for discovery
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".mpeg", ".mpg", ".m4v", ".wmv"}

NON_ASSOCIATED_SHAPE_IDS: Tuple[int, ...] = tuple(range(14, 28))


def find_image_files(images_dir: str, recursive: bool = False) -> List[Path]:
    p = Path(images_dir)
    if not p.exists() or not p.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if recursive:
        files = [f for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXTS]
    else:
        files = [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
    return sorted(files)


def find_video_files(videos_dir: str, recursive: bool = False) -> List[Path]:
    p = Path(videos_dir)
    if not p.exists() or not p.is_dir():
        raise FileNotFoundError(f"Video directory not found: {videos_dir}")
    if recursive:
        files = [f for f in p.rglob("*") if f.suffix.lower() in VIDEO_EXTS]
    else:
        files = [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXTS]
    return sorted(files)


def sample_images(files: List[Path], n: int, seed: Optional[int] = None) -> List[Path]:
    if seed is not None:
        random.seed(seed)
    if not files:
        return []
    return random.sample(files, n) if n <= len(files) else [random.choice(files) for _ in range(n)]


def rgb255_to_psychopy(rgb_255: Tuple[int, int, int]) -> List[float]:
    arr = np.clip(np.array(rgb_255, dtype=float), 0, 255)
    return ((arr / 127.5) - 1).tolist()  # 0->-1, 127.5->0, 255->1


def setup_window(
    bg_rgb_255: Tuple[int, int, int] = (128, 128, 128),
    fullscreen: bool = True,
    size: Optional[Tuple[int, int]] = None,
    screen_info=None,
    sync_to_refresh: bool = True,
):
    from .task_lifecycle import signal_task_window_ready

    color = rgb255_to_psychopy(bg_rgb_255)
    win_kwargs = dict(
        color=color,
        colorSpace="rgb",
        units="pix",
        allowStencil=False,
        waitBlanking=bool(sync_to_refresh),
    )
    win = initialize_psychopy_window(
        visual,
        screen_info,
        fullscreen=fullscreen,
        size=size,
        sync_to_refresh=sync_to_refresh,
        # The launcher removes its main-output curtain before activation and
        # strict realized-rectangle verification.
        on_window_ready=signal_task_window_ready,
        **win_kwargs,
    )
    return win


def setup_task_window(
    screen_config=None,
    *,
    bg_rgb_255: Tuple[int, int, int] = (128, 128, 128),
    fullscreen: bool = True,
    size: Optional[Tuple[int, int]] = None,
    allow_same_screen: bool = True,
):
    """Open the one verified, VBlank-synchronized subject task window."""
    main_screen, experimenter_screen = resolve_task_screens(
        screen_config,
        allow_same_screen=allow_same_screen,
    )
    vblank_session = MainDisplayVBlankSession.acquire(main_screen)
    win = None
    try:
        win = setup_window(
            bg_rgb_255=bg_rgb_255,
            fullscreen=fullscreen,
            size=size,
            screen_info=main_screen,
            sync_to_refresh=True,
        )
        win._neuro_tasks_main_vblank_session = vblank_session
        vblank_session.validate(win, reassert=False)
    except BaseException:
        try:
            if win is not None:
                vblank_session.close(win)
            else:
                vblank_session.release_primary()
        except Exception:
            pass
        raise
    return win, main_screen, experimenter_screen


def verify_task_window_vblank(win) -> MainDisplayVBlankSession:
    """Revalidate the shared main-output contract after other windows start."""
    session = getattr(win, "_neuro_tasks_main_vblank_session", None)
    if not isinstance(session, MainDisplayVBlankSession):
        raise RuntimeError("window was not created by setup_task_window")
    return session.validate(win)


def close_task_window(win) -> str:
    """Close a shared task window and restore its previous primary output."""
    session = getattr(win, "_neuro_tasks_main_vblank_session", None)
    if not isinstance(session, MainDisplayVBlankSession):
        raise RuntimeError("window was not created by setup_task_window")
    sync_display = getattr(win, "_neuro_tasks_sync_display", None)
    try:
        try:
            finish_block_sync(win)
        finally:
            if sync_display is not None:
                sync_display.close()
    finally:
        result = session.close(win)
    return result


def finish_block_sync(win, *, suppress_errors=False):
    """Finish the mask/footer before releasing acquisition or display resources."""
    callback = getattr(win, "_neuro_tasks_finish_sync", None)
    if callback is not None:
        try:
            callback()
        except Exception:
            if not suppress_errors:
                raise


def configure_sync_bar(win, config=None, **kwargs):
    from .block_sync import configure_task_sync
    return configure_task_sync(win, config, **kwargs)


def service_sync_bar(win, *, deadline_perf_s=None):
    from .frame_timing import service_background_presenter
    if getattr(win, "_neuro_tasks_sync_display", None) is not None:
        service_background_presenter(deadline_perf_s=deadline_perf_s)


def _log_message(msg_logger, level: str, message: str) -> None:
    if msg_logger is None:
        return
    try:
        msg_logger.log(level, message)
    except Exception:
        pass


def _flush_message_logger(msg_logger) -> None:
    """Make pre/post-playback diagnostics visible without I/O between frames."""
    if msg_logger is None:
        return
    try:
        msg_logger.flush()
    except Exception:
        pass


def _summarize_video_frame_timing(
    frame_records: Sequence[Dict[str, Any]],
    *,
    clip_offset_perf_s: Optional[float],
    expected_frame_count: int,
    video_frame_rate: float,
    display_refresh_rate: float,
    planned_refresh_counts: Sequence[int],
    timing_failure_threshold_s: float,
    aborted: bool,
    source_frames_skipped: int,
) -> Dict[str, Any]:
    """Validate realized source-frame boundaries after the critical sequence.

    The returned rows retain every source PTS and flip timestamp for an
    auditable sidecar log.  All analysis happens after the final clear flip, so
    this validation cannot perturb presentation timing.
    """
    rows = [dict(record) for record in frame_records]
    actual_frame_count = len(rows)
    complete = (
        not aborted
        and actual_frame_count == int(expected_frame_count)
        and clip_offset_perf_s is not None
    )
    first_flip_perf_s = (
        float(rows[0]["actual_flip_perf_s"]) if rows else None
    )
    boundary_errors_s: list[float] = []
    source_pts_errors_s: list[float] = []
    realized_histogram: dict[int, int] = {}
    cadence_mismatch_count = 0
    monotonic = True

    for frame_index, row in enumerate(rows):
        actual_flip_perf_s = float(row["actual_flip_perf_s"])
        expected_flip_perf_s = (
            actual_flip_perf_s
            if first_flip_perf_s is None
            else first_flip_perf_s + frame_index / video_frame_rate
        )
        timing_error_s = actual_flip_perf_s - expected_flip_perf_s
        expected_source_pts_s = float(row["expected_source_pts_s"])
        source_pts_error_s = (
            float(row["source_media_time_s"]) - expected_source_pts_s
        )
        boundary_errors_s.append(timing_error_s)
        source_pts_errors_s.append(source_pts_error_s)
        row["expected_flip_perf_s"] = expected_flip_perf_s
        row["timing_error_s"] = timing_error_s
        row["source_pts_error_s"] = source_pts_error_s
        row["boundary_status"] = (
            "MISS"
            if abs(timing_error_s) > timing_failure_threshold_s
            else "OK"
        )

        next_boundary_perf_s: Optional[float]
        if frame_index + 1 < actual_frame_count:
            next_boundary_perf_s = float(
                rows[frame_index + 1]["actual_flip_perf_s"]
            )
        elif clip_offset_perf_s is not None:
            next_boundary_perf_s = float(clip_offset_perf_s)
        else:
            next_boundary_perf_s = None
        planned_hold = (
            int(planned_refresh_counts[frame_index])
            if frame_index < len(planned_refresh_counts)
            else None
        )
        row["planned_hold_refreshes"] = planned_hold
        row["realized_hold_refreshes"] = None
        row["realized_hold_s"] = None
        if next_boundary_perf_s is not None:
            interval_s = next_boundary_perf_s - actual_flip_perf_s
            monotonic = monotonic and interval_s > 0.0
            realized_hold = max(
                0,
                int(math.floor(interval_s * display_refresh_rate + 0.5)),
            )
            row["realized_hold_s"] = interval_s
            row["realized_hold_refreshes"] = realized_hold
            realized_histogram[realized_hold] = (
                realized_histogram.get(realized_hold, 0) + 1
            )
            early_clear = not complete and frame_index == actual_frame_count - 1
            if not early_clear and planned_hold is not None and realized_hold != planned_hold:
                cadence_mismatch_count += 1

    offset_timing_error_s = None
    if complete and first_flip_perf_s is not None:
        expected_offset_perf_s = (
            first_flip_perf_s + expected_frame_count / video_frame_rate
        )
        offset_timing_error_s = (
            float(clip_offset_perf_s) - expected_offset_perf_s
        )
        boundary_errors_s.append(offset_timing_error_s)

    absolute_errors_s = sorted(abs(value) for value in boundary_errors_s)

    def _percentile(fraction: float) -> float:
        if not absolute_errors_s:
            return math.nan
        if len(absolute_errors_s) == 1:
            return absolute_errors_s[0]
        position = fraction * (len(absolute_errors_s) - 1)
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return absolute_errors_s[lower]
        weight = position - lower
        return (
            absolute_errors_s[lower] * (1.0 - weight)
            + absolute_errors_s[upper] * weight
        )

    timing_miss_count = sum(
        abs(value) > timing_failure_threshold_s
        for value in boundary_errors_s
    )
    source_pts_contiguous = bool(
        actual_frame_count > 0
        and len(source_pts_errors_s) == actual_frame_count
        and all(
            abs(value) <= max(1e-4, 0.05 / video_frame_rate)
            for value in source_pts_errors_s
        )
    )
    if (
        not complete
        or source_frames_skipped
        or not monotonic
        or not source_pts_contiguous
    ):
        status = "FAIL"
    elif timing_miss_count or cadence_mismatch_count:
        status = "WARN"
    else:
        status = "PASS"

    displayed_duration_s = (
        float(clip_offset_perf_s) - first_flip_perf_s
        if complete and first_flip_perf_s is not None
        else None
    )
    effective_frame_rate = (
        expected_frame_count / displayed_duration_s
        if displayed_duration_s is not None and displayed_duration_s > 0.0
        else math.nan
    )
    planned_histogram: dict[int, int] = {}
    for hold in planned_refresh_counts:
        hold = int(hold)
        planned_histogram[hold] = planned_histogram.get(hold, 0) + 1

    return {
        "status": status,
        "complete": bool(complete),
        "frame_count": actual_frame_count,
        "source_pts_contiguous": source_pts_contiguous,
        "maximum_source_pts_error_s": max(
            (abs(value) for value in source_pts_errors_s),
            default=0.0,
        ),
        "timing_miss_count": int(timing_miss_count),
        "cadence_mismatch_count": int(cadence_mismatch_count),
        "maximum_absolute_timing_error_s": max(
            absolute_errors_s,
            default=math.nan,
        ),
        "median_absolute_timing_error_s": _percentile(0.5),
        "p95_absolute_timing_error_s": _percentile(0.95),
        "offset_timing_error_s": offset_timing_error_s,
        "monotonic": bool(monotonic),
        "planned_hold_histogram": planned_histogram,
        "realized_hold_histogram": realized_histogram,
        "nonuniform_cadence": len(planned_histogram) > 1,
        "displayed_duration_s": displayed_duration_s,
        "effective_frame_rate": effective_frame_rate,
        "timing_failure_threshold_s": timing_failure_threshold_s,
        "rows": rows,
    }


def play_video_fill_screen(
    win: visual.Window,
    video_path: Union[str, Path],
    logger=None,
    bg_rect=None,
    msg_logger=None,
    allow_escape: bool = True,
    stop_on_mouse_click: bool = False,
    mouse: Optional[event.Mouse] = None,
    ffprobe_bin: str = "ffprobe",
    external_abort_checker: Optional[Callable[[], bool]] = None,
    trial_num: Optional[int] = None,
    stream_info: Optional[Dict[str, Any]] = None,
    frame_publisher: Optional[SharedVideoFrameBuffer] = None,
    frame_publish_interval_s: float = 0.0,
    clip_start_s: float = 0.0,
    clip_duration_s: Optional[float] = None,
    seek_timeout_s: float = 15.0,
    decoder_ready_callback: Optional[Callable[[], None]] = None,
    video_onset_callback: Optional[Callable[[float], None]] = None,
    stimulus_rotation_degrees: float = 0.0,
    native_target_size: Optional[Sequence[float]] = None,
    video_frame_rate: float = 30.0,
    video_frame_count: Optional[int] = None,
    requested_clip_duration_s: Optional[float] = None,
    display_refresh_rate: Optional[float] = None,
    refresh_cadence: Optional[VideoRefreshCadence] = None,
    video_buffer_bytes: int = DEFAULT_BUFFER_BYTES,
) -> Dict[str, Any]:
    """Present an exact frame sequence prepared by an ffpyplayer worker."""
    video_file = Path(video_path)
    if stream_info is None and not video_file.is_file():
        raise FileNotFoundError(f"Video file not found: {video_file}")

    stream = dict(stream_info or {})
    if not stream:
        stream = probe_video_stream(video_file, ffprobe_bin=ffprobe_bin)

    frame_publish_interval_s = float(frame_publish_interval_s)
    if frame_publish_interval_s < 0.0:
        raise ValueError("frame_publish_interval_s cannot be negative")
    source_duration_s = video_duration_seconds(stream)
    source_time_origin_s = video_time_origin_seconds(stream)
    clip_start_s = float(clip_start_s)
    if clip_duration_s is None:
        clip_duration_s = (
            source_time_origin_s + source_duration_s - clip_start_s
        )
    clip_duration_s = float(clip_duration_s)
    if not math.isfinite(clip_start_s) or clip_start_s < 0.0:
        raise ValueError("clip_start_s must be a finite non-negative value")
    if not math.isfinite(clip_duration_s) or clip_duration_s <= 0.0:
        raise ValueError("clip_duration_s must be a positive finite value")
    source_end_s = source_time_origin_s + source_duration_s
    if source_duration_s > 0.0 and (
        clip_start_s < source_time_origin_s - 1e-6
        or clip_start_s + clip_duration_s > source_end_s + 1e-6
    ):
        raise ValueError(
            f"Requested clip {clip_start_s:.6f}-"
            f"{clip_start_s + clip_duration_s:.6f}s exceeds source PTS range "
            f"{source_time_origin_s:.6f}-{source_end_s:.6f}s"
        )

    video_frame_rate = float(video_frame_rate)
    if not math.isfinite(video_frame_rate) or video_frame_rate <= 0.0:
        raise ValueError("video_frame_rate must be a positive finite value")
    display_refresh_rate = float(
        video_frame_rate
        if display_refresh_rate is None
        else display_refresh_rate
    )
    if not math.isfinite(display_refresh_rate) or display_refresh_rate <= 0.0:
        raise ValueError(
            "display_refresh_rate must be a positive finite value"
        )
    display_frame_period_s = 1.0 / display_refresh_rate
    requested_clip_duration_s = float(
        clip_duration_s
        if requested_clip_duration_s is None
        else requested_clip_duration_s
    )
    if (
        not math.isfinite(requested_clip_duration_s)
        or requested_clip_duration_s <= 0.0
    ):
        raise ValueError("requested_clip_duration_s must be positive and finite")
    if video_frame_count is None:
        video_frame_count = plan_frame_duration(
            clip_duration_s,
            video_frame_rate,
            minimum_frames=1,
        ).frame_count
    video_frame_count = int(video_frame_count)
    if video_frame_count <= 0:
        raise ValueError("video_frame_count must be positive")
    if refresh_cadence is None:
        refresh_cadence = plan_video_refresh_cadence(
            video_frame_count,
            video_frame_rate,
            display_refresh_rate,
        )
    elif (
        refresh_cadence.video_frame_count != video_frame_count
        or not math.isclose(
            refresh_cadence.video_frame_rate,
            video_frame_rate,
            rel_tol=0.0,
            abs_tol=1e-9,
        )
        or not math.isclose(
            refresh_cadence.display_refresh_rate,
            display_refresh_rate,
            rel_tol=0.0,
            abs_tol=1e-9,
        )
    ):
        raise ValueError(
            "refresh_cadence does not match this clip and display"
        )
    scheduled_display_duration_s = (
        refresh_cadence.scheduled_display_duration_s
    )
    effective_video_frame_rate = (
        video_frame_count / scheduled_display_duration_s
    )
    video_buffer_bytes = int(video_buffer_bytes)
    if video_buffer_bytes <= 0:
        raise ValueError("video_buffer_bytes must be positive")
    rotation_degrees = float(stimulus_rotation_degrees)
    if not math.isfinite(rotation_degrees):
        raise ValueError("stimulus_rotation_degrees must be finite")

    video_size = (
        int(stream.get("width", 0) or 0),
        int(stream.get("height", 0) or 0),
    )
    if min(video_size) <= 0:
        raise ValueError("video stream width and height must be positive")
    native_size = tuple(native_target_size or tuple(win.size))
    subject_target_size = oriented_size(native_size, rotation_degrees)
    crop_bounds = center_crop_bounds(
        video_size,
        subject_target_size,
        alignment=2,
    )
    prepared_size = (
        crop_bounds[2] - crop_bounds[0],
        crop_bounds[3] - crop_bounds[1],
    )
    draw_size = compute_aspect_cover_size(subject_target_size, prepared_size)
    backend_used = "ffpyplayer"

    if stop_on_mouse_click and mouse is None:
        mouse = event.Mouse(win=win)
    if stop_on_mouse_click and mouse is not None:
        try:
            mouse.clickReset()
        except Exception:
            pass
        event.clearEvents(eventType="mouse")

    first_flip_ps = None
    first_flip_perf = None
    first_flip_requested_perf = None
    first_flip_perf_ns = first_flip_requested_perf_ns = None
    last_flip_perf = None
    previous_source_flip_perf = None
    end_perf = None
    end_requested_perf = None
    end_perf_ns = end_requested_perf_ns = None
    dropped_frames = 0
    aborted = False
    abort_reason = ""
    playback_error = None
    next_frame_publish_perf = 0.0
    frames_presented = 0
    source_frame_holds_completed = 0
    display_refreshes_presented = 0
    expected_duration_s = requested_clip_duration_s
    actual_source_start_s = None
    actual_source_last_frame_s = None
    scheduled_video_slots_skipped = 0
    late_frame_count = 0
    maximum_frame_lateness_s = 0.0
    clip_offset_lateness_s = 0.0
    clip_offset_timing_error_s = 0.0
    clear_flip_submitted_perf_s = None
    maximum_source_frame_interval_s = 0.0
    maximum_boundary_timing_error_s = 0.0
    # The realized source boundary is the VBL nearest its ideal media time.
    # One millisecond of timestamp tolerance keeps a slightly noisy measured
    # refresh estimate from rejecting the correct adjacent VBL.
    timing_failure_threshold_s = (
        0.5 * display_frame_period_s + 0.001
    )
    frame_stream = None
    prepared_frame = None
    display_warmup_flips = 0
    startup_preload_frames = 0
    startup_average_preparation_fps = 0.0
    frame_fetch_total_s = 0.0
    frame_fetch_max_s = 0.0
    texture_upload_total_s = 0.0
    texture_upload_max_s = 0.0
    frame_draw_total_s = 0.0
    frame_draw_max_s = 0.0
    preview_copy_total_s = 0.0
    preview_copy_max_s = 0.0
    preview_copy_count = 0
    minimum_flip_submission_headroom_s = math.inf
    frame_timing_records: List[Dict[str, Any]] = []
    timing_validation: Dict[str, Any] = {
        "status": "FAIL",
        "rows": [],
    }
    glx_swap_interval = None
    glx_swap_interval_detail = "not queried"
    sync_display = getattr(win, "_neuro_tasks_sync_display", None)
    sync_flips_at_onset = getattr(sync_display, "extra_flip_count", 0)
    glx_sync_start = None
    glx_sync_start_detail = "not queried"
    glx_sync_end = None
    glx_sync_end_detail = "not queried"
    glx_sync_validation: Dict[str, Any] = {
        "status": "UNAVAILABLE",
    }
    source_deadline = None

    def _poll_abort_reason():
        service_sync_bar(win, deadline_perf_s=source_deadline)
        if external_abort_checker is not None:
            external_abort = external_abort_checker()
            if external_abort:
                return (
                    str(external_abort)
                    if isinstance(external_abort, str)
                    else "external_abort"
                )
        if allow_escape and event.getKeys(["escape"]):
            return "escape_pressed"
        if stop_on_mouse_click and mouse is not None:
            try:
                if any(mouse.getPressed()):
                    return "mouse_click"
            except Exception:
                pass
        return ""

    def _mark_aborted(reason: str, *, level: str = "WARN") -> None:
        nonlocal aborted, abort_reason
        reason = str(reason or "external_abort")
        if not aborted:
            _log_message(
                msg_logger,
                level,
                f"video_abort trial_num={trial_num} file={video_file.name} "
                f"reason={reason}",
            )
        aborted = True
        abort_reason = reason

    def _wait_for_flip_submission(target_perf_s: float) -> None:
        """Wait for the shared nearest-refresh submission window."""
        wait_until_flip_submission(
            target_perf_s,
            display_frame_period_s,
        )

    try:
        frame_stream = BufferedVideoFrameStream(
            video_path=video_file,
            source_size=video_size,
            crop_bounds=crop_bounds,
            clip_start_s=clip_start_s,
            frame_count=video_frame_count,
            frame_rate=video_frame_rate,
            seek_timeout_s=seek_timeout_s,
            memory_budget_bytes=video_buffer_bytes,
        )
        startup_preload_frames = min(
            video_frame_count,
            frame_stream.layout.preload_chunks
            * frame_stream.layout.frames_per_chunk,
        )
        _log_message(
            msg_logger,
            "INFO",
            (
                f"video_preparation_start trial_num={trial_num} "
                f"file={video_file.name} "
                f"startup_preload_frames={startup_preload_frames} "
                f"chunk_frames={frame_stream.layout.frames_per_chunk} "
                f"preload_chunks={frame_stream.layout.preload_chunks}"
            ),
        )
        try:
            frame_stream.wait_until_ready(abort_checker=_poll_abort_reason)
        except VideoPreparationAborted as exc:
            _mark_aborted(exc.reason)
        if frame_stream.startup_wait_s > 0.0:
            startup_average_preparation_fps = (
                startup_preload_frames / frame_stream.startup_wait_s
            )

        if not aborted:
            if decoder_ready_callback is not None:
                decoder_ready_callback()
            video_stim = make_rgb_video_stim(
                win, prepared_size, size=draw_size, rotation=rotation_degrees,
                visual_module=visual,
            )
            # Exercise the exact texture-upload/draw/swap path while the
            # stimulus is still black. This moves lazy GL allocation and the
            # first post-idle swaps out of the measured clip, so frame zero is
            # not also the display pipeline's warm-up frame.
            upload_rgb_texture(
                video_stim,
                np.zeros(
                    (prepared_size[1], prepared_size[0], 3),
                    dtype=np.uint8,
                ),
            )
            if not enforce_window_vsync(win):
                raise RuntimeError(
                    "Could not reassert refresh-synchronized swaps on the "
                    "main PsychoPy window"
                )
            display_warmup_flips = 2
            for _ in range(display_warmup_flips):
                video_stim.draw()
                win.flip()
            glx_swap_interval, glx_swap_interval_detail = (
                query_glx_swap_interval()
            )
            buffer_mode = (
                "whole_clip"
                if frame_stream.layout.slot_count == 1
                else "three_chunk_ring"
            )
            _log_message(
                msg_logger,
                "INFO",
                (
                    f"video_playback file={video_file.name} "
                    f"source_path={video_file} clip_start_s={clip_start_s:.6f} "
                    f"clip_end_s={clip_start_s + clip_duration_s:.6f} "
                    f"source_time_origin_s={source_time_origin_s:.6f} "
                    f"video_size={video_size} crop_bounds={crop_bounds} "
                    f"prepared_size={prepared_size} "
                    f"native_target_size={native_size} "
                    f"subject_target_size={subject_target_size} "
                    f"rotation_deg={rotation_degrees:g} "
                    f"win_size={tuple(win.size)} draw_size={draw_size} "
                    f"video_frame_rate={video_frame_rate:.6f} "
                    f"video_frame_count={video_frame_count} "
                    f"display_refresh_rate={display_refresh_rate:.6f} "
                    f"nominal_refreshes_per_video_frame="
                    f"{refresh_cadence.nominal_refreshes_per_video_frame:.9f} "
                    f"refresh_hold_histogram="
                    f"{dict(refresh_cadence.refresh_count_histogram)} "
                    f"maximum_cadence_phase_error_s="
                    f"{refresh_cadence.maximum_absolute_phase_error_s:.9f} "
                    f"scheduled_display_duration_s="
                    f"{scheduled_display_duration_s:.6f} "
                    f"display_warmup_flips={display_warmup_flips} "
                    f"backend={backend_used} buffer_mode={buffer_mode} "
                    f"chunk_frames={frame_stream.layout.frames_per_chunk} "
                    f"buffer_bytes={frame_stream.layout.total_bytes} "
                    f"startup_wait_s={frame_stream.startup_wait_s:.6f} "
                    f"startup_preload_frames={startup_preload_frames} "
                    f"startup_average_preparation_fps="
                    f"{startup_average_preparation_fps:.3f} "
                    f"codec={stream.get('codec_name')} "
                    f"pix_fmt={stream.get('pix_fmt')}"
                ),
            )
            # Log setup/preload diagnostics before the critical sequence. The
            # logger remains buffered between frame boundaries, then the full
            # timing report is flushed by the task after the clip.
            _flush_message_logger(msg_logger)

            # Swap once per source-frame transition. On a faster display the
            # front buffer naturally holds that source frame across the
            # intervening refreshes (for example, two refreshes at 30-on-60).
            for expected_frame_index in range(video_frame_count):
                source_deadline = (
                    time.perf_counter() if first_flip_perf is None else
                    first_flip_perf + expected_frame_index / video_frame_rate
                )
                reason = _poll_abort_reason()
                if reason:
                    _mark_aborted(reason)
                    break
                frame_fetch_started_s = time.perf_counter()
                try:
                    prepared_frame = frame_stream.next_frame(
                        abort_checker=_poll_abort_reason,
                    )
                except VideoPreparationAborted as exc:
                    _mark_aborted(exc.reason)
                    break
                except VideoBufferUnderrun as exc:
                    _log_message(
                        msg_logger,
                        "ERROR",
                        f"video_buffer_underrun trial_num={trial_num} "
                        f"file={video_file.name} error={exc}",
                    )
                    raise RuntimeError(
                        "Prepared-video buffer underrun; playback stopped "
                        "without skipping a source frame"
                    ) from exc
                if prepared_frame is None:
                    raise RuntimeError(
                        f"ffpyplayer ended before frame "
                        f"{expected_frame_index}"
                    )
                if prepared_frame.frame_index != expected_frame_index:
                    raise RuntimeError(
                        f"prepared frame sequence jumped from "
                        f"{expected_frame_index} to "
                        f"{prepared_frame.frame_index}"
                    )
                frame_fetch_elapsed_s = (
                    time.perf_counter() - frame_fetch_started_s
                )
                frame_fetch_total_s += frame_fetch_elapsed_s
                frame_fetch_max_s = max(
                    frame_fetch_max_s,
                    frame_fetch_elapsed_s,
                )

                # The CPU view remains leased through the GL upload and the
                # optional preview copy. A chunk slot is released only by
                # the following next_frame() call.
                texture_upload_started_s = time.perf_counter()
                upload_rgb_texture(video_stim, prepared_frame.rgb)
                texture_upload_elapsed_s = (
                    time.perf_counter() - texture_upload_started_s
                )
                texture_upload_total_s += texture_upload_elapsed_s
                texture_upload_max_s = max(
                    texture_upload_max_s,
                    texture_upload_elapsed_s,
                )
                display_frame_index = int(prepared_frame.frame_index)
                current_source_time_s = float(
                    prepared_frame.source_pts_s
                )

                target_flip_perf = None
                if first_flip_perf is not None:
                    target_flip_perf = (
                        first_flip_perf
                        + expected_frame_index / video_frame_rate
                    )
                    _wait_for_flip_submission(target_flip_perf)

                flip_perf_capture: Dict[str, int] = {}
                win.callOnFlip(
                    capture_perf_counter_on_flip,
                    flip_perf_capture,
                )

                frame_draw_started_s = time.perf_counter()
                # The aspect-cover video is opaque and covers the complete
                # main framebuffer. Drawing the full-screen background beneath
                # it only doubles fill work on the Pi GPU.
                video_stim.draw()
                frame_draw_elapsed_s = time.perf_counter() - frame_draw_started_s
                flip_requested_perf_ns = time.perf_counter_ns()
                flip_ps = win.flip()
                flip_return_perf_ns = time.perf_counter_ns()
                flip_perf_ns = flip_perf_capture.get("actual_perf_ns", flip_return_perf_ns)
                flip_requested_perf = flip_requested_perf_ns / 1_000_000_000
                flip_perf = flip_perf_ns / 1_000_000_000
                frame_draw_total_s += frame_draw_elapsed_s
                frame_draw_max_s = max(frame_draw_max_s, frame_draw_elapsed_s)
                if target_flip_perf is not None:
                    minimum_flip_submission_headroom_s = min(
                        minimum_flip_submission_headroom_s,
                        target_flip_perf - flip_requested_perf,
                    )

                if target_flip_perf is not None:
                    boundary_timing_error_s = (
                        flip_perf - target_flip_perf
                    )
                    maximum_boundary_timing_error_s = max(
                        maximum_boundary_timing_error_s,
                        abs(boundary_timing_error_s),
                    )
                    maximum_frame_lateness_s = max(
                        maximum_frame_lateness_s,
                        max(0.0, boundary_timing_error_s),
                    )
                    if (
                        abs(boundary_timing_error_s)
                        > timing_failure_threshold_s
                    ):
                        late_frame_count += 1
                        _log_message(
                            msg_logger,
                            "WARN",
                            f"video_frame_boundary_missed "
                            f"trial_num={trial_num} "
                            f"file={video_file.name} "
                            f"frame_index={display_frame_index} "
                            f"timing_error_s="
                            f"{boundary_timing_error_s:.6f} "
                            f"target_perf_s={target_flip_perf:.9f} "
                            f"actual_perf_s={flip_perf:.9f} "
                            "action=continue_absolute_schedule",
                        )

                if previous_source_flip_perf is not None:
                    maximum_source_frame_interval_s = max(
                        maximum_source_frame_interval_s,
                        flip_perf - previous_source_flip_perf,
                    )
                previous_source_flip_perf = flip_perf
                last_flip_perf = flip_perf
                frames_presented += 1
                source_frame_holds_completed = expected_frame_index
                display_refreshes_presented = (
                    refresh_cadence.refresh_boundaries[
                        expected_frame_index
                    ]
                )
                actual_source_last_frame_s = current_source_time_s

                if first_flip_ps is None:
                    first_flip_ps = flip_ps
                    first_flip_perf = flip_perf
                    first_flip_requested_perf = flip_requested_perf
                    first_flip_perf_ns = flip_perf_ns
                    first_flip_requested_perf_ns = flip_requested_perf_ns
                    actual_source_start_s = current_source_time_s
                    sync_flips_at_onset = getattr(sync_display, "extra_flip_count", 0)
                    glx_sync_start, glx_sync_start_detail = (
                        query_glx_sync_values()
                    )
                    if video_onset_callback is not None:
                        try:
                            video_onset_callback(first_flip_perf)
                        except Exception as exc:
                            _log_message(
                                msg_logger,
                                "WARN",
                                f"video_onset_callback_failed "
                                f"trial_num={trial_num} "
                                f"error={type(exc).__name__}: {exc}",
                            )

                frame_timing_records.append(
                    {
                        "source_frame_index": display_frame_index,
                        "source_media_time_s": current_source_time_s,
                        "expected_source_pts_s": (
                            clip_start_s
                            + display_frame_index / video_frame_rate
                        ),
                        "flip_requested_perf_s": flip_requested_perf,
                        "actual_flip_perf_s": flip_perf,
                        "flip_requested_perf_ns": flip_requested_perf_ns,
                        "actual_flip_perf_ns": flip_perf_ns,
                    }
                )

                if frame_publisher is not None:
                    # The preview is best-effort and begins at its
                    # configured sampling interval. It cannot delay the
                    # main display's absolute source-frame schedule.
                    if (
                        frames_presented == 1
                        and frame_publish_interval_s > 0.0
                    ):
                        next_frame_publish_perf = (
                            flip_perf + frame_publish_interval_s
                        )
                    elif flip_perf >= next_frame_publish_perf:
                        preview_copy_started_s = time.perf_counter()
                        frame_publisher.publish_rgb(
                            prepared_frame.rgb,
                            source_frame_index=int(
                                round(
                                    (
                                        current_source_time_s
                                        - source_time_origin_s
                                    )
                                    * video_frame_rate
                                )
                            ),
                            source_media_time_s=current_source_time_s,
                            main_display_flip_perf_s=flip_perf,
                            trial_num=trial_num,
                        )
                        preview_copy_elapsed_s = (
                            time.perf_counter() - preview_copy_started_s
                        )
                        preview_copy_total_s += preview_copy_elapsed_s
                        preview_copy_max_s = max(
                            preview_copy_max_s,
                            preview_copy_elapsed_s,
                        )
                        preview_copy_count += 1
                        next_frame_publish_perf = (
                            flip_perf + frame_publish_interval_s
                        )
    except Exception as exc:
        playback_error = exc
        _mark_aborted(f"playback_error:{type(exc).__name__}", level="ERROR")
    finally:
        clear_flip_perf_capture: Dict[str, int] = {}
        try:
            win.callOnFlip(
                capture_perf_counter_on_flip,
                clear_flip_perf_capture,
            )
            if bg_rect is not None:
                bg_rect.draw()

            requested_clear_perf = None
            if (
                first_flip_perf is not None
                and not aborted
                and frames_presented == video_frame_count
            ):
                requested_clear_perf = (
                    first_flip_perf
                    + video_frame_count / video_frame_rate
                )
                _wait_for_flip_submission(requested_clear_perf)

            end_requested_perf_ns = time.perf_counter_ns()
            win.flip()
            clear_flip_return_perf_ns = time.perf_counter_ns()
            clear_flip_submitted_perf_s = end_requested_perf_ns / 1_000_000_000
            # The requested timestamp is when Python submitted the blocking
            # flip. Keep the predicted next-VBL target separate for timing
            # validation and the nominal scheduled endpoint.
            end_requested_perf = clear_flip_submitted_perf_s
            end_perf_ns = clear_flip_perf_capture.get("actual_perf_ns", clear_flip_return_perf_ns)
            end_perf = end_perf_ns / 1_000_000_000
            glx_sync_end, glx_sync_end_detail = query_glx_sync_values()
            if requested_clear_perf is not None:
                clip_offset_timing_error_s = (
                    end_perf - requested_clear_perf
                )
                maximum_boundary_timing_error_s = max(
                    maximum_boundary_timing_error_s,
                    abs(clip_offset_timing_error_s),
                )
                clip_offset_lateness_s = max(
                    0.0,
                    clip_offset_timing_error_s,
                )
                source_frame_holds_completed = video_frame_count
                display_refreshes_presented = (
                    refresh_cadence.total_refreshes
                )
            if abs(clip_offset_timing_error_s) > timing_failure_threshold_s:
                late_frame_count += 1
                _log_message(
                    msg_logger,
                    "WARN",
                    f"video_offset_timing_error trial_num={trial_num} "
                    f"file={video_file.name} "
                    f"timing_error_s={clip_offset_timing_error_s:.6f} "
                    "action=record_actual_offset",
                )
        except Exception as exc:
            if playback_error is None:
                playback_error = exc
            _mark_aborted(f"playback_error:{type(playback_error).__name__}", level="ERROR")
            _log_message(msg_logger, "ERROR", f"video_clear_failed trial_num={trial_num} error={exc}")
        finally:
            if frame_stream is not None:
                # Drop the final NumPy export before closing its SharedMemory.
                prepared_frame = None
                try:
                    frame_stream.close()
                except Exception as exc:
                    if playback_error is None:
                        playback_error = exc
                    _mark_aborted(f"playback_error:{type(playback_error).__name__}", level="ERROR")
                    _log_message(msg_logger, "ERROR", f"video_decoder_close_failed trial_num={trial_num} error={exc}")

            timing_validation = _summarize_video_frame_timing(
                frame_timing_records,
                clip_offset_perf_s=end_perf,
                expected_frame_count=video_frame_count,
                video_frame_rate=video_frame_rate,
                display_refresh_rate=display_refresh_rate,
                planned_refresh_counts=(
                    refresh_cadence.frame_refresh_counts
                ),
                timing_failure_threshold_s=timing_failure_threshold_s,
                aborted=aborted,
                source_frames_skipped=scheduled_video_slots_skipped,
            )
            if glx_sync_start is not None and glx_sync_end is not None:
                delta_msc = int(glx_sync_end["msc"]) - int(
                    glx_sync_start["msc"]
                )
                delta_sbc = int(glx_sync_end["sbc"]) - int(
                    glx_sync_start["sbc"]
                )
                delta_ust = int(glx_sync_end["ust"]) - int(
                    glx_sync_start["ust"]
                )
                expected_delta_msc = (
                    refresh_cadence.total_refreshes
                    if timing_validation["complete"]
                    else None
                )
                expected_delta_sbc = (
                    video_frame_count + (
                        getattr(sync_display, "extra_flip_count", 0) - sync_flips_at_onset
                    )
                    if timing_validation["complete"]
                    else None
                )
                counter_rate_hz = (
                    delta_msc * 1_000_000.0 / delta_ust
                    if delta_ust > 0
                    else math.nan
                )
                counters_match = bool(
                    expected_delta_msc is not None
                    and delta_msc == expected_delta_msc
                    and delta_sbc == expected_delta_sbc
                )
                glx_sync_validation = {
                    "status": "PASS" if counters_match else "WARN",
                    "delta_msc": delta_msc,
                    "delta_sbc": delta_sbc,
                    "delta_ust": delta_ust,
                    "expected_delta_msc": expected_delta_msc,
                    "expected_delta_sbc": expected_delta_sbc,
                    "counter_rate_hz": counter_rate_hz,
                }
            else:
                glx_sync_validation = {
                    "status": "UNAVAILABLE",
                    "detail": (
                        f"start={glx_sync_start_detail}; "
                        f"end={glx_sync_end_detail}"
                    ),
                }

            # Persist flip records only after the refresh-critical sequence.
            # Their captured timestamps remain the actual callOnFlip times;
            # deferring file I/O prevents the first event row from delaying
            # the next source-frame boundary.
            if logger is not None and first_flip_perf is not None:
                logger.log_frame_flip(
                    trial_num=trial_num,
                    event="video_clip_start",
                    timestamp_perf_ns=first_flip_perf_ns,
                    requested_timestamp_perf_ns=first_flip_requested_perf_ns,
                    requested_duration=expected_duration_s,
                )
                if end_perf is not None:
                    logger.log_frame_flip(
                        trial_num=trial_num,
                        event="video_clip_end",
                        timestamp_perf_ns=end_perf_ns,
                        requested_timestamp_perf_ns=end_requested_perf_ns,
                    )
            if first_flip_perf is not None:
                _log_message(
                    msg_logger,
                    "INFO",
                    (
                        f"video_start trial_num={trial_num} "
                        f"file={video_file.name} source_path={video_file} "
                        f"onset_perf_s={first_flip_perf:.9f} "
                        f"requested_source_start_s={clip_start_s:.6f} "
                        f"actual_source_start_s={actual_source_start_s:.6f} "
                        f"configured_video_fps={video_frame_rate:.6f} "
                        f"scheduled_video_frames={video_frame_count} "
                        f"video_size={video_size} "
                        f"prepared_size={prepared_size} "
                        f"draw_size=({draw_size[0]:.1f},"
                        f"{draw_size[1]:.1f}) backend={backend_used}"
                    ),
                )

            validation_level = (
                "INFO"
                if timing_validation["status"] == "PASS"
                else "WARN"
            )
            _log_message(
                msg_logger,
                validation_level,
                (
                    f"video_frame_validation trial_num={trial_num} "
                    f"file={video_file.name} "
                    f"status={timing_validation['status']} "
                    f"expected_frames={video_frame_count} "
                    f"presented_frames={timing_validation['frame_count']} "
                    f"source_pts_contiguous="
                    f"{int(timing_validation['source_pts_contiguous'])} "
                    f"maximum_source_pts_error_ms="
                    f"{1000.0 * timing_validation['maximum_source_pts_error_s']:.3f} "
                    f"timing_misses="
                    f"{timing_validation['timing_miss_count']} "
                    f"cadence_mismatches="
                    f"{timing_validation['cadence_mismatch_count']} "
                    f"median_absolute_error_ms="
                    f"{1000.0 * timing_validation['median_absolute_timing_error_s']:.3f} "
                    f"p95_absolute_error_ms="
                    f"{1000.0 * timing_validation['p95_absolute_timing_error_s']:.3f} "
                    f"maximum_absolute_error_ms="
                    f"{1000.0 * timing_validation['maximum_absolute_timing_error_s']:.3f} "
                    f"allowed_absolute_error_ms="
                    f"{1000.0 * timing_failure_threshold_s:.3f} "
                    f"planned_hold_histogram="
                    f"{timing_validation['planned_hold_histogram']} "
                    f"realized_hold_histogram="
                    f"{timing_validation['realized_hold_histogram']} "
                    f"effective_video_fps="
                    f"{timing_validation['effective_frame_rate']:.6f}"
                ),
            )
            _log_message(
                msg_logger,
                (
                    "INFO"
                    if glx_sync_validation["status"] == "PASS"
                    else "WARN"
                ),
                (
                    f"video_main_vblank_validation trial_num={trial_num} "
                    f"file={video_file.name} "
                    f"status={glx_sync_validation['status']} "
                    f"swap_interval={glx_swap_interval!r} "
                    f"swap_interval_detail={glx_swap_interval_detail} "
                    f"delta_msc={glx_sync_validation.get('delta_msc', 'unavailable')} "
                    f"expected_delta_msc="
                    f"{glx_sync_validation.get('expected_delta_msc', 'unavailable')} "
                    f"delta_sbc={glx_sync_validation.get('delta_sbc', 'unavailable')} "
                    f"expected_delta_sbc="
                    f"{glx_sync_validation.get('expected_delta_sbc', 'unavailable')} "
                    f"counter_rate_hz="
                    f"{glx_sync_validation.get('counter_rate_hz', 'unavailable')} "
                    f"detail={glx_sync_validation.get('detail', 'GLX_OML_sync_control')}"
                ),
            )
            if timing_validation["nonuniform_cadence"]:
                integer_refresh_candidates = [
                    multiplier * video_frame_rate
                    for multiplier in range(1, 9)
                    if 40.0
                    <= multiplier * video_frame_rate
                    <= 144.0
                ]
                _log_message(
                    msg_logger,
                    "WARN",
                    (
                        f"video_motion_cadence trial_num={trial_num} "
                        f"file={video_file.name} uniform_holds=0 "
                        f"display_fps={display_refresh_rate:.6f} "
                        f"video_fps={video_frame_rate:.6f} "
                        f"planned_hold_histogram="
                        f"{timing_validation['planned_hold_histogram']} "
                        "interpretation=expected_pulldown_judder_in_fast_motion "
                        "preferred_integer_multiple_display_rates_hz="
                        + ",".join(
                            f"{value:.6f}"
                            for value in integer_refresh_candidates
                        )
                    ),
                )

            _log_message(
                msg_logger,
                "INFO",
                (
                    f"video_main_display_timing trial_num={trial_num} "
                    f"file={video_file.name} "
                    f"frames_presented={frames_presented} "
                    f"source_frame_holds_completed="
                    f"{source_frame_holds_completed} "
                    f"display_refreshes_presented="
                    f"{display_refreshes_presented} "
                    f"source_frames_skipped="
                    f"{scheduled_video_slots_skipped} "
                    f"missed_boundaries={late_frame_count} "
                    f"maximum_boundary_lateness_s="
                    f"{maximum_frame_lateness_s:.6f} "
                    f"maximum_boundary_timing_error_s="
                    f"{maximum_boundary_timing_error_s:.6f} "
                    f"maximum_source_frame_interval_s="
                    f"{maximum_source_frame_interval_s:.6f} "
                    f"offset_lateness_s={clip_offset_lateness_s:.6f} "
                    f"presentation_flips={frames_presented}"
                ),
            )
            if frames_presented > 0:
                _log_message(
                    msg_logger,
                    "INFO",
                    (
                        f"video_pipeline_performance trial_num={trial_num} "
                        f"file={video_file.name} "
                        f"frames={frames_presented} "
                        f"mean_fetch_ms="
                        f"{1000.0 * frame_fetch_total_s / frames_presented:.3f} "
                        f"max_fetch_ms={1000.0 * frame_fetch_max_s:.3f} "
                        f"mean_upload_ms="
                        f"{1000.0 * texture_upload_total_s / frames_presented:.3f} "
                        f"max_upload_ms={1000.0 * texture_upload_max_s:.3f} "
                        f"mean_draw_ms="
                        f"{1000.0 * frame_draw_total_s / frames_presented:.3f} "
                        f"max_draw_ms={1000.0 * frame_draw_max_s:.3f} "
                        f"preview_copies={preview_copy_count} "
                        f"mean_preview_copy_ms="
                        f"{1000.0 * preview_copy_total_s / max(1, preview_copy_count):.3f} "
                        f"max_preview_copy_ms="
                        f"{1000.0 * preview_copy_max_s:.3f} "
                        f"minimum_submission_headroom_ms="
                        f"{(1000.0 * minimum_flip_submission_headroom_s if math.isfinite(minimum_flip_submission_headroom_s) else math.nan):.3f}"
                    ),
                )

    # A boundary timing miss changes a hold by a VBL but does not omit the
    # source frame. Keep source-frame drops distinct from cadence quality.
    dropped_frames = int(scheduled_video_slots_skipped)
    if first_flip_perf is not None:
        _log_message(
            msg_logger,
            "INFO",
            (
                f"video_end trial_num={trial_num} "
                f"file={video_file.name} source_path={video_file} "
                f"requested_source_end_s="
                f"{clip_start_s + clip_duration_s:.6f} "
                f"actual_source_last_frame_s="
                f"{actual_source_last_frame_s} "
                f"last_frame_on_perf_s={last_flip_perf} "
                f"clip_offset_perf_s={end_perf} "
                f"frames_presented={frames_presented} "
                f"display_refreshes_presented="
                f"{display_refreshes_presented} "
                f"dropped_frames={dropped_frames} "
                f"late_frames={late_frame_count} "
                f"aborted={int(aborted)} "
                f"abort_reason={abort_reason or 'none'} "
                f"backend={backend_used}"
            ),
        )
    _flush_message_logger(msg_logger)

    buffer_mode = (
        "whole_clip"
        if frame_stream is not None
        and frame_stream.layout.slot_count == 1
        else "three_chunk_ring"
    )
    playback_info = {
        "video_name": video_file.name,
        "video_path": video_file,
        "source_duration_s": source_duration_s,
        "source_time_origin_s": source_time_origin_s,
        "clip_start_s": clip_start_s,
        "clip_end_s": clip_start_s + clip_duration_s,
        "clip_duration_s": clip_duration_s,
        "expected_duration_s": expected_duration_s,
        "start_flip_psychopy_s": first_flip_ps,
        "start_flip_perf_s": first_flip_perf,
        "start_flip_perf_ns": first_flip_perf_ns,
        "start_flip_requested_perf_s": first_flip_requested_perf,
        "end_time_perf_s": end_perf,
        "clip_offset_perf_s": end_perf,
        "end_requested_perf_s": end_requested_perf,
        "clear_flip_submitted_perf_s": clear_flip_submitted_perf_s,
        "requested_end_perf_s": (
            first_flip_perf + video_frame_count / video_frame_rate
            if first_flip_perf is not None
            else None
        ),
        "last_frame_end_perf_s": (
            end_perf if first_flip_perf is not None else None
        ),
        "last_frame_end_perf_ns": (
            end_perf_ns if first_flip_perf is not None else None
        ),
        "last_frame_on_perf_s": last_flip_perf,
        "actual_source_start_s": actual_source_start_s,
        "actual_source_last_frame_s": actual_source_last_frame_s,
        "frames_presented": int(frames_presented),
        "source_frame_holds_completed": int(
            source_frame_holds_completed
        ),
        "display_refreshes_presented": int(
            display_refreshes_presented
        ),
        "displayed_duration_s": (
            end_perf - first_flip_perf
            if end_perf is not None and first_flip_perf is not None
            else None
        ),
        "dropped_frames": int(dropped_frames),
        "aborted": bool(aborted),
        "abort_reason": abort_reason,
        "video_size": tuple(video_size),
        "draw_size": tuple(draw_size),
        "native_target_size": tuple(native_size),
        "subject_target_size": tuple(subject_target_size),
        "stimulus_rotation_degrees": rotation_degrees,
        "scheduled_duration_s": clip_duration_s,
        "scheduled_display_duration_s": scheduled_display_duration_s,
        "backend_used": backend_used,
        "scheduled_video_slots_skipped": int(
            scheduled_video_slots_skipped
        ),
        "late_frame_count": int(late_frame_count),
        "maximum_frame_lateness_s": float(
            maximum_frame_lateness_s
        ),
        "clip_offset_lateness_s": float(clip_offset_lateness_s),
        "clip_offset_timing_error_s": float(
            clip_offset_timing_error_s
        ),
        "maximum_refresh_interval_s": float(
            maximum_source_frame_interval_s
        ),
        "maximum_boundary_timing_error_s": float(
            maximum_boundary_timing_error_s
        ),
        "long_video_intervals": int(late_frame_count),
        "timing_validation_status": timing_validation["status"],
        "timing_validation_miss_count": int(
            timing_validation.get("timing_miss_count", 0)
        ),
        "cadence_mismatch_count": int(
            timing_validation.get("cadence_mismatch_count", 0)
        ),
        "timing_error_p95_s": float(
            timing_validation.get(
                "p95_absolute_timing_error_s",
                math.nan,
            )
        ),
        "timing_error_maximum_s": float(
            timing_validation.get(
                "maximum_absolute_timing_error_s",
                math.nan,
            )
        ),
        "timing_failure_threshold_s": float(
            timing_failure_threshold_s
        ),
        "realized_refresh_hold_histogram": dict(
            timing_validation.get("realized_hold_histogram", {})
        ),
        "source_pts_contiguous": bool(
            timing_validation.get("source_pts_contiguous", False)
        ),
        "frame_timing_records": list(
            timing_validation.get("rows", [])
        ),
        "glx_swap_interval": glx_swap_interval,
        "glx_swap_interval_detail": glx_swap_interval_detail,
        "main_vblank_validation_status": glx_sync_validation["status"],
        "main_vblank_delta_msc": glx_sync_validation.get("delta_msc"),
        "main_vblank_expected_delta_msc": glx_sync_validation.get(
            "expected_delta_msc"
        ),
        "main_vblank_delta_sbc": glx_sync_validation.get("delta_sbc"),
        "main_vblank_expected_delta_sbc": glx_sync_validation.get(
            "expected_delta_sbc"
        ),
        "configured_video_frame_rate": video_frame_rate,
        "display_refresh_rate": display_refresh_rate,
        "nominal_refreshes_per_video_frame": (
            refresh_cadence.nominal_refreshes_per_video_frame
        ),
        "minimum_refreshes_per_video_frame": min(
            refresh_cadence.frame_refresh_counts
        ),
        "maximum_refreshes_per_video_frame": max(
            refresh_cadence.frame_refresh_counts
        ),
        "refresh_hold_histogram": dict(
            refresh_cadence.refresh_count_histogram
        ),
        "cadence_final_phase_error_s": (
            refresh_cadence.final_phase_error_s
        ),
        "cadence_maximum_absolute_phase_error_s": (
            refresh_cadence.maximum_absolute_phase_error_s
        ),
        "effective_video_frame_rate": effective_video_frame_rate,
        "scheduled_video_frame_count": video_frame_count,
        "crop_bounds": tuple(crop_bounds),
        "prepared_frame_size": tuple(prepared_size),
        "video_buffer_bytes": (
            int(frame_stream.layout.total_bytes)
            if frame_stream is not None
            else 0
        ),
        "video_buffer_mode": buffer_mode,
        "video_preparation_wait_s": (
            float(frame_stream.startup_wait_s)
            if frame_stream is not None
            else 0.0
        ),
        "display_warmup_flips": int(display_warmup_flips),
        "startup_preload_frames": int(startup_preload_frames),
        "startup_average_preparation_fps": float(
            startup_average_preparation_fps
        ),
    }
    if playback_error is not None:
        raise VideoPlaybackFailure(playback_error, playback_info) from playback_error
    return playback_info

def resolve_frame_rate(
    win: visual.Window,
    configured_fps: Optional[float] = None,
    *,
    msg_logger=None,
    context: str = "task",
) -> Tuple[float, float]:
    """Measure the main window and compare an optional configured override."""
    return resolve_window_frame_rate(
        win,
        configured_fps=configured_fps,
        msg_logger=msg_logger,
        context=context,
    )


def detect_frame_rate(win: visual.Window, msg_logger=None) -> Tuple[float, float]:
    """Detect the display refresh rate and return (fps, frameDur_s).

    Uses low-overhead blank flips and falls back to 60 Hz if unavailable.
    Logs the result to the optional message logger.
    """
    return resolve_frame_rate(win, msg_logger=msg_logger)


def make_fixation_cross(
    win: visual.Window,
    size: int = 40,
    color: Tuple[int, int, int] = (0, 0, 0),
    ori: float = 0.0,
):
    # If size is zero or negative, return None to indicate no fixation should be shown.
    if size is None or size <= 0:
        return None
    return visual.TextStim(
        win,
        text="+",
        height=size,
        color=rgb255_to_psychopy(color),
        colorSpace="rgb",
        ori=float(ori),
    )


def make_bg_rect(win: visual.Window, bg_rgb_255: Tuple[int, int, int]):
    """Create a full-window background rectangle in pixel units.

    This avoids duplicating rectangle construction logic across tasks.
    """
    return visual.Rect(
        win,
        width=win.size[0],
        height=win.size[1],
        fillColor=rgb255_to_psychopy(bg_rgb_255),
        fillColorSpace="rgb",
        lineColor=None,
        units="pix",
    )


def _to_pil_rgba(obj: Union[Image.Image, Path, np.ndarray]) -> Optional[Image.Image]:
    """Return a PIL RGBA image or None if conversion fails (raster inputs only)."""
    if isinstance(obj, Image.Image):
        return obj.convert("RGBA")
    if isinstance(obj, Path):
        if obj.suffix.lower() in VECTOR_EXTS:
            # handled elsewhere; this helper is raster-only
            return None
        try:
            with Image.open(obj) as im:
                return im.convert("RGBA").copy()
        except Exception:
            return None
    # assume array-like
    try:
        arr = np.asarray(obj)
    except Exception:
        return None
    if arr.dtype.kind == "f":
        arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    if arr.ndim == 2:
        return Image.fromarray(arr, mode="L").convert("RGBA")
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        mode = "RGBA" if arr.shape[2] == 4 else "RGB"
        return Image.fromarray(arr.astype(np.uint8), mode=mode).convert("RGBA")
    try:
        return Image.fromarray(arr).convert("RGBA")
    except Exception:
        return None



def load_color_palette(tsv_path: Path) -> Dict[int, Tuple[int, int, int]]:
    return _load_color_palette(tsv_path)


def split_background_from_palette(
    colors: Dict[int, Tuple[int, int, int]]
) -> Tuple[Tuple[int, int, int], Dict[int, Tuple[int, int, int]]]:
    """Split first TSV row (background) from subsequent color definitions.

    `colors` must preserve file row order (as produced by `load_color_palette`).
    Returns (bg_rgb, remaining_colors).
    """
    return _split_background_from_palette(colors)


def load_shape_definitions(tsv_path: Path) -> Dict[int, Path]:
    return _load_shape_definitions(tsv_path)


def load_image_assets(
    files: List[Path],
    raster_size: Optional[Tuple[int, int]] = None,
    bg_rgb_255: Optional[Tuple[int, int, int]] = None,
) -> Dict[Path, Image.Image]:
    """
    Preload a mixed list of raster and SVG images into PIL Images.
    - Raster images are converted to RGBA and optionally resized to raster_size.
    - SVG images are rasterized to svg_size (required if any SVGs are present).
    Returns: dict Path -> PIL.Image.Image (RGBA).
    """
    images: Dict[Path, Image.Image] = {}
    has_svg = any(f.suffix.lower() in VECTOR_EXTS for f in files)
    if has_svg and not raster_size:
        raise ValueError("SVG files detected but no image_size provided. Pass --image_size W H or set in config.")

    for p in files:
        ext = p.suffix.lower()
        if ext in VECTOR_EXTS:
            # Use raster_size as the target rasterization size for SVGs.
            im = _rasterize_svg_to_rgba(p, raster_size, bg_rgb_255=bg_rgb_255)  # type: ignore[arg-type]
            images[p] = im
        else:
            with Image.open(p) as im:
                im = im.convert("RGBA")
                if raster_size is not None:
                    im = im.resize((int(raster_size[0]), int(raster_size[1])), Image.LANCZOS)
                images[p] = im.copy()
    return images


def make_image_stim_from_array(
    win: visual.Window,
    img_obj,
    size: Optional[Tuple[int, int]] = None,
    bg_rgb_255: Optional[Tuple[int, int, int]] = None,
    ori: float = 0.0,
):
    """
    Create an ImageStim from PIL/Path/ndarray.

        - If bg_rgb_255 is given, we pre-composite RGBA onto that solid color (no transparency).
        - Otherwise we pass RGB + a 2D mask in the range [-1, 1] (PsychoPy convention),
            which is robust on macOS and elsewhere.
    """
    pil = _to_pil_rgba(img_obj)
    if pil is None and isinstance(img_obj, Path) and img_obj.suffix.lower() in VECTOR_EXTS:
        # If someone accidentally passes an SVG Path directly here, rasterize on the fly
        raise ValueError("SVG Paths must be pre-rasterized via load_image_assets (provide svg_size).")

    if pil is None:
        # last resort: let PsychoPy try whatever it is
        return make_image_stim(
            win, visual_module=visual, image=img_obj, size=size, units="pix", ori=float(ori)
        )

    # If a background color was requested earlier during rasterization,
    # the image may already be fully opaque. In that case, pass the RGB
    # image directly to PsychoPy (no mask) and avoid interpolation which
    # can introduce edge artifacts. Also prefer the image's native pixel
    # size when no explicit `size` is provided to avoid resampling.
    if size is None:
        size = pil.size

    # If a background was requested we probably flattened the SVG; check
    # whether the alpha channel is fully opaque and, if so, send RGB only.
    a = pil.getchannel("A")
    try:
        extrema = a.getextrema()
    except Exception:
        extrema = (255, 255)

    rgb = pil.convert("RGB")
    if extrema == (255, 255):
        # fully opaque: use RGB image (no mask) and no interpolation to
        # prevent border smoothing artifacts
        return make_image_stim(
            win,
            visual_module=visual,
            image=rgb,
            size=size,
            units="pix",
            interpolate=False,
            ori=float(ori),
        )

    # Otherwise preserve transparency via RGB + mask. PsychoPy expects masks in
    # the range [-1, 1] where -1 is fully transparent and +1 is fully opaque.
    # Convert the 8-bit alpha channel to that range to avoid unintended 50% opacity.
    mask01 = np.asarray(a, dtype=np.float32) / 255.0  # H x W, 0..1
    mask_pm1 = (mask01 * 2.0) - 1.0                  # H x W, -1..1
    return make_image_stim(
        win,
        visual_module=visual,
        image=rgb,
        mask=mask_pm1,
        size=size,
        units="pix",
        interpolate=False,
        ori=float(ori),
    )


def clear_events():
    event.clearEvents()


def make_onset_cue_stim(
    win: visual.Window,
    bg_rgb_255: Tuple[int, int, int],
    size_frac: float = 0.125,
    cells: int = 8,
    sigma_frac: float = 0.22,
    zero_threshold: int = 1,
    ori: float = 0.0,
    style: str = "checker",
    cue_color: Optional[Tuple[int, int, int]] = None,
    pressed: bool = False,
    size_px: Optional[int] = None,
):
    """Create a checker, dotted checker, or blob cue with a Gaussian alpha mask.

    Parameters:
    - size_frac: fraction of min(window size) for cue edge length
    - size_px: optional fixed cue edge length, overriding size_frac
    - cells: number of checkerboard cells per side
    - sigma_frac: sigma expressed as a fraction of cue width
    - zero_threshold: values <= this threshold in [0..255] are set to 0 in the mask
    - style: ``checker`` for the legacy checkerboard, ``dotted_checker`` to add
      a centered black dot (20% of cue width), or ``blob`` for a solid
      ``cue_color`` that fades into the background
    - pressed: darken the cue to provide immediate press feedback
    """
    w = int(max(4, size_px if size_px is not None else min(win.size) * float(size_frac)))
    if w <= 0:
        w = 400
    cue_image = build_initiation_cue_image(
        w,
        bg_rgb_255=bg_rgb_255,
        style=style,
        cue_color=cue_color,
        cells=cells,
        sigma_frac=sigma_frac,
        zero_threshold=zero_threshold,
        pressed=pressed,
    )

    # Convert to ImageStim (preserve alpha; ImageStim builder will provide proper mask)
    stim = make_image_stim_from_array(
        win, cue_image, size=(w, w), bg_rgb_255=None, ori=ori
    )
    try:
        stim.pos = (0, 0)
    except Exception:
        pass
    return stim


def make_initiation_cue_stims(
    win: visual.Window,
    *,
    bg_rgb_255: Tuple[int, int, int],
    cue_color: Tuple[int, int, int],
    style: str,
    position: Tuple[float, float] = (0.0, 0.0),
    ori: float = 0.0,
    size_px: Optional[int] = None,
) -> Tuple[visual.ImageStim, visual.ImageStim]:
    """Build matched idle and darkened initiation cues for a task."""
    cue_kwargs = {
        "bg_rgb_255": bg_rgb_255,
        "size_frac": 0.125,
        "size_px": size_px,
        "cells": 8,
        "sigma_frac": 0.22,
        "zero_threshold": 1,
        "ori": ori,
        "style": style,
        "cue_color": cue_color,
    }
    idle_cue = make_onset_cue_stim(win, **cue_kwargs)
    pressed_cue = make_onset_cue_stim(win, pressed=True, **cue_kwargs)
    view = ParticipantView(ori)
    return view.stimulus(idle_cue, pos=position), view.stimulus(pressed_cue, pos=position)


def present_trial_with_persistent_dots(
    win: visual.Window,
    preloaded: Dict[Union[Path, Tuple[int, int]], Image.Image],
    trial_options: List[Union[Path, Tuple[int, int]]],
    positions: List[Tuple[float, float]],
    duration: float,
    choice_time: float,
    dot_size: int,
    dot_color: Tuple[int, int, int],
    bg_rect,
    fix,
    logger,
    trial_num: int,
    isi: float = 0.0,
    init_dot_color: Optional[Tuple[int, int, int]] = None,
    bg_rgb_255: Optional[Tuple[int, int, int]] = None,
    onset_cue: Optional[visual.ImageStim] = None,
    pressed_onset_cue: Optional[visual.ImageStim] = None,
    hold_before_choice: bool = False,
    hold_cue_to_init_time_s: float = 0.0,
    white_fixation_until_choice: bool = False,
    msg_logger=None,
    fps: Optional[float] = None,
    sequential: bool = True,
    is_memory: bool = True,
    choice_hitbox_scale: float = 1.0,
    trial_meta: Optional[Dict[str, Any]] = None,
    experimenter_preview=None,
    external_abort_checker: Optional[Callable[[], bool]] = None,
    scene_main_size: Optional[Sequence[float]] = None,
    event_profile: str = "generic_afc",
    reward_levels: Optional[Sequence[int]] = None,
    pre_options_cue_image: Optional[Any] = None,
    pre_options_cue_duration: float = 0.0,
    pre_options_delay: float = 0.0,
    pre_options_cue_event: str = "match_cue_on",
    pre_options_delay_event: str = "delay_start",
    stimulus_rotation_degrees: float = 0.0,
    stimulus_orientation_degrees: float = 0.0,
    detect_pre_options_cue_touch: bool = False,
    on_pre_options_cue_touch: Optional[Callable[[], bool]] = None,
    pre_options_cue_touch_event: str = "match_cue_touch",
    dot_fixation_gate=None,
    saccade_wait_timeout_s: Optional[float] = 1.0,
    on_choice_start: Optional[Callable[[], None]] = None,
    require_saccade_to_all_options: bool = True,
    choice_delay: Optional[float] = None,
    initiation_hitbox_scale: float = AFC_HOLD_HITBOX_SCALE,
    sync_override: bool = False,
    dot_interval: Optional[float] = None,
):
    """Present stimuli one at a time, leave faint dots at their locations,
    show all dots for `choice_time`, then clear.

    Returns a tuple (aborted: bool, choice_info: Optional[dict]).
    - aborted: True if the task should stop immediately.
    - choice_info: None if no choice was made during the choice period, or a dict with keys:
        - chosen_index: int (1-based index within the trial options)
        - chosen_pos: (x,y) participant-view pixels, relative to screen center
        - choice_time_perf_s: perf_counter timestamp when the choice was made
        - reaction_time_s: time from choice_start to option_touch
        - touch_x / touch_y: participant-view pixels of the option touch

    When ``detect_pre_options_cue_touch`` is enabled, a fresh press on the
    pre-options cue is logged once. ``on_pre_options_cue_touch`` runs after the
    cue's configured frame duration and after it has been cleared from the main
    display. A truthy callback return value aborts the trial. ``dot_interval``
    is the minimum time from a new dot to its stimulus. In sequential mode,
    ``isi`` controls the hold between consecutive stimuli. When ``dot_interval``
    is omitted, both use the legacy ``isi`` plan. ``choice_delay`` holds the post-stimulus scene before opening
    choice in sequential or memory modes; None means zero. The initiation hold
    remains enforced throughout the delay. ``on_choice_start`` runs once in the
    display flip callback that opens choice input, after capturing the display
    timestamp. It must not wait. With ``sync_override``, active foraging marks
    each major visual transition on its existing flip.
    """
    from psychopy import core as _core

    dots: List[visual.Circle] = []
    dot_records: List[Dict[str, Any]] = []
    fixation_positions = []
    saccade_timed_out = False
    # Only a sequential active-foraging acceptance arms sustained monitoring.
    # Each gate has one local target (1), independent of its trial option index.
    fixated_option = None
    fixation_offset_s = None
    fixation_break_s = None
    saccade_timeout_s = (
        math.inf if dot_fixation_gate is None or saccade_wait_timeout_s is None
        else float(saccade_wait_timeout_s)
    )
    _visual = visual
    stim_sizes: List[Tuple[float, float]] = []
    # stims to potentially keep visible during the choice period when is_memory is False
    stims_for_choice: List[visual.ImageStim] = []
    stims_for_choice_preview: List[Dict[str, Any]] = []
    # Active-foraging preview cards expose identity to the experimenter only.
    # Their overlays track actual subject-display flips, independently of the
    # slower preview renderer and of whether a fixation has been accepted.
    is_active_foraging = event_profile == "active_foraging"

    def _sync_event(event: str) -> Optional[str]:
        return event if is_active_foraging and sync_override else None

    option_preview_items: List[Dict[str, Any]] = []
    preview_option_phase = False
    visible_option_indices: set[int] = set()
    revealed_option_indices: set[int] = set()
    skipped_option_indices: set[int] = set()
    chosen_preview_index: Optional[int] = None
    first_option_flip_perf_ns: Optional[int] = None
    cancelled_option_offset_s = None
    preview_reward_levels: Optional[list[int]] = None
    if reward_levels is not None:
        preview_reward_levels = [int(level) for level in reward_levels]
        if len(preview_reward_levels) != len(trial_options):
            raise ValueError("reward_levels must contain one value per trial option")
    # Establish frame timing
    if fps is None:
        fps, frame_dur = detect_frame_rate(win, msg_logger=msg_logger)
    else:
        fps = float(fps)
        frame_dur = 1.0 / float(fps)
    transition_scheduler = FrameTransitionScheduler(frame_dur)

    rotation_degrees = float(stimulus_rotation_degrees)
    if not math.isfinite(rotation_degrees):
        raise ValueError("stimulus_rotation_degrees must be finite")
    view = ParticipantView(rotation_degrees)
    subject_size = tuple(scene_main_size) if scene_main_size is not None else oriented_size(win.size, rotation_degrees)
    hold_cue_to_init_time_s = float(hold_cue_to_init_time_s)
    if not math.isfinite(hold_cue_to_init_time_s) or hold_cue_to_init_time_s < 0.0:
        raise ValueError("hold_cue_to_init_time_s must be finite and non-negative")
    hold_before_choice = bool(hold_before_choice and onset_cue is not None)

    cue_plan = plan_frame_duration(
        pre_options_cue_duration,
        fps,
        minimum_frames=1 if pre_options_cue_image is not None else 0,
    )
    delay_plan = plan_frame_duration(pre_options_delay, fps)
    minimum_dot_frames = int(dot_fixation_gate is not None)
    isi_plan = plan_frame_duration(isi, fps, minimum_frames=minimum_dot_frames if dot_interval is None else 0)
    dot_plan = isi_plan if dot_interval is None else plan_frame_duration(
        dot_interval, fps, minimum_frames=minimum_dot_frames,
    )
    choice_plan = plan_frame_duration(choice_time, fps, minimum_frames=1)
    choice_delay_plan = plan_frame_duration(0.0 if choice_delay is None else choice_delay, fps)
    if sequential or is_memory:
        stim_plan = plan_frame_duration(duration, fps, minimum_frames=1)
    else:
        # Simultaneous non-memory trials expose the options for choice_time;
        # duration is intentionally a no-op in this presentation mode.
        stim_plan = plan_frame_duration(0.0, fps)

    def _set_initiation_time(*, perf_ns: int):
        if trial_meta is None or "initiation_task_time_ns" in trial_meta:
            return
        trial_meta["initiation_task_time_ns"] = logger.task_time_ns(timestamp_perf_ns=perf_ns)

    from psychopy import event as _event
    mouse = view.mouse(_event.Mouse(win=win))
    mouse_presses = MousePressTracker(mouse)
    initiation_hold = TouchHoldTracker(
        hold_cue_to_init_time_s,
        max_break_s=AFC_HOLD_MAX_BREAK_S,
        confirmation_window_s=AFC_HOLD_CONFIRMATION_WINDOW_S,
    )
    initiation_started = False
    initiation_can_progress = False
    held_initiation_cue_visible = False
    enforce_initiation_hold = hold_before_choice
    initiation_cue_released = False
    fixation_color = (255, 255, 255) if white_fixation_until_choice else (0, 0, 0)

    def _set_fixation_color(color_rgb: Tuple[int, int, int]) -> None:
        nonlocal fixation_color
        fixation_color = tuple(int(value) for value in color_rgb)
        if fix is None:
            return
        try:
            fix.color = rgb255_to_psychopy(fixation_color)
            fix.colorSpace = "rgb"
        except Exception:
            pass

    def _cue_contains(position: Tuple[float, float]) -> bool:
        if onset_cue is None:
            return False
        try:
            cue_width, cue_height = onset_cue.size
        except Exception:
            cue_width, cue_height = (200.0, 200.0)
        cue_x, cue_y = getattr(onset_cue, "pos", (0.0, 0.0))
        # Use the same enlarged cue hit box for acquisition and holding.
        scale = initiation_hitbox_scale
        return bool(
            abs(float(position[0]) - float(cue_x)) <= float(cue_width) * scale / 2.0
            and abs(float(position[1]) - float(cue_y)) <= float(cue_height) * scale / 2.0
        )

    def _check_cue_hold(touch_sample):
        """Update the hold using on-cue contact from this input sample."""
        nonlocal initiation_can_progress
        if not initiation_started:
            return None
        near_cue = _cue_contains(touch_sample.position)
        contact_ns = (
            touch_sample.contact_time_ns(max_age_s=AFC_HOLD_MAX_BREAK_S)
            if near_cue else None
        )
        # A delayed buffered event can preserve a hold without being fresh
        # enough to advance it; the tracker applies the confirmation window.
        hold_sample = initiation_hold.update(
            contact_ns is not None, touch_sample.observed_perf_s,
            timestamp_perf_ns=touch_sample.observed_perf_ns,
            contact_perf_ns=contact_ns if not touch_sample.down else None,
            press_perf_ns=(touch_sample.timestamp_perf_ns
                           if touch_sample.down and touch_sample.press_started
                           and touch_sample.press_timestamp_valid else None),
        )
        initiation_can_progress = near_cue and hold_sample.qualified
        if hold_sample.released and hold_before_choice:
            _log_initiation_cue_release(hold_sample.missing_since_perf_ns)
        return hold_sample

    def _draw_pre_choice_overlay() -> None:
        if held_initiation_cue_visible and pressed_onset_cue is not None:
            pressed_onset_cue.draw()
        if fix is not None:
            fix.draw()

    if white_fixation_until_choice:
        _set_fixation_color((255, 255, 255))

    def _should_abort(notes: str) -> bool:
        if external_abort_checker is None:
            return False
        if external_abort_checker():
            _log_message(msg_logger, "WARN", notes)
            return True
        return False

    def _frame_event_name(kind: str, option_idx: Optional[int] = None) -> str:
        if kind == "inter_stimulus":
            return "inter_stimulus_interval"
        if event_profile in {"active_foraging", "match2cue"}:
            if kind == "dot":
                if sequential:
                    return f"option_{int(option_idx)}_dot"
                return "options_dot"
            if kind == "stim":
                if sequential:
                    return f"option_{int(option_idx)}_on"
                return "options_on"
            if kind == "choice_start":
                return "choice_start"
            if kind == "gray":
                return (
                    "grey_inter_trial_interval"
                    if event_profile == "active_foraging"
                    else "gray_inter_trial_interval"
                )
            if kind == "onset_cue":
                return "onset_cue_on"
        generic_names = {
            "dot": "stimulus_dot",
            "stim": "stimulus_on",
            "choice_start": "choice_start",
            "gray": "gray_inter_trial_interval",
            "onset_cue": "onset_cue_on",
        }
        return generic_names[kind]

    def _interaction_event_name(kind: str) -> str:
        if kind == "cue_touch":
            return "cue_touch"
        if kind == "cue_release":
            return "initiation_cue_release"
        return "option_touch"


    def _preview_images(items: Sequence[Dict[str, Any]]) -> list[Dict[str, Any]]:
        images = []
        for item in items:
            image = {
                "image_payload": item.get("image_payload"),
                "pos": [float(item["pos"][0]), float(item["pos"][1])],
                "size": [float(item["size"][0]), float(item["size"][1])],
                "ori": float(item.get("ori", 0.0)),
            }
            images.append(image)
        return images

    def _preview_dots() -> list[Dict[str, Any]]:
        return [
            {
                "pos": [float(item["pos"][0]), float(item["pos"][1])],
                "radius": float(item["radius"]),
                "color": list(item["color"]),
            }
            for item in dot_records
        ]

    def _show_preview(images: Optional[Sequence[Dict[str, Any]]] = None) -> None:
        if experimenter_preview is None or bg_rgb_255 is None:
            return
        preview_items = list(images or [])
        hitbox_items = list(preview_items)
        option_overlays = {}
        if is_active_foraging and preview_option_phase:
            preview_items = list(option_preview_items)
            hitbox_items = list(option_preview_items)
            status_boxes = []
            for index, item in enumerate(option_preview_items, start=1):
                color = (
                    (180, 80, 255) if index == chosen_preview_index
                    else (50, 130, 255) if index in revealed_option_indices
                    else None
                )
                if color is not None:
                    # Reward outlines have a 6 px stroke; leave a small gap
                    # between it and the separate 4 px outer status stroke.
                    status_boxes.append({
                        "pos": tuple(item["pos"]),
                        "size": [float(v) * choice_hitbox_scale + 24.0 for v in item["size"]],
                        "ori": item.get("ori", 0.0),
                        "color": color,
                        "line_width": 4.0,
                    })
            option_overlays = {
                "overlay_dots": [
                    {"pos": tuple(item["pos"]), "radius": float(dot_size) / 2.0,
                     "color": tuple(dot_color)}
                    for index, item in enumerate(option_preview_items, start=1)
                    if index not in visible_option_indices
                ],
                "status_boxes": status_boxes,
            }
        if held_initiation_cue_visible and pressed_onset_cue is not None:
            preview_items.append(
                {
                    "image_payload": serialize_preview_image(
                        getattr(pressed_onset_cue, "image", None)
                    ),
                    "pos": tuple(
                        float(value)
                        for value in getattr(pressed_onset_cue, "pos", (0.0, 0.0))
                    ),
                    "size": tuple(
                        float(value)
                        for value in getattr(pressed_onset_cue, "size", (200.0, 200.0))
                    ),
                    "ori": float(getattr(pressed_onset_cue, "ori", 0)),
                }
            )
        fixation_size = None
        try:
            fixation_size = float(getattr(fix, "height"))
        except Exception:
            fixation_size = None
        experimenter_preview.show_static_scene(
            bg_rgb_255=bg_rgb_255,
            main_size=subject_size,
            images=_preview_images(preview_items),
            dots=_preview_dots(),
            circles=[
                {"pos": tuple(pos), "radius": dot_fixation_gate.fixation_window_radius,
                 "color": (210, 210, 210), "line_width": 2.0}
                for pos in fixation_positions
            ],
            hit_boxes=build_reward_hit_boxes(
                hitbox_items,
                hitbox_scale=choice_hitbox_scale,
            ),
            fixation_size=fixation_size,
            fixation_color=fixation_color,
            main_rotation_deg=0,
            **option_overlays,
        )

    def _record_option_scene(timing, visible_indices, *, option_phase=True) -> None:
        """Record a successfully displayed option scene, never a planned one."""
        nonlocal preview_option_phase, first_option_flip_perf_ns, fixation_offset_s
        visible_indices = set(visible_indices)
        if is_active_foraging:
            if fixated_option in (visible_option_indices - visible_indices) and fixation_offset_s is None:
                # Keep checking delayed camera reports in the existing gap,
                # but never require gaze to stay on the dot after image off.
                fixation_offset_s = timing.actual_perf_s
            # Capture only the first successful flip of option 1. Check this
            # specific index because gaze can reveal options out of order.
            if trial_meta is not None and 1 in visible_indices and 1 not in revealed_option_indices:
                trial_meta["option_1_on_perf_ns"] = timing.actual_perf_ns
            set_recalibration_targets(
                win, ([item["pos"] for item in dot_records]
                      + [positions[index - 1] for index in visible_indices]) if option_phase else [],
                onset_s=timing.actual_perf_s,
            )
            for index in sorted(visible_option_indices - visible_indices):
                logger.log_frame_flip(
                    trial_num=trial_num, event=f"option_{index}_off",
                    timestamp_perf_ns=timing.actual_perf_ns,
                    requested_timestamp_perf_ns=timing.requested_perf_ns,
                )
        preview_option_phase = option_phase
        visible_option_indices.clear()
        visible_option_indices.update(visible_indices)
        revealed_option_indices.update(visible_option_indices)
        if visible_option_indices and first_option_flip_perf_ns is None:
            first_option_flip_perf_ns = timing.actual_perf_ns

    def _make_preview_image_entry(
        image_obj,
        stim_obj: visual.ImageStim,
        reward_level: Optional[int] = None,
    ) -> Dict[str, Any]:
        entry = {
            "image_payload": serialize_preview_image(image_obj),
            "pos": tuple(float(v) for v in getattr(stim_obj, "pos", (0.0, 0.0))),
            "size": tuple(float(v) for v in getattr(stim_obj, "size", (64.0, 64.0))),
            "ori": float(getattr(stim_obj, "ori", 0)),
        }
        if reward_level is not None:
            entry["reward_level"] = int(reward_level)
        return entry

    def _log_initiation_cue_release(release_perf_ns: int) -> None:
        release_perf_s = release_perf_ns / 1_000_000_000
        nonlocal initiation_cue_released, held_initiation_cue_visible
        if initiation_cue_released:
            return
        initiation_cue_released = True
        held_initiation_cue_visible = False
        logger.log_interaction(
            trial_num=trial_num,
            event=_interaction_event_name("cue_release"),
            timestamp_perf_ns=release_perf_ns,
        )
        if trial_meta is not None:
            trial_meta["initiation_cue_released"] = True
            trial_meta["initiation_cue_release_reason"] = "contact_lost"
            trial_meta["initiation_cue_release_perf_s"] = float(release_perf_s)
            trial_meta["initiation_cue_release_perf_ns"] = release_perf_ns
            trial_meta["initiation_cue_release_task_time_ns"] = logger.task_time_ns(
                timestamp_perf_ns=release_perf_ns,
            )
        _log_message(
            msg_logger,
            "INFO",
            f"initiation_cue_released trial_num={trial_num} reason=contact_lost",
        )

    def _record_transition_timing() -> None:
        if trial_meta is not None:
            trial_meta["main_display_transition_count"] = transition_scheduler.transition_count
            trial_meta["main_display_transition_misses"] = transition_scheduler.missed_transition_count
            trial_meta["main_display_max_transition_error_s"] = transition_scheduler.maximum_absolute_error_s

    def _finish_incomplete_trial() -> Tuple[bool, None]:
        nonlocal held_initiation_cue_visible, preview_option_phase
        held_initiation_cue_visible = False
        if white_fixation_until_choice:
            _set_fixation_color((255, 255, 255))
        bg_rect.draw()
        if fix is not None:
            fix.draw()
        gray_timing = flip_with_timestamps(win, sync_event=_sync_event("trial_clear"))
        if cancelled_option_offset_s is not None:
            _log_message(msg_logger, "INFO", f"option_offset_interrupted trial_num={trial_num} "
                         f"options={sorted(visible_option_indices)} target_perf_s={cancelled_option_offset_s:.9f} "
                         f"clear_perf_s={gray_timing.actual_perf_s:.9f}")
        _record_option_scene(gray_timing, [], option_phase=False)
        dots.clear()
        dot_records.clear()
        fixation_positions.clear()
        preview_option_phase = False
        _show_preview([])
        if trial_meta is not None:
            trial_meta["gray_flip_perf_s"] = float(gray_timing.actual_perf_s)
            trial_meta["gray_flip_perf_ns"] = gray_timing.actual_perf_ns
            trial_meta["gray_flip_requested_perf_ns"] = gray_timing.requested_perf_ns
            if gray_timing.requested_perf_s is not None:
                trial_meta["gray_flip_requested_perf_s"] = float(
                    gray_timing.requested_perf_s
                )
        _record_transition_timing()
        return False, None

    def _sequential_fixation_lost() -> bool:
        """Poll the latched gate without waiting for acquisition or logging on a flip."""
        nonlocal fixation_break_s
        if fixation_break_s is not None:
            return True
        now = time.perf_counter()
        state = dot_fixation_gate.status(now_s=now)
        if state is FIXATION_UNAVAILABLE or state == 1:
            return False
        lost_s = getattr(dot_fixation_gate, "break_perf_s", None)
        if lost_s is None:
            lost_s = now
        if fixation_offset_s is not None and lost_s >= fixation_offset_s:
            return False
        fixation_break_s = lost_s
        return True

    def _poll_pre_choice_input(reason: str, *, on_touch=None, require_contact=True) -> bool:
        # Preserve holds across registration gaps, but use a much shorter
        # evidence window to reveal stimuli or open choice. Longer gaps wait
        # for renewed contact and expire without reviving an abandoned hold.
        while True:
            if experimenter_preview is not None:
                experimenter_preview.poll_settings_keyboard()
            if _event.getKeys(["escape"]):
                _log_message(msg_logger, "WARN", f"escape_pressed trial_num={trial_num} reason={reason}")
                return True
            if initiation_cue_released:
                return True
            if enforce_initiation_hold or on_touch is not None:
                touch_sample = mouse_presses.poll()
                if enforce_initiation_hold:
                    _check_cue_hold(touch_sample)
                if initiation_cue_released:
                    return True
                if on_touch is not None:
                    on_touch(touch_sample)
            if _should_abort(reason):
                return True
            if fixated_option is not None and _sequential_fixation_lost():
                return True
            if not require_contact or not enforce_initiation_hold or initiation_can_progress:
                return False
            service_sync_bar(win)
            _core.wait(AFC_INPUT_POLL_INTERVAL_S)

    def _interrupted_result() -> Tuple[bool, None]:
        if dot_fixation_gate is not None:
            if fixated_option is None:
                dot_fixation_gate.stop()
            else:
                dot_fixation_gate.stop(blocking=False)
        if fixation_break_s is not None:
            logger.log_interaction(
                trial_num=trial_num, event="fixation_broken", timestamp_perf_s=fixation_break_s,
            )
            _log_message(msg_logger, "INFO", f"fixation_broken trial_num={trial_num} "
                         f"option_index={fixated_option} perf_s={fixation_break_s:.9f}")
            if trial_meta is not None:
                trial_meta["fixation_broken"] = True
            return _finish_incomplete_trial()
        if saccade_timed_out or initiation_cue_released:
            return _finish_incomplete_trial()
        if is_active_foraging and visible_option_indices:
            _finish_incomplete_trial()
        else:
            _record_transition_timing()
        return True, None

    if onset_cue is not None:
        if pressed_onset_cue is None:
            pressed_onset_cue = onset_cue
        try:
            onset_cue.opacity = 1.0
            onset_cue.ori = 0
            pressed_onset_cue.pos = onset_cue.pos
            pressed_onset_cue.opacity = 1.0
            pressed_onset_cue.ori = 0
        except Exception:
            pass
        bg_rect.draw()
        onset_cue.draw()
        _draw_pre_choice_overlay()
        try:
            _show_preview(
                [
                    {
                        "image_payload": serialize_preview_image(getattr(onset_cue, "image", None)),
                        "pos": tuple(float(v) for v in getattr(onset_cue, "pos", (0.0, 0.0))),
                        "size": tuple(float(v) for v in getattr(onset_cue, "size", (200.0, 200.0))),
                        "ori": float(getattr(onset_cue, "ori", 0)),
                    }
                ]
            )
        except Exception:
            pass
        # Discard old buffered taps. Current contact already in the cue can initiate.
        mouse_presses.reset()
        oc_timing = flip_with_timestamps(win, sync_event=_sync_event(_frame_event_name("onset_cue")))
        oc_perf = oc_timing.actual_perf_s
        logger.log_frame_flip(
            trial_num=trial_num,
            event=_frame_event_name("onset_cue"),
            timestamp_perf_ns=oc_timing.actual_perf_ns,
            requested_timestamp_perf_ns=oc_timing.requested_perf_ns,
        )
        initiation_target_perf = None
        initiation_requires_contact = hold_before_choice or hold_cue_to_init_time_s > 0
        while True:
            if experimenter_preview is not None:
                experimenter_preview.poll_settings_keyboard()
            if _event.getKeys(["escape"]):
                _log_message(msg_logger, "WARN", f"escape_pressed trial_num={trial_num} during_onset_cue=1")
                return True, None
            if _should_abort("experimenter_exit_during_onset_cue"):
                return True, None

            touch_sample = mouse_presses.poll()
            click_pos = touch_sample.position
            hold_sample = _check_cue_hold(touch_sample) if initiation_requires_contact else None
            if initiation_cue_released:
                return _finish_incomplete_trial()
            if (
                not initiation_started
                and (touch_sample.contact_time_ns(max_age_s=AFC_HOLD_CONFIRMATION_WINDOW_S) is not None
                     or (touch_sample.press_started and not initiation_requires_contact))
                and _cue_contains(click_pos)
            ):
                initiation_started = True
                # Required holds start when evidence is observed with the cue
                # visible. A buffered initial tap alone cannot qualify: fresh
                # evidence after feedback must span the requested duration.
                start_perf_ns = max(
                    oc_timing.actual_perf_ns,
                    touch_sample.observed_perf_ns if initiation_requires_contact or not touch_sample.press_started
                    else touch_sample.timestamp_perf_ns,
                )
                start_perf_s = start_perf_ns / 1_000_000_000
                initiation_hold.start(start_perf_s)
                initiation_target_perf = start_perf_s + hold_cue_to_init_time_s
                _set_initiation_time(perf_ns=start_perf_ns)
                logger.log_interaction(
                    trial_num=trial_num,
                    event=_interaction_event_name("cue_touch"),
                    timestamp_perf_ns=start_perf_ns,
                )
                bg_rect.draw()
                pressed_onset_cue.draw()
                if fix is not None:
                    fix.draw()
                feedback_timing = flip_with_timestamps(
                    win, sync_event=_sync_event("onset_cue_pressed") if pressed_onset_cue is not onset_cue else None,
                )
                if is_active_foraging:
                    logger.log_frame_flip(
                        trial_num=trial_num, event="onset_cue_pressed",
                        timestamp_perf_ns=feedback_timing.actual_perf_ns,
                        requested_timestamp_perf_ns=feedback_timing.requested_perf_ns,
                    )
                try:
                    _show_preview(
                        [
                            {
                                "image_payload": serialize_preview_image(
                                    getattr(pressed_onset_cue, "image", None)
                                ),
                                "pos": tuple(float(value) for value in pressed_onset_cue.pos),
                                "size": tuple(float(value) for value in pressed_onset_cue.size),
                                "ori": float(getattr(pressed_onset_cue, "ori", 0)),
                            }
                        ]
                    )
                except Exception:
                    pass
                if initiation_requires_contact:
                    # The pressed-feedback flip may have dispatched a release.
                    hold_sample = _check_cue_hold(mouse_presses.poll())
                    if initiation_cue_released:
                        return _finish_incomplete_trial()

            if initiation_started:
                if initiation_can_progress or not initiation_requires_contact:
                    held_initiation_cue_visible = hold_before_choice
                    _show_preview([])
                    break
                if hold_sample.released:
                    if trial_meta is not None:
                        trial_meta.pop("initiation_task_time_ns", None)
                    initiation_started = False
                    initiation_hold.reset()
                    bg_rect.draw()
                    onset_cue.draw()
                    if fix is not None:
                        fix.draw()
                    reset_timing = flip_with_timestamps(
                        win, sync_event=_sync_event("onset_cue_reset") if pressed_onset_cue is not onset_cue else None,
                    )
                    if is_active_foraging:
                        logger.log_frame_flip(
                            trial_num=trial_num, event="onset_cue_reset",
                            timestamp_perf_ns=reset_timing.actual_perf_ns,
                            requested_timestamp_perf_ns=reset_timing.requested_perf_ns,
                        )
                    mouse_presses.reset()
                    try:
                        _show_preview(
                            [
                                {
                                    "image_payload": serialize_preview_image(
                                        getattr(onset_cue, "image", None)
                                    ),
                                    "pos": tuple(float(value) for value in onset_cue.pos),
                                    "size": tuple(float(value) for value in onset_cue.size),
                                    "ori": float(getattr(onset_cue, "ori", 0)),
                                }
                            ]
                        )
                    except Exception:
                        pass

            service_sync_bar(win, deadline_perf_s=initiation_target_perf if initiation_started else None)
            _core.wait(AFC_INPUT_POLL_INTERVAL_S)

    cue_frames = cue_plan.frame_count
    cue_s = cue_plan.scheduled_s
    delay_frames = delay_plan.frame_count
    delay_s = delay_plan.scheduled_s
    next_visual_target_perf_s: Optional[float] = None
    if pre_options_cue_image is not None:
        cue_stim = make_image_stim_from_array(
            win,
            pre_options_cue_image,
            size=None,
            bg_rgb_255=bg_rgb_255,
            ori=rotation_degrees,
        )
        cue_stim = view.stimulus(cue_stim)
        cue_preview = [
            {
                "image_payload": serialize_preview_image(pre_options_cue_image),
                "pos": [0.0, 0.0],
                "size": [float(cue_stim.size[0]), float(cue_stim.size[1])],
                "ori": 0,
            }
        ]
        _show_preview(cue_preview)
        pre_options_cue_touched = False
        cue_touch_target = None
        clear_timing = None
        if detect_pre_options_cue_touch:
            # A held initiation press must be released before the matching cue
            # can accept a touch.
            if not enforce_initiation_hold:
                mouse_presses.reset()
            cue_touch_target = view.stimulus(visual.Rect(
                win,
                width=max(1.0, float(cue_stim.size[0]) * float(choice_hitbox_scale)),
                height=max(1.0, float(cue_stim.size[1]) * float(choice_hitbox_scale)),
                pos=cue_stim.pos,
                units="pix",
                fillColor=None,
                lineColor=None,
                opacity=0.0,
                ori=rotation_degrees,
            ))

        def _record_pre_options_cue_touch(touch_sample) -> None:
            nonlocal pre_options_cue_touched
            if not detect_pre_options_cue_touch or pre_options_cue_touched:
                return
            if not touch_sample.press_started:
                return
            click_pos = touch_sample.position
            try:
                cue_contains_touch = bool(cue_touch_target.contains(click_pos))
            except Exception:
                cue_w, cue_h = cue_stim.size
                cue_x, cue_y = cue_stim.pos
                cue_contains_touch = bool(
                    abs(click_pos[0] - cue_x)
                    <= (cue_w * float(choice_hitbox_scale)) / 2.0
                    and abs(click_pos[1] - cue_y)
                    <= (cue_h * float(choice_hitbox_scale)) / 2.0
                )
            _log_message(
                msg_logger,
                "INFO",
                (
                    f"match_cue_touch_attempt trial_num={trial_num} "
                    f"click_xy={tuple(click_pos)} "
                    f"matched={int(cue_contains_touch)}"
                ),
            )
            if not cue_contains_touch:
                return
            touch_perf = touch_sample.timestamp_perf_s
            pre_options_cue_touched = True
            logger.log_interaction(
                trial_num=trial_num,
                event=pre_options_cue_touch_event,
                timestamp_perf_ns=touch_sample.timestamp_perf_ns,
            )
            if trial_meta is not None:
                trial_meta["match_cue_touched"] = True
                trial_meta["match_cue_touch_perf_s"] = touch_perf

        bg_rect.draw()
        cue_stim.draw()
        _draw_pre_choice_overlay()
        if _poll_pre_choice_input("experimenter_exit_during_match_cue"):
            return _interrupted_result()
        cue_timing = flip_with_timestamps(win, sync_event=_sync_event(pre_options_cue_event))
        cue_perf = cue_timing.actual_perf_s
        _set_initiation_time(perf_ns=cue_timing.actual_perf_ns)
        logger.log_frame_flip(
            trial_num=trial_num,
            event=pre_options_cue_event,
            timestamp_perf_ns=cue_timing.actual_perf_ns,
            requested_timestamp_perf_ns=cue_timing.requested_perf_ns,
            requested_duration=cue_plan.requested_s,
        )

        def _poll_pre_options_cue_phase() -> bool:
            return _poll_pre_choice_input(
                "experimenter_exit_during_match_cue",
                on_touch=_record_pre_options_cue_touch if detect_pre_options_cue_touch else None,
            )

        cue_offset_target = transition_scheduler.target_after(
            cue_perf,
            cue_plan,
        )
        clear_timing = None
        if detect_pre_options_cue_touch or delay_frames > 0:
            # A blank is a real visual transition when it closes the touch
            # window or begins the configured delay. Draw it once and retain
            # it in the front buffer for the entire static phase.
            _show_preview([])
            bg_rect.draw()
            _draw_pre_choice_overlay()
            clear_timing = transition_scheduler.flip_at(
                win,
                cue_offset_target,
                poll_callback=_poll_pre_options_cue_phase,
                sync_event=_sync_event(pre_options_delay_event if delay_frames > 0 else "pre_options_cue_off"),
            )
            if clear_timing is None:
                return _interrupted_result()
            if detect_pre_options_cue_touch and trial_meta is not None:
                trial_meta["match_cue_clear_flip_perf_s"] = (
                    clear_timing.actual_perf_s
                )
                trial_meta["match_cue_clear_flip_requested_perf_s"] = (
                    clear_timing.requested_perf_s
                )
            if detect_pre_options_cue_touch:
                _log_message(
                    msg_logger,
                    "INFO",
                    (
                        f"match_cue_cleared trial_num={trial_num} "
                        f"task_time_ns={logger.task_time_ns(timestamp_perf_ns=clear_timing.actual_perf_ns)} "
                        "reason=match_cue_touch_window_end"
                    ),
                )
                # Include a short tap that began during the final cue frame.
                if _poll_pre_options_cue_phase():
                    return _interrupted_result()
            if delay_frames > 0:
                logger.log_frame_flip(
                    trial_num=trial_num,
                    event=pre_options_delay_event,
                    timestamp_perf_ns=clear_timing.actual_perf_ns,
                    requested_timestamp_perf_ns=clear_timing.requested_perf_ns,
                    requested_duration=delay_plan.requested_s,
                )

        match_cue_reward_callback_ran = bool(
            pre_options_cue_touched and on_pre_options_cue_touch is not None
        )
        if match_cue_reward_callback_ran:
            if on_pre_options_cue_touch():
                return True, None

        if delay_frames > 0:
            # Reward delivery intentionally precedes the configured delay. The
            # screen is already blank, so no marker-only swap is needed.
            delay_start_perf = (
                time.perf_counter()
                if match_cue_reward_callback_ran
                else clear_timing.actual_perf_s
            )
            next_visual_target_perf_s = transition_scheduler.target_after(
                delay_start_perf,
                delay_plan,
            )
        elif clear_timing is None:
            # With no intervening blank, the first option directly replaces
            # the match cue on its planned offset refresh.
            next_visual_target_perf_s = cue_offset_target

    # Quantize durations to frames and log rounding in message logger.
    stim_frames, stim_s = stim_plan.frame_count, stim_plan.scheduled_s
    isi_frames, isi_s = isi_plan.frame_count, isi_plan.scheduled_s
    choice_s = choice_plan.scheduled_s
    _log_message(
        msg_logger,
        "INFO",
        (
            f"timing_quantization trial_num={trial_num} "
            f"stim_duration={duration:.6f}s-> {stim_frames}fr({stim_s:.6f}s) "
            f"isi={isi:.6f}s-> {isi_frames}fr({isi_s:.6f}s) "
            f"dot_interval={dot_plan.requested_s:.6f}s-> {dot_plan.frame_count}fr({dot_plan.scheduled_s:.6f}s) "
            f"choice_time={choice_time:.6f}s-> {choice_plan.frame_count}fr({choice_s:.6f}s) "
            f"choice_delay={choice_delay_plan.requested_s:.6f}s-> {choice_delay_plan.frame_count}fr({choice_delay_plan.scheduled_s:.6f}s) "
            f"pre_options_cue={float(pre_options_cue_duration):.6f}s-> {cue_frames}fr({cue_s:.6f}s) "
            f"pre_options_delay={float(pre_options_delay):.6f}s-> {delay_frames}fr({delay_s:.6f}s)"
        ),
    )

    chosen_info = None
    click_registered = False
    click_perf_capture = None
    click_meta = None
    poll_interval_s = AFC_INPUT_POLL_INTERVAL_S
    touch_acquire_window_s = AFC_TOUCH_ACQUIRE_WINDOW_S
    choice_started = False
    choice_flip = None
    choice_perf = None
    choice_perf_ns = None
    choice_window_s = float(choice_s)
    choice_deadline = None
    choice_input_armed = False
    clear_scene_prepared = False
    pos_list = list(positions)
    stims: List[visual.ImageStim] = []
    preview_images: List[Dict[str, Any]] = []
    choice_hit_targets: List[visual.Rect] = []
 
    def _build_choice_hit_targets():
        if choice_hit_targets:
            return
        if len(stim_sizes) < len(pos_list):
            return
        for ppos, stim_size in zip(pos_list, stim_sizes):
            try:
                w = max(1.0, float(stim_size[0]) * float(choice_hitbox_scale))
                h = max(1.0, float(stim_size[1]) * float(choice_hitbox_scale))
            except Exception:
                w, h = (64.0, 64.0)
            target = view.stimulus(visual.Rect(
                win,
                width=w,
                height=h,
                pos=ppos,
                units="pix",
                fillColor=None,
                lineColor=None,
                opacity=0.0,
                ori=rotation_degrees,
            ), pos=ppos, ori=stimulus_orientation_degrees)
            choice_hit_targets.append(target)

    def _match_choice_target(click_pos: Tuple[float, float]) -> Optional[int]:
        _build_choice_hit_targets()
        for i, target in enumerate(choice_hit_targets, start=1):
            try:
                if target.contains(click_pos):
                    return i
            except Exception:
                pass
        return None

    def _acquire_choice_target(
        click_pos: Tuple[float, float],
        chosen_idx: Optional[int],
        touch_onset_perf: float,
    ) -> Tuple[Tuple[float, float], Optional[int]]:
        if chosen_idx is not None or choice_deadline is None:
            return click_pos, chosen_idx

        acquire_deadline = min(choice_deadline, touch_onset_perf + touch_acquire_window_s)
        while time.perf_counter() < acquire_deadline:
            _event.getKeys([])
            click_pos = mouse.getPos()
            chosen_idx = _match_choice_target(click_pos)
            if chosen_idx is not None:
                break
            remaining_acquire = acquire_deadline - time.perf_counter()
            if remaining_acquire > 0:
                _core.wait(min(poll_interval_s, remaining_acquire))
        return click_pos, chosen_idx

    def _log_choice_touch_attempt(
        click_pos: Tuple[float, float], chosen_idx: Optional[int], origin: str, timestamp_perf_ns: int,
    ) -> None:
        if msg_logger is None:
            return
        try:
            msg_logger.log(
                "INFO",
                (
                    f"choice_touch_attempt trial_num={trial_num} "
                    f"click_xy={tuple(click_pos)} "
                    f"matched_idx={chosen_idx} origin={origin}"
                ),
                timestamp_perf_ns=timestamp_perf_ns,
            )
        except Exception:
            pass

    def _commit_choice(chosen_idx: int, click_pos: Tuple[float, float], click_perf_ns: int) -> bool:
        click_perf = click_perf_ns / 1_000_000_000
        nonlocal click_registered, click_perf_capture, click_meta, chosen_info, chosen_preview_index
        if is_active_foraging and (
            first_option_flip_perf_ns is None or click_perf_ns < first_option_flip_perf_ns
        ):
            if msg_logger is not None:
                msg_logger.log(
                    "INFO", f"choice_touch_rejected trial_num={trial_num} option_index={chosen_idx} "
                    "reason=no_option_revealed_at_touch", timestamp_perf_ns=click_perf_ns,
                )
            return False
        click_perf_capture = float(click_perf)
        touch_x, touch_y = click_pos
        chosen_info = {
            "chosen_index": int(chosen_idx),
            "chosen_pos": tuple(pos_list[chosen_idx - 1]),
            "choice_start_perf_s": float(choice_perf),
            "choice_time_perf_s": float(click_perf_capture),
            "reaction_time_s": float(click_perf_capture - choice_perf),
            "touch_x": touch_x,
            "touch_y": touch_y,
        }
        logger.log_interaction(
            trial_num=trial_num,
            event=_interaction_event_name("option_touch"),
            timestamp_perf_ns=click_perf_ns,
        )
        click_meta = {"idx": chosen_idx}
        click_registered = True
        if is_active_foraging:
            chosen_preview_index = chosen_idx
            _show_preview()
        return True

    def _arm_choice_input() -> None:
        nonlocal choice_input_armed
        if choice_input_armed:
            return
        # Keep buffered touch timestamps for the choice-onset boundary check.
        if not enforce_initiation_hold:
            mouse_presses.reset()
        choice_input_armed = True

    def _prepare_choice_display() -> None:
        nonlocal held_initiation_cue_visible
        held_initiation_cue_visible = False
        if white_fixation_until_choice:
            _set_fixation_color((0, 0, 0))

    def _draw_choice_scene(choice_indices=()) -> None:
        _prepare_choice_display()
        bg_rect.draw()
        for dot in dots:
            dot.draw()
        if not is_memory:
            choice_stims = stims_for_choice if sequential else stims
            for index in choice_indices:
                choice_stims[index - 1].draw()
        if fix is not None:
            fix.draw()

    def _signal_fixated_choice() -> None:
        # With zero delay the response-opening swap also ends the final
        # stimulus. Do not cue a response if fixation broke during this swap.
        if not _sequential_fixation_lost():
            on_choice_start()

    def _open_choice_input() -> None:
        if not choice_input_armed and on_choice_start is not None:
            arm_flip_timestamp(win)
            win.callOnFlip(_signal_fixated_choice if fixated_option is not None else on_choice_start)
        _arm_choice_input()

    def _process_choice_touch(touch_sample, *, origin: str, acquire_position=True) -> None:
        # A buffered touch delivered by the opening swap can precede the
        # actual go flip, even after the input clock was reset for choice.
        if (not touch_sample.press_started or choice_perf_ns is None
                or touch_sample.timestamp_perf_ns < choice_perf_ns):
            return
        click_pos = touch_sample.position
        chosen_idx = _match_choice_target(click_pos)
        if acquire_position and chosen_idx is None:
            click_pos, chosen_idx = _acquire_choice_target(
                click_pos, chosen_idx, touch_sample.timestamp_perf_s,
            )
        _log_choice_touch_attempt(click_pos, chosen_idx, origin=origin,
                                  timestamp_perf_ns=touch_sample.timestamp_perf_ns)
        if chosen_idx is not None:
            _commit_choice(chosen_idx, click_pos, touch_sample.timestamp_perf_ns)

    def _start_choice_window(timing) -> None:
        nonlocal choice_started, choice_flip, choice_perf, choice_window_s, choice_deadline
        nonlocal enforce_initiation_hold, choice_perf_ns
        if choice_started:
            return
        if not choice_input_armed:
            # Defensive fallback for future presentation branches. Existing
            # paths arm immediately before the response-opening flip.
            _arm_choice_input()
        choice_started = True
        choice_flip = timing.psychopy_s
        choice_perf = timing.actual_perf_s
        choice_perf_ns = timing.actual_perf_ns
        choice_window_s = max(0.0, float(choice_s))
        choice_deadline = choice_perf + choice_window_s
        enforce_initiation_hold = False
        start_touch = mouse_presses.poll()
        logger.log_frame_flip(
            trial_num=trial_num,
            event=_frame_event_name("choice_start"),
            timestamp_perf_ns=timing.actual_perf_ns,
            requested_timestamp_perf_ns=timing.requested_perf_ns,
            requested_duration=choice_plan.requested_s,
        )

        _process_choice_touch(
            start_touch,
            origin=("choice_start_buffered_touch" if start_touch.buffered_press and not start_touch.down
                    else "choice_start_active_touch"),
        )

    def _abort_from_input(reason: str) -> bool:
        return _poll_pre_choice_input(reason)

    def _poll_choice_until(deadline_perf: float, *, sync_deadline_perf=None) -> bool:
        while time.perf_counter() < deadline_perf and not click_registered:
            if _abort_from_input("experimenter_exit_during_choice"):
                return True

            _process_choice_touch(mouse_presses.poll(), origin="touch_start")
            if click_registered:
                break

            service_sync_bar(
                win, deadline_perf_s=deadline_perf if sync_deadline_perf is None else sync_deadline_perf,
            )
            remaining = deadline_perf - time.perf_counter()
            if remaining > 0:
                _core.wait(min(poll_interval_s, remaining))
        return False

    def _choice_transition_request_deadline() -> Optional[float]:
        if choice_deadline is None:
            return None
        return max(
            float(choice_perf),
            flip_submission_time(choice_deadline, frame_dur),
        )

    def _record_gray_flip(timing) -> None:
        if trial_meta is None:
            return
        trial_meta["gray_flip_perf_s"] = timing.actual_perf_s
        trial_meta["gray_flip_requested_perf_s"] = timing.requested_perf_s
        trial_meta["gray_flip_perf_ns"] = timing.actual_perf_ns
        trial_meta["gray_flip_requested_perf_ns"] = timing.requested_perf_ns

    def _build_stimulus(p, pos):
        if isinstance(p, tuple) and len(p) == 2:
            sid, cid = p
            pil_img = preloaded.get((sid, cid))
            if pil_img is None:
                pil_img = preloaded.get(p)
        else:
            pil_img = preloaded[p]
        stim = make_image_stim_from_array(
            win,
            pil_img,
            size=None,
            bg_rgb_255=bg_rgb_255,
            ori=rotation_degrees,
        )
        stim = view.stimulus(stim, pos=pos, ori=stimulus_orientation_degrees)
        return pil_img, stim

    def _make_dot(pos, color_rgb):
        dot = _visual.Circle(
            win,
            radius=dot_size / 2.0,
            fillColor=rgb255_to_psychopy(color_rgb),
            fillColorSpace="rgb",
            lineColor=None,
            units="pix",
        )
        return view.stimulus(dot, pos=pos)

    def _flip_prepared_scene(
        target_perf_s: Optional[float],
        abort_reason: str,
        *,
        sync_event: str,
        before_flip_callback: Optional[Callable[[], None]] = None,
        end_exposure_only: bool = False,
        redraw_after_hold: Optional[Callable[[], None]] = None,
    ):
        nonlocal cancelled_option_offset_s, held_initiation_cue_visible
        if target_perf_s is None:
            if _abort_from_input(abort_reason):
                return None
            if before_flip_callback is not None:
                before_flip_callback()
            return flip_with_timestamps(win, sync_event=_sync_event(sync_event))
        check_pending_hold = (
            is_active_foraging and visible_option_indices and enforce_initiation_hold and redraw_after_hold is not None
        )
        if check_pending_hold:
            if not wait_until_flip_submission(
                    target_perf_s, frame_dur, poll_interval_s=poll_interval_s,
                    poll_callback=lambda: _poll_pre_choice_input(abort_reason, require_contact=False)):
                cancelled_option_offset_s = target_perf_s
                return None
            if not initiation_can_progress:
                # A combined offset/reveal (including zero choice delay)
                # must clear the current image while contact is uncertain.
                bg_rect.draw()
                for dot in dots:
                    dot.draw()
                held_initiation_cue_visible = True
                if white_fixation_until_choice:
                    _set_fixation_color((255, 255, 255))
                _draw_pre_choice_overlay()
                offset_event = f"option_{next(iter(visible_option_indices))}_off" if sequential else "options_off"
                timing = flip_with_timestamps(win, sync_event=_sync_event(offset_event))
                transition_scheduler.record(target_perf_s, timing.actual_perf_s)
                _record_option_scene(timing, [])
                _show_preview([])
                if _abort_from_input(abort_reason):
                    return None
                redraw_after_hold()
            if before_flip_callback is not None:
                before_flip_callback()
            timing = flip_with_timestamps(win, sync_event=_sync_event(sync_event))
            if visible_option_indices:
                transition_scheduler.record(target_perf_s, timing.actual_perf_s)
            return timing
        timing = transition_scheduler.flip_at(
            win,
            target_perf_s,
            poll_callback=lambda: _poll_pre_choice_input(
                abort_reason, require_contact=not (is_active_foraging and end_exposure_only),
            ),
            poll_interval_s=poll_interval_s,
            before_flip_callback=before_flip_callback,
            sync_event=_sync_event(sync_event),
        )
        if timing is None and is_active_foraging and visible_option_indices:
            cancelled_option_offset_s = target_perf_s
        return timing

    def _start_dot_fixation(timing, targets):
        nonlocal fixated_option, fixation_offset_s
        if dot_fixation_gate is not None:
            if fixated_option is not None and _sequential_fixation_lost():
                return
            fixated_option = fixation_offset_s = None
            fixation_positions[:] = targets
            dot_fixation_gate.start(
                targets,
                screen_size=subject_size,
                onset_perf_s=timing.actual_perf_s,
            )

    def _begin_choice_delay(offset_target):
        """Hide the final stimulus, retaining dots and the pre-choice hold cue."""
        bg_rect.draw()
        for dot in dots:
            dot.draw()
        _draw_pre_choice_overlay()
        timing = _flip_prepared_scene(
            offset_target, "experimenter_exit_during_choice_delay", sync_event="choice_delay_start",
            end_exposure_only=True,
        )
        if timing is not None:
            _record_option_scene(timing, [])
            logger.log_frame_flip(
                trial_num=trial_num, event="choice_delay_start",
                timestamp_perf_ns=timing.actual_perf_ns,
                requested_timestamp_perf_ns=timing.requested_perf_ns,
                requested_duration=choice_delay_plan.requested_s,
            )
            _show_preview([])
        return timing

    def _log_fixation_accepted(option_index, now_s):
        logger.log_interaction(
            trial_num=trial_num, event="fixation_accepted",
            timestamp_perf_s=now_s,
        )

        _log_message(
            msg_logger, "INFO",
            f"fixation_accepted trial_num={trial_num} option_index={option_index} perf_s={now_s:.9f}",
        )

    def _timeout_dot_fixation(now_s):
        nonlocal saccade_timed_out
        saccade_timed_out = True
        if trial_meta is not None:
            trial_meta["saccade_timeout"] = True
        logger.log_interaction(
            trial_num=trial_num, event="saccade_timeout", timestamp_perf_s=now_s,
        )

    def _wait_for_dot_fixation(dot_timing, option_index):
        """Return accepted, skipped, or aborted while retaining the static dot."""
        nonlocal next_visual_target_perf_s, fixated_option
        deadline = dot_timing.actual_perf_s + saccade_timeout_s
        required = require_saccade_to_all_options or option_index == 1
        try:
            while True:
                if _abort_from_input("experimenter_exit_during_dot_fixation"):
                    return "aborted"
                now = time.perf_counter()
                if required and dot_fixation_gate.reached_dot_before(deadline):
                    deadline = math.inf
                if now >= deadline:
                    if required:
                        _timeout_dot_fixation(now)
                        return "aborted"
                    _log_message(msg_logger, "INFO", f"option_skipped trial_num={trial_num} "
                                 f"option_index={option_index} reason=saccade_timeout")
                    result = "skipped"
                else:
                    accepted = dot_fixation_gate.status(now_s=now)
                    if accepted is not None and accepted is not FIXATION_UNAVAILABLE:
                        _log_fixation_accepted(option_index, now)
                        if is_active_foraging:
                            fixated_option = option_index
                        result = "accepted"
                    else:
                        service_sync_bar(win, deadline_perf_s=deadline)
                        _core.wait(min(poll_interval_s, max(0.0, deadline - time.perf_counter())))
                        continue
                # Gaze waits and optional skips are not missed scheduled
                # transitions. Retain the minimum ISI when it has not elapsed.
                if now >= flip_submission_time(next_visual_target_perf_s, frame_dur):
                    next_visual_target_perf_s = None
                return result
        finally:
            if fixated_option is None:
                dot_fixation_gate.stop()

    def _run_gaze_contingent_options(dot_timing):
        """Reveal only the fixated option, swapping only when visibility changes."""
        minimum_onset = transition_scheduler.target_after(dot_timing.actual_perf_s, dot_plan)
        minimum_submission = flip_submission_time(minimum_onset, frame_dur)
        timeout_deadline = dot_timing.actual_perf_s + saccade_timeout_s
        accepted_previous = None
        visible_index = None
        stimulus_started = False
        stimulus_deadline = None
        try:
            while True:
                ongoing_exposure = is_active_foraging and is_memory and stimulus_started and not choice_started
                if _poll_pre_choice_input("experimenter_exit_during_dot_fixation", require_contact=not ongoing_exposure):
                    return False
                now = time.perf_counter()
                if click_registered:
                    return True
                if dot_fixation_gate.reached_dot_before(timeout_deadline):
                    timeout_deadline = math.inf
                if choice_started and now >= _choice_transition_request_deadline():
                    # A timeout at/after the choice deadline has no effect,
                    # even if a poll resumes late. A shorter timeout still
                    # gets its actual deadline during final flip preparation.
                    if timeout_deadline >= choice_deadline:
                        return True
                    if now < timeout_deadline:
                        _core.wait(min(poll_interval_s, timeout_deadline - now))
                        continue
                if now >= timeout_deadline:
                    _timeout_dot_fixation(now)
                    return False
                accepted = dot_fixation_gate.status(now_s=now)
                if accepted is FIXATION_UNAVAILABLE:
                    # Preserve the displayed scene while acquisition is busy.
                    # status() still expires previously accepted stale samples.
                    accepted = accepted_previous
                else:
                    if accepted is not None and accepted != accepted_previous:
                        _log_fixation_accepted(accepted, now)
                    accepted_previous = accepted
                if (
                    is_memory and stimulus_started and not choice_started
                    and now >= flip_submission_time(stimulus_deadline, frame_dur)
                ):
                    for dot, record in zip(dots, dot_records):
                        dot.fillColor = rgb255_to_psychopy(dot_color)
                        dot.fillColorSpace = "rgb"
                        record["color"] = tuple(dot_color)
                    choice_target = stimulus_deadline
                    if choice_delay_plan.frame_count > 0:
                        delay_timing = _begin_choice_delay(stimulus_deadline)
                        if delay_timing is None:
                            return False
                        choice_target = transition_scheduler.target_after(
                            delay_timing.actual_perf_s, choice_delay_plan,
                        )
                    _draw_choice_scene()
                    timing = _flip_prepared_scene(
                        choice_target, "experimenter_exit_during_choice_start",
                        sync_event=_frame_event_name("choice_start"),
                        before_flip_callback=_open_choice_input,
                        redraw_after_hold=_draw_choice_scene,
                    )
                    if timing is None:
                        return False
                    visible_index = None
                    _record_option_scene(timing, [])
                    _build_choice_hit_targets()
                    _start_choice_window(timing)
                    _show_preview([])

                desired_index = (
                    accepted if now >= minimum_submission and not (is_memory and choice_started)
                    else None
                )
                phase_deadline = choice_deadline if choice_started else stimulus_deadline
                if phase_deadline is not None and now >= phase_deadline - frame_dur:
                    # Reserve the ending refresh for choice onset or gray.
                    # A late reveal/hide must not take that refresh and force
                    # the scheduled transition one frame later.
                    desired_index = visible_index
                if ongoing_exposure and enforce_initiation_hold and not initiation_can_progress:
                    desired_index = visible_index
                if desired_index != visible_index:
                    first_reveal = not stimulus_started and desired_index is not None
                    bg_rect.draw()
                    for dot in dots:
                        dot.draw()
                    if desired_index is not None:
                        stims[desired_index - 1].draw()
                    if is_memory and not choice_started:
                        _draw_pre_choice_overlay()
                    elif fix is not None:
                        fix.draw()
                    option_event = (
                        f"option_{desired_index}_on" if desired_index is not None else f"option_{visible_index}_off"
                    )
                    timing = _flip_prepared_scene(
                        minimum_onset if first_reveal and now < minimum_onset else None,
                        "experimenter_exit_during_gaze_contingent_stimulus",
                        sync_event=option_event,
                    )
                    if timing is None:
                        return False
                    visible_index = desired_index
                    _record_option_scene(timing, [visible_index] if visible_index is not None else [])
                    if visible_index is not None:
                        logger.log_frame_flip(
                            trial_num=trial_num, event=option_event,
                            timestamp_perf_ns=timing.actual_perf_ns,
                            requested_timestamp_perf_ns=timing.requested_perf_ns,
                        )
                    if first_reveal:
                        stimulus_started = True
                        if is_memory:
                            stimulus_deadline = transition_scheduler.target_after(timing.actual_perf_s, stim_plan)
                    _show_preview([preview_images[visible_index - 1]] if visible_index is not None else [])

                if click_registered:
                    return True
                if choice_started:
                    choice_request = _choice_transition_request_deadline()
                    if _poll_choice_until(
                        min(time.perf_counter() + poll_interval_s, choice_request, timeout_deadline),
                        sync_deadline_perf=min(choice_request, timeout_deadline),
                    ):
                        return False
                    if click_registered:
                        return True
                else:
                    deadline = timeout_deadline
                    if stimulus_deadline is not None:
                        deadline = min(deadline, flip_submission_time(stimulus_deadline, frame_dur))
                    elif time.perf_counter() < minimum_submission:
                        deadline = min(deadline, minimum_submission)
                    service_sync_bar(win, deadline_perf_s=deadline)
                    _core.wait(min(poll_interval_s, max(0.0, deadline - time.perf_counter())))
        finally:
            dot_fixation_gate.stop()

    if sequential:
        presentation_items = []
        for idx, (p, pos) in enumerate(zip(trial_options, positions), start=1):
            pil_img, stim = _build_stimulus(p, pos)
            stims_for_choice.append(stim)
            reward_level = (
                preview_reward_levels[idx - 1]
                if preview_reward_levels is not None
                else None
            )
            stims_for_choice_preview.append(
                _make_preview_image_entry(pil_img, stim, reward_level)
            )
            try:
                stim_sizes.append(tuple(stim.size))
            except Exception:
                stim_sizes.append((0.0, 0.0))
            presentation_items.append(
                (idx, pos, pil_img, stim, reward_level)
            )

        option_preview_items[:] = stims_for_choice_preview

        for idx, pos, pil_img, stim, reward_level in presentation_items:
            cue_dot = None
            if dot_plan.frame_count > 0:
                cue_color = init_dot_color if init_dot_color is not None else dot_color
                cue_dot = _make_dot(pos, cue_color)
                dots.append(cue_dot)
                dot_records.append({"pos": tuple(pos), "radius": float(dot_size) / 2.0, "color": tuple(cue_color)})
                bg_rect.draw()
                for d in dots:
                    d.draw()
                _draw_pre_choice_overlay()
                dot_timing = _flip_prepared_scene(
                    next_visual_target_perf_s,
                    "experimenter_exit_during_dot_interval",
                    sync_event=_frame_event_name("dot", idx),
                    end_exposure_only=bool(visible_option_indices),
                )
                if dot_timing is None:
                    return _interrupted_result()
                _record_option_scene(dot_timing, [])
                _start_dot_fixation(dot_timing, [pos])
                dot_perf = dot_timing.actual_perf_s
                _set_initiation_time(perf_ns=dot_timing.actual_perf_ns)
                logger.log_frame_flip(
                    trial_num=trial_num,
                    event=_frame_event_name("dot", idx),
                    timestamp_perf_ns=dot_timing.actual_perf_ns,
                    requested_timestamp_perf_ns=dot_timing.requested_perf_ns,
                    requested_duration=dot_plan.requested_s,
                )
                _show_preview([])
                next_visual_target_perf_s = transition_scheduler.target_after(
                    dot_perf,
                    dot_plan,
                )
                if dot_fixation_gate is not None:
                    fixation_result = _wait_for_dot_fixation(dot_timing, idx)
                    if fixation_result == "aborted":
                        return _interrupted_result()
                    if fixation_result == "skipped":
                        skipped_option_indices.add(idx)
                        cue_dot.fillColor = rgb255_to_psychopy(dot_color)
                        dot_records[-1]["color"] = tuple(dot_color)
                        continue

            current_preview_image = [
                _make_preview_image_entry(pil_img, stim, reward_level)
            ]
            def _draw_stimulus_scene():
                bg_rect.draw()
                for dot in dots:
                    dot.draw()
                stim.draw()
                _draw_pre_choice_overlay()

            _draw_stimulus_scene()
            stim_timing = _flip_prepared_scene(
                next_visual_target_perf_s,
                "experimenter_exit_during_stimulus",
                sync_event=_frame_event_name("stim", idx),
                redraw_after_hold=_draw_stimulus_scene,
            )
            if stim_timing is None:
                return _interrupted_result()
            _record_option_scene(stim_timing, [idx])
            flip_ps = stim_timing.psychopy_s
            flip_perf = stim_timing.actual_perf_s
            _set_initiation_time(perf_ns=stim_timing.actual_perf_ns)
            logger.log_frame_flip(
                trial_num=trial_num,
                event=_frame_event_name("stim", idx),
                timestamp_perf_ns=stim_timing.actual_perf_ns,
                requested_timestamp_perf_ns=stim_timing.requested_perf_ns,
                requested_duration=stim_plan.requested_s,
            )
            # A loss while the blocking swap was in progress still produced
            # a real onset. Record it above and remove the image immediately.
            if fixated_option is not None and _sequential_fixation_lost():
                return _interrupted_result()
            _show_preview(current_preview_image)
            next_visual_target_perf_s = transition_scheduler.target_after(
                flip_perf,
                stim_plan,
            )

            if is_memory:
                if cue_dot is None:
                    cue_dot = _make_dot(pos, dot_color)
                    dots.append(cue_dot)
                    dot_records.append({"pos": tuple(pos), "radius": float(dot_size) / 2.0, "color": tuple(dot_color)})
                else:
                    cue_dot.fillColor = rgb255_to_psychopy(dot_color)
                    cue_dot.fillColorSpace = "rgb"
                    dot_records[-1]["color"] = tuple(dot_color)
            # During the inter-offer gap, the post-stimulus dot scene stays
            # unchanged. Choice delay controls the gap after the final offer.
            if idx < len(trial_options) and isi_frames > 0:
                fixation_positions.clear()
                bg_rect.draw()
                for d in dots:
                    d.draw()
                _draw_pre_choice_overlay()
                break_timing = _flip_prepared_scene(
                    next_visual_target_perf_s,
                    "experimenter_exit_during_inter_stimulus_interval",
                    sync_event=f"option_{idx}_off",
                    end_exposure_only=True,
                )
                if break_timing is None:
                    return _interrupted_result()
                _record_option_scene(break_timing, [])
                logger.log_frame_flip(
                    trial_num=trial_num,
                    event=_frame_event_name("inter_stimulus"),
                    timestamp_perf_ns=break_timing.actual_perf_ns,
                    requested_timestamp_perf_ns=break_timing.requested_perf_ns,
                    requested_duration=isi_plan.requested_s,
                )
                _show_preview([])
                next_visual_target_perf_s = transition_scheduler.target_after(
                    break_timing.actual_perf_s,
                    isi_plan,
                )

            if not is_memory and cue_dot is not None and dots:
                dots.pop()
                dot_records.pop()

    else:
        for item_index, (p, pos) in enumerate(zip(trial_options, positions)):
            pil_img, stim = _build_stimulus(p, pos)
            stims.append(stim)
            reward_level = (
                preview_reward_levels[item_index]
                if preview_reward_levels is not None
                else None
            )
            preview_images.append(
                _make_preview_image_entry(pil_img, stim, reward_level)
            )
            try:
                stim_sizes.append(tuple(stim.size))
            except Exception:
                stim_sizes.append((0.0, 0.0))

        option_preview_items[:] = preview_images
        gaze_choice_at_dot_onset = dot_fixation_gate is not None and not is_memory
        if dot_plan.frame_count > 0:
            cue_color = init_dot_color if init_dot_color is not None else dot_color
            for pos in positions:
                dot = _make_dot(pos, cue_color)
                dots.append(dot)
                dot_records.append({"pos": tuple(pos), "radius": float(dot_size) / 2.0, "color": tuple(cue_color)})
            if gaze_choice_at_dot_onset:
                _prepare_choice_display()
                _build_choice_hit_targets()
            bg_rect.draw()
            for d in dots:
                d.draw()
            _draw_pre_choice_overlay()
            dot_timing = _flip_prepared_scene(
                next_visual_target_perf_s,
                "experimenter_exit_during_dot_interval",
                sync_event=_frame_event_name("choice_start" if gaze_choice_at_dot_onset else "dot"),
                before_flip_callback=_open_choice_input if gaze_choice_at_dot_onset else None,
            )
            if dot_timing is None:
                return _interrupted_result()
            _start_dot_fixation(dot_timing, list(positions))
            _record_option_scene(dot_timing, [])
            dot_perf = dot_timing.actual_perf_s
            _set_initiation_time(perf_ns=dot_timing.actual_perf_ns)
            logger.log_frame_flip(
                trial_num=trial_num,
                event=_frame_event_name("dot"),
                timestamp_perf_ns=dot_timing.actual_perf_ns,
                requested_timestamp_perf_ns=dot_timing.requested_perf_ns,
                requested_duration=dot_plan.requested_s,
            )
            if gaze_choice_at_dot_onset:
                _start_choice_window(dot_timing)
            _show_preview([])
            next_visual_target_perf_s = transition_scheduler.target_after(
                dot_perf,
                dot_plan,
            )

        if dot_fixation_gate is not None:
            if not _run_gaze_contingent_options(dot_timing):
                return _interrupted_result()
        else:
            if not is_memory:
                _prepare_choice_display()
            bg_rect.draw()
            for d in dots:
                d.draw()
            for s in stims:
                s.draw()
            if is_memory:
                _draw_pre_choice_overlay()
            elif fix is not None:
                fix.draw()
            stim_timing = _flip_prepared_scene(
                next_visual_target_perf_s,
                "experimenter_exit_during_stimulus",
                sync_event=_frame_event_name("stim" if is_memory else "choice_start"),
                before_flip_callback=(
                    _open_choice_input if not is_memory else None
                ),
            )
            if stim_timing is None:
                return _interrupted_result()
            _record_option_scene(stim_timing, range(1, len(trial_options) + 1))
            flip_ps = stim_timing.psychopy_s
            flip_perf = stim_timing.actual_perf_s
            _set_initiation_time(perf_ns=stim_timing.actual_perf_ns)
            stim_request = (
                stim_plan.requested_s
                if is_memory
                else choice_plan.requested_s
            )
            logger.log_frame_flip(
                trial_num=trial_num,
                event=_frame_event_name("stim"),
                timestamp_perf_ns=stim_timing.actual_perf_ns,
                requested_timestamp_perf_ns=stim_timing.requested_perf_ns,
                requested_duration=stim_request,
            )
            _show_preview(preview_images)
            if not is_memory:
                _build_choice_hit_targets()
                _start_choice_window(stim_timing)
            else:
                next_visual_target_perf_s = transition_scheduler.target_after(
                    flip_perf,
                    stim_plan,
                )
                if not dots:
                    for pos in positions:
                        dot = _make_dot(pos, dot_color)
                        dots.append(dot)
                        dot_records.append(
                            {
                                "pos": tuple(pos),
                                "radius": float(dot_size) / 2.0,
                                "color": tuple(dot_color),
                            }
                        )
                for d in dots:
                    d.fillColor = rgb255_to_psychopy(dot_color)
                    d.fillColorSpace = "rgb"
                for item in dot_records:
                    item["color"] = tuple(dot_color)

    if not click_registered:
        fixation_positions.clear()
        if not choice_started:
            if choice_delay_plan.frame_count > 0:
                delay_timing = _begin_choice_delay(next_visual_target_perf_s)
                if delay_timing is None:
                    return _interrupted_result()
                next_visual_target_perf_s = transition_scheduler.target_after(
                    delay_timing.actual_perf_s, choice_delay_plan,
                )
            choice_indices = [index for index in range(1, len(trial_options) + 1)
                              if index not in skipped_option_indices]
            _draw_choice_scene(choice_indices)
            choice_timing = _flip_prepared_scene(
                next_visual_target_perf_s,
                "experimenter_exit_during_choice_start",
                sync_event=_frame_event_name("choice_start"),
                before_flip_callback=_open_choice_input,
                redraw_after_hold=lambda: _draw_choice_scene(choice_indices),
            )
            if choice_timing is None:
                return _interrupted_result()
            _record_option_scene(
                choice_timing, [] if is_memory else choice_indices,
            )
            if fixated_option is not None:
                if _sequential_fixation_lost():
                    if is_active_foraging and msg_logger is not None:
                        msg_logger.log(
                            "INFO", f"choice_cue_only trial_num={trial_num} reason=fixation_broken",
                            timestamp_perf_ns=choice_timing.actual_perf_ns,
                        )
                    return _interrupted_result()
                dot_fixation_gate.stop(blocking=False)
                fixated_option = None
            next_visual_target_perf_s = None
            _build_choice_hit_targets()
            _start_choice_window(choice_timing)
            choice_preview = stims_for_choice_preview if sequential else preview_images
            _show_preview([] if is_memory else [choice_preview[index - 1] for index in choice_indices])

        # Prepare the static gray scene once while the choice remains visible
        # in the front buffer. A response can therefore transition on the next
        # refresh without spending its headroom redrawing the scene.
        if white_fixation_until_choice:
            _set_fixation_color((255, 255, 255))
        bg_rect.draw()
        if fix is not None:
            fix.draw()
        clear_scene_prepared = True

        transition_request_deadline = _choice_transition_request_deadline()
        if transition_request_deadline is not None:
            if _poll_choice_until(transition_request_deadline):
                return _interrupted_result()

    if not clear_scene_prepared:
        if white_fixation_until_choice:
            _set_fixation_color((255, 255, 255))
        bg_rect.draw()
        if fix is not None:
            fix.draw()
    if click_registered or choice_deadline is None:
        clear_timing = flip_with_timestamps(win, sync_event=_sync_event("trial_clear"))
    else:
        clear_timing = transition_scheduler.flip_at(win, choice_deadline, sync_event=_sync_event("trial_clear"))
        if clear_timing is None:
            return True, None
    if choice_started and not click_registered:
        # Drain once after the blocking flip: a short tap in the final visible
        # refresh may only now be available. Require its recorded event time
        # inside the actual choice interval; never wait after the closing flip.
        final_touch = mouse_presses.poll()
        if final_touch.press_timestamp_valid and final_touch.timestamp_perf_ns < clear_timing.actual_perf_ns:
            _process_choice_touch(final_touch, origin="choice_end_buffered_touch", acquire_position=False)
    _record_option_scene(clear_timing, [], option_phase=False)
    dots.clear()
    dot_records.clear()
    fixation_positions.clear()
    preview_option_phase = False
    _show_preview([])
    _record_gray_flip(clear_timing)
    _record_transition_timing()
    return False, chosen_info


def sample_non_overlapping_positions(
    count: int,
    stim_size: Tuple[int, int],
    win_size: Tuple[int, int],
    max_attempts: int = 2000,
    margin: int = 50,
    choice_hitbox_scale: float = 1.0,
) -> List[Tuple[float, float]]:
    """Sample participant-view positions using the shared hit-box-safe geometry."""
    return prepare_afc_placement(
        False, count, None, None, stim_size, win_size,
        display_margin=margin, placement_distribution="uniform",
        choice_hitbox_scale=choice_hitbox_scale,
    ).sample(max_attempts=max_attempts)


def clamp_positions(
    positions: List[Tuple[float, float]],
    stim_size: Tuple[int, int],
    win_size: Tuple[int, int],
    margin: int = 50,
) -> List[Tuple[float, float]]:
    """Clamp a list of center positions so stimuli remain within window margins.

    Returns a new list of (x,y) positions.
    """
    half_w = win_size[0] / 2.0
    half_h = win_size[1] / 2.0
    w_stim, h_stim = stim_size
    min_x = -half_w + w_stim / 2.0 + margin
    max_x = half_w - w_stim / 2.0 - margin
    min_y = -half_h + h_stim / 2.0 + margin
    max_y = half_h - h_stim / 2.0 - margin

    out: List[Tuple[float, float]] = []
    for (x, y) in positions:
        cx = min(max(x, min_x), max_x)
        cy = min(max(y, min_y), max_y)
        out.append((cx, cy))
    return out


def sample_trial_options(files: List[Path], num_afc: int, n_trials: int, seed: Optional[int] = None) -> List[List[Path]]:
    """Sample the options for each trial.

    Each trial contains `num_afc` unique stimuli sampled without replacement.
    Trials are independent, so the same image may appear in different trials.
    """
    if seed is not None:
        random.seed(seed)
    if num_afc < 1:
        raise ValueError("num_afc must be >= 1")
    if num_afc > len(files):
        raise ValueError("num_afc cannot be larger than the number of available images")

    trial_option_sets: List[List[Path]] = []
    for _ in range(n_trials):
        trial_option_sets.append(random.sample(files, num_afc))
    return trial_option_sets


def make_color_gaussian_image(
    color_rgb_255: Tuple[int, int, int],
    size_px: Tuple[int, int],
    sigma_frac: float = 0.22,
    zero_threshold: int = 1,
) -> Image.Image:
    """Create an RGBA color patch with a centered 2D Gaussian alpha mask."""
    if not size_px or len(size_px) != 2 or size_px[0] <= 0 or size_px[1] <= 0:
        raise ValueError("size_px must be a (width, height) tuple of positive ints")

    w, h = int(size_px[0]), int(size_px[1])
    rgb = tuple(int(c) for c in color_rgb_255)
    im = Image.new("RGB", (w, h), color=rgb)

    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    sigma = max(2.0, min(w, h) * float(sigma_frac))
    yy, xx = np.mgrid[0:h, 0:w]
    gauss = np.exp(-0.5 * (((xx - cx) / sigma) ** 2 + ((yy - cy) / sigma) ** 2))
    mask_u8 = np.clip(gauss * 255.0, 0, 255).astype(np.uint8)
    if zero_threshold is not None and zero_threshold > 0:
        mask_u8[mask_u8 <= int(zero_threshold)] = 0
    im.putalpha(Image.fromarray(mask_u8, mode="L"))
    return im


def _csc1_feature_id(pair: Tuple[int, int], feature: str) -> int:
    sid, cid = pair
    if feature == "shape":
        return int(sid)
    if feature == "color":
        return int(cid)
    raise ValueError(f"Unknown feature type: {feature}")


def _csc1_feature_key(pair: Tuple[int, int], feature: str) -> Tuple[str, int]:
    return (f"{feature}_only", _csc1_feature_id(pair, feature))


def _csc1_choice_mapping(trial_type: str) -> Tuple[str, str]:
    if trial_type == "shape_to_color":
        return "shape", "color"
    if trial_type == "color_to_shape":
        return "color", "shape"
    raise ValueError("trial_type must be 'shape_to_color' or 'color_to_shape'")


def make_shape_to_shape_trial(
    *,
    n_choices: int,
    rng: Optional[random.Random] = None,
    cue_shape_id: Optional[int] = None,
) -> Tuple[List[Tuple[int, Optional[int]]], int]:
    """Construct one identity-matching trial from s14.svg through s27.svg.

    The cue/target is included exactly once among the shuffled choices. Every
    remaining choice is a different non-associated shape. ``target_index`` is
    returned as a 1-based index for ``present_delayed_afc_trial``.
    """
    n_choices = int(n_choices)
    if not 2 <= n_choices <= len(NON_ASSOCIATED_SHAPE_IDS):
        raise ValueError(
            f"n_choices must be between 2 and "
            f"{len(NON_ASSOCIATED_SHAPE_IDS)}, got {n_choices}"
        )

    if rng is None:
        rng = random.Random()

    if cue_shape_id is None:
        cue_shape_id = rng.choice(NON_ASSOCIATED_SHAPE_IDS)
    else:
        cue_shape_id = int(cue_shape_id)

    if cue_shape_id not in NON_ASSOCIATED_SHAPE_IDS:
        raise ValueError(
            "cue_shape_id must be between 14 and 27, "
            f"got {cue_shape_id}"
        )

    distractor_pool = [
        shape_id
        for shape_id in NON_ASSOCIATED_SHAPE_IDS
        if shape_id != cue_shape_id
    ]
    distractor_ids = rng.sample(distractor_pool, k=n_choices - 1)

    choice_shape_ids = [cue_shape_id, *distractor_ids]
    rng.shuffle(choice_shape_ids)

    target_index = choice_shape_ids.index(cue_shape_id) + 1
    trial_options: List[Tuple[int, Optional[int]]] = [
        (shape_id, None)
        for shape_id in choice_shape_ids
    ]
    return trial_options, target_index


def present_delayed_afc_trial(
    *,
    win: visual.Window,
    preloaded: Dict[Any, Image.Image],
    trial_options: List[Tuple[int, Optional[int]]],
    positions: List[Tuple[float, float]],
    cue_time: float,
    delay_time: float,
    choice_time: float,
    bg_rect,
    fix,
    logger,
    trial_num: int,
    target_index: int,
    trial_type: str = "shape_to_color",
    isi: float = 0.0,
    bg_rgb_255: Optional[Tuple[int, int, int]] = None,
    onset_cue: Optional[visual.ImageStim] = None,
    msg_logger=None,
    fps: Optional[float] = None,
    choice_hitbox_scale: float = 1.0,
    trial_meta: Optional[Dict[str, Any]] = None,
    cue_pos: Tuple[float, float] = (0.0, 0.0),
    external_abort_checker=None,
    show_fixation: bool = False,
    stimulus_rotation_degrees: float = 0.0,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Present one delayed AFC trial with frame-locked cue/delay/choice timing.

    Sequence:
        checkerboard onset cue click/touch -> optional pre-cue ISI ->
        feature cue -> delay -> choices -> grey

    For ``shape_to_shape`` trials, every entry in ``trial_options`` must be
    ``(shape_id, None)``, where ``shape_id`` is 14 through 27. The item at the
    1-based ``target_index`` supplies both the cue and the correct choice. All
    remaining entries are different non-associated-shape distractors.

    The AFC cue sequence always begins only after the participant clicks/touches
    the ``make_onset_cue_stim`` checkerboard stimulus.
    """
    from psychopy import core as _core

    rotation_degrees = float(stimulus_rotation_degrees)
    view = ParticipantView(rotation_degrees)

    if len(trial_options) != len(positions):
        raise ValueError("trial_options and positions must have the same length")
    if not trial_options:
        raise ValueError("trial_options must contain at least one AFC choice")
    if target_index < 1 or target_index > len(trial_options):
        raise ValueError("target_index must be 1-based and within trial_options")
    if onset_cue is None:
        raise ValueError(
            "present_delayed_afc_trial requires an onset_cue made by "
            "make_onset_cue_stim"
        )

    # Normalize every stimulus to (shape_id, color_id). Shape-only stimuli use
    # color_id=None, for example (14, None) for s14.svg.
    normalized_trial_options: List[Tuple[int, Optional[int]]] = []
    for item_number, raw_pair in enumerate(trial_options, start=1):
        try:
            shape_id, color_id = raw_pair
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Each trial_options entry must contain exactly two values: "
                "(shape_id, color_id). Use None for a shape with no associated "
                f"color. Invalid entry {item_number}: {raw_pair!r}"
            ) from exc

        try:
            normalized_shape_id = int(shape_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid shape ID in trial_options entry {item_number}: "
                f"{raw_pair!r}"
            ) from exc

        if color_id is None:
            normalized_color_id: Optional[int] = None
        else:
            try:
                normalized_color_id = int(color_id)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid color ID in trial_options entry {item_number}: "
                    f"{raw_pair!r}"
                ) from exc

        normalized_trial_options.append(
            (normalized_shape_id, normalized_color_id)
        )

    trial_options = normalized_trial_options

    if trial_type == "shape_to_shape":
        if len(trial_options) < 2:
            raise ValueError("shape_to_shape requires at least two choices")

        allowed_shape_ids = frozenset(range(14, 28))
        invalid_pairs = [
            pair
            for pair in trial_options
            if pair[0] not in allowed_shape_ids or pair[1] is not None
        ]
        if invalid_pairs:
            raise ValueError(
                "shape_to_shape trials must contain only (shape_id, None) "
                "entries for s14.svg through s27.svg. "
                f"Invalid entries: {invalid_pairs!r}"
            )

        choice_shape_ids = [pair[0] for pair in trial_options]
        if len(choice_shape_ids) != len(set(choice_shape_ids)):
            raise ValueError(
                "shape_to_shape choices must be unique so that the target "
                "appears exactly once. "
                f"Got shape IDs: {choice_shape_ids!r}"
            )

    if fps is None:
        fps, frame_dur = detect_frame_rate(win, msg_logger=msg_logger)
    else:
        fps = float(fps)
        frame_dur = 1.0 / fps
    transition_scheduler = FrameTransitionScheduler(frame_dur)

    isi_plan = plan_frame_duration(isi, fps)
    cue_plan = plan_frame_duration(cue_time, fps, minimum_frames=1)
    delay_plan = plan_frame_duration(delay_time, fps)
    choice_plan = plan_frame_duration(choice_time, fps, minimum_frames=1)
    isi_frames, isi_s = isi_plan.frame_count, isi_plan.scheduled_s
    cue_frames, cue_s = cue_plan.frame_count, cue_plan.scheduled_s
    delay_frames, delay_s = delay_plan.frame_count, delay_plan.scheduled_s
    choice_frames, choice_s = choice_plan.frame_count, choice_plan.scheduled_s

    _log_message(
        msg_logger,
        "INFO",
        (
            f"timing_quantization trial_num={trial_num} "
            f"isi={float(isi):.6f}s-> {isi_frames}fr({isi_s:.6f}s) "
            f"cue_time={float(cue_time):.6f}s-> {cue_frames}fr({cue_s:.6f}s) "
            f"delay_time={float(delay_time):.6f}s-> {delay_frames}fr({delay_s:.6f}s) "
            f"choice_time={float(choice_time):.6f}s-> {choice_frames}fr({choice_s:.6f}s)"
        ),
    )

    if trial_type == "shape_to_shape":
        cue_feature, choice_feature = "shape", "shape"
    else:
        cue_feature, choice_feature = _csc1_choice_mapping(trial_type)

    target_pair = trial_options[target_index - 1]

    def _lookup_feature_image(
        pair: Tuple[int, Optional[int]],
        feature: str,
        *,
        role: str,
    ) -> Image.Image:
        """Return an image already stored in ``preloaded``."""
        if trial_type != "shape_to_shape":
            image = preloaded.get(_csc1_feature_key(pair, feature))
            if image is None:
                image = preloaded.get(pair)
            if image is None:
                raise KeyError(
                    f"Missing {role} image for {pair!r}, feature={feature!r}"
                )
            return image

        # An existing _csc1_feature_key may already support (shape_id, None).
        # If it does not, try common explicit keys for the preloaded SVG image.
        shape_id = int(pair[0])
        candidate_keys: List[Any] = []
        try:
            candidate_keys.append(_csc1_feature_key(pair, "shape"))
        except (NameError, TypeError, ValueError, KeyError, IndexError):
            pass

        candidate_keys.extend(
            [
                ("shape", shape_id),
                pair,
                (shape_id, None),
                shape_id,
                f"s{shape_id}.svg",
                f"s{shape_id}",
            ]
        )

        checked_keys: List[Any] = []
        seen_keys = set()
        for key in candidate_keys:
            try:
                if key in seen_keys:
                    continue
                seen_keys.add(key)
            except TypeError:
                continue

            checked_keys.append(key)
            image = preloaded.get(key)
            if image is not None:
                return image

        raise KeyError(
            f"Missing {role} image for s{shape_id}.svg. Preload it under "
            f"('shape', {shape_id}) or ({shape_id}, None). "
            f"Checked keys: {checked_keys!r}"
        )

    cue_img = _lookup_feature_image(target_pair, cue_feature, role="cue")

    if trial_type == "shape_to_shape":
        _log_message(
            msg_logger,
            "INFO",
            (
                f"shape_to_shape_config trial_num={trial_num} "
                f"cue_shape=s{target_pair[0]}.svg "
                f"choice_shapes={[f's{pair[0]}.svg' for pair in trial_options]} "
                f"target_index={target_index}"
            ),
        )

    cue_stim = make_image_stim_from_array(win, cue_img, size=None, bg_rgb_255=bg_rgb_255)
    cue_stim = view.stimulus(cue_stim, pos=cue_pos, ori=-rotation_degrees)

    choice_stims: List[visual.ImageStim] = []
    choice_hit_targets: List[visual.Rect] = []
    for pair, pos in zip(trial_options, positions):
        pair = tuple(pair)
        choice_img = _lookup_feature_image(
            pair,
            choice_feature,
            role="choice",
        )
        stim = make_image_stim_from_array(win, choice_img, size=None, bg_rgb_255=bg_rgb_255)
        stim = view.stimulus(stim, pos=pos, ori=-rotation_degrees)
        choice_stims.append(stim)
        try:
            w, h = stim.size
        except Exception:
            w, h = (64.0, 64.0)
        choice_hit_targets.append(
            view.stimulus(visual.Rect(
                win,
                width=max(1.0, float(w) * float(choice_hitbox_scale)),
                height=max(1.0, float(h) * float(choice_hitbox_scale)),
                pos=pos,
                units="pix",
                fillColor=None,
                lineColor=None,
                opacity=0.0,
            ), pos=pos, ori=-rotation_degrees)
        )

    mouse = view.mouse(event.Mouse(win=win))
    mouse_presses = MousePressTracker(mouse)
    try:
        event.clearEvents(eventType="mouse")
    except Exception:
        pass


    def _set_initiation_time(*, perf_ns: int) -> None:
        if trial_meta is None or "initiation_task_time_ns" in trial_meta:
            return
        try:
            trial_meta["initiation_task_time_ns"] = logger.task_time_ns(timestamp_perf_ns=perf_ns)
        except Exception:
            trial_meta["initiation_task_time_ns"] = ""

    def _record_gray_flip(timing) -> None:
        if trial_meta is not None:
            trial_meta["gray_flip_perf_s"] = timing.actual_perf_s
            trial_meta["gray_flip_perf_ns"] = timing.actual_perf_ns
            trial_meta["gray_flip_requested_perf_ns"] = timing.requested_perf_ns

    def _abort_from_input(reason: str) -> bool:
        if external_abort_checker is not None:
            if external_abort_checker():
                _log_message(msg_logger, "WARN", f"external_abort trial_num={trial_num} reason={reason}")
                return True
        if event.getKeys(["escape"]):
            _log_message(msg_logger, "WARN", f"escape_pressed trial_num={trial_num} reason={reason}")
            return True
        return False

    def _draw_fixation_if_requested() -> None:
        if show_fixation and fix is not None:
            fix.draw()

    def _draw_blank() -> None:
        bg_rect.draw()
        _draw_fixation_if_requested()


    # Mandatory self-initiation cue: show the checkerboard cue and wait for a *new*
    # click/touch inside its bounds before beginning the AFC cue/delay/choice sequence.
    try:
        onset_cue.opacity = 1.0
    except Exception:
        pass
    bg_rect.draw()
    onset_cue.draw()
    mouse_presses.reset()
    onset_timing = flip_with_timestamps(win)
    oc_perf = onset_timing.actual_perf_s
    logger.log_frame_flip(
        trial_num=trial_num,
        event="onset_cue_on",
        timestamp_perf_ns=onset_timing.actual_perf_ns,
        requested_timestamp_perf_ns=onset_timing.requested_perf_ns,
    )
    while True:
        if _abort_from_input("during_onset_cue"):
            return True, None
        touch_sample = mouse_presses.poll()
        click_pos = touch_sample.position
        if touch_sample.press_started:
            try:
                oc_w, oc_h = onset_cue.size
            except Exception:
                oc_w, oc_h = (200, 200)
            oc_x, oc_y = getattr(onset_cue, "pos", (0, 0))
            if abs(click_pos[0] - oc_x) <= oc_w / 2.0 and abs(click_pos[1] - oc_y) <= oc_h / 2.0:
                click_perf = touch_sample.timestamp_perf_s
                _set_initiation_time(perf_ns=touch_sample.timestamp_perf_ns)
                logger.log_interaction(
                    trial_num=trial_num,
                    event="cue_touch",
                    timestamp_perf_ns=touch_sample.timestamp_perf_ns,
                )
                _log_message(
                    msg_logger,
                    "INFO",
                    (
                        f"checkerboard_onset_cue_touch trial_num={trial_num} "
                        f"click_xy={tuple(click_pos)}"
                    ),
                )
                # Prevent the onset-cue press from carrying into the choice window.
                while any(mouse.getPressed()):
                    if _abort_from_input("waiting_for_onset_cue_release"):
                        return True, None
                    service_sync_bar(win)
                    _core.wait(0.002)
                mouse_presses.reset()
                break
        service_sync_bar(win)
        _core.wait(0.002)

    next_visual_target_perf_s: Optional[float] = None
    if isi_frames > 0:
        if _abort_from_input("during_pre_cue_isi"):
            return True, None
        _draw_blank()
        isi_timing = flip_with_timestamps(win)
        next_visual_target_perf_s = transition_scheduler.target_after(
            isi_timing.actual_perf_s,
            isi_plan,
        )
        _log_message(
            msg_logger,
            "INFO",
            f"pre_cue_interval trial_num={trial_num} duration_s={isi_s:.6f}",
        )

    bg_rect.draw()
    cue_stim.draw()
    _draw_fixation_if_requested()
    if next_visual_target_perf_s is None:
        if _abort_from_input("during_cue"):
            return True, None
        cue_timing = flip_with_timestamps(win)
    else:
        cue_timing = transition_scheduler.flip_at(
            win,
            next_visual_target_perf_s,
            poll_callback=lambda: _abort_from_input("during_pre_cue_isi"),
        )
        if cue_timing is None:
            return True, None
    cue_perf = cue_timing.actual_perf_s
    _set_initiation_time(perf_ns=cue_timing.actual_perf_ns)
    if trial_meta is not None:
        trial_meta["cue_flip_perf_s"] = float(cue_perf)
        trial_meta["cue_feature"] = cue_feature
        trial_meta["choice_feature"] = choice_feature
        trial_meta["target_pair"] = target_pair
        trial_meta["target_shape_id"] = int(target_pair[0])
        trial_meta["target_color_id"] = target_pair[1]
        trial_meta["choice_pairs"] = list(trial_options)
    logger.log_frame_flip(
        trial_num=trial_num,
        event="feature_cue_on",
        timestamp_perf_ns=cue_timing.actual_perf_ns,
        requested_timestamp_perf_ns=cue_timing.requested_perf_ns,
        requested_duration=cue_plan.requested_s,
    )
    next_visual_target_perf_s = transition_scheduler.target_after(
        cue_perf,
        cue_plan,
    )

    if delay_frames > 0:
        _draw_blank()
        delay_timing = transition_scheduler.flip_at(
            win,
            next_visual_target_perf_s,
            poll_callback=lambda: _abort_from_input("during_cue"),
        )
        if delay_timing is None:
            return True, None
        delay_perf = delay_timing.actual_perf_s
        if trial_meta is not None:
            trial_meta["delay_flip_perf_s"] = float(delay_perf)
        logger.log_frame_flip(
            trial_num=trial_num,
            event="delay_start",
            timestamp_perf_ns=delay_timing.actual_perf_ns,
            requested_timestamp_perf_ns=delay_timing.requested_perf_ns,
            requested_duration=delay_plan.requested_s,
        )
        next_visual_target_perf_s = transition_scheduler.target_after(
            delay_perf,
            delay_plan,
        )

    def _match_choice(click_pos: Tuple[float, float]) -> Optional[int]:
        for idx, target in enumerate(choice_hit_targets, start=1):
            try:
                if target.contains(click_pos):
                    return idx
            except Exception:
                pass
        return None

    bg_rect.draw()
    for stim in choice_stims:
        stim.draw()
    _draw_fixation_if_requested()
    choice_timing = transition_scheduler.flip_at(
        win,
        next_visual_target_perf_s,
        poll_callback=lambda: _abort_from_input("during_delay"),
        before_flip_callback=mouse_presses.reset,
    )
    if choice_timing is None:
        return True, None
    choice_perf = choice_timing.actual_perf_s
    if trial_meta is not None:
        trial_meta["choice_start_perf_s"] = float(choice_perf)
    logger.log_frame_flip(
        trial_num=trial_num,
        event="options_on",
        timestamp_perf_ns=choice_timing.actual_perf_ns,
        requested_timestamp_perf_ns=choice_timing.requested_perf_ns,
        requested_duration=choice_plan.requested_s,
    )
    logger.log_frame_flip(
        trial_num=trial_num,
        event="choice_start",
        timestamp_perf_ns=choice_timing.actual_perf_ns,
        requested_timestamp_perf_ns=choice_timing.requested_perf_ns,
        requested_duration=choice_plan.requested_s,
    )

    choice_deadline = choice_perf + float(choice_s)
    choice_transition_request_deadline = max(
        choice_perf,
        flip_submission_time(choice_deadline, frame_dur),
    )
    choice_info: Optional[Dict[str, Any]] = None
    start_touch = mouse_presses.poll()

    if start_touch.active:
        start_pos = start_touch.position
        immediate_idx = _match_choice(start_pos)
        if immediate_idx is not None:
            click_perf = start_touch.timestamp_perf_s
            correct = immediate_idx == int(target_index)
            logger.log_interaction(
                trial_num=trial_num,
                event="option_touch",
                timestamp_perf_ns=start_touch.timestamp_perf_ns,
            )
            choice_info = {
                "chosen_index": int(immediate_idx),
                "chosen_pos": tuple(positions[immediate_idx - 1]),
                "chosen_pair": trial_options[immediate_idx - 1],
                "chosen_shape_id": int(trial_options[immediate_idx - 1][0]),
                "chosen_color_id": trial_options[immediate_idx - 1][1],
                "choice_start_perf_s": float(choice_perf),
                "choice_time_perf_s": float(click_perf),
                "reaction_time_s": float(click_perf - choice_perf),
                "touch_x": float(start_pos[0]),
                "touch_y": float(start_pos[1]),
                "is_correct": bool(correct),
                "target_index": int(target_index),
                "target_pair": target_pair,
                "target_shape_id": int(target_pair[0]),
                "target_color_id": target_pair[1],
                "trial_type": trial_type,
                "cue_feature": cue_feature,
                "choice_feature": choice_feature,
            }

    # Prepare the next visual state once; the front buffer keeps the choices
    # visible while input is polled.
    _draw_blank()
    poll_interval_s = 0.002
    while (
        time.perf_counter() < choice_transition_request_deadline
        and choice_info is None
    ):
        if _abort_from_input("during_choice"):
            return True, None
        touch_sample = mouse_presses.poll()
        click_pos = touch_sample.position
        if touch_sample.press_started:
            chosen_idx = _match_choice(click_pos)
            _log_message(
                msg_logger,
                "INFO",
                (
                    f"choice_touch_attempt trial_num={trial_num} "
                    f"click_xy={tuple(click_pos)} matched_idx={chosen_idx}"
                ),
            )
            if chosen_idx is not None:
                click_perf = touch_sample.timestamp_perf_s
                correct = chosen_idx == int(target_index)
                logger.log_interaction(
                    trial_num=trial_num,
                    event="option_touch",
                    timestamp_perf_ns=touch_sample.timestamp_perf_ns,
                )
                choice_info = {
                    "chosen_index": int(chosen_idx),
                    "chosen_pos": tuple(positions[chosen_idx - 1]),
                    "chosen_pair": trial_options[chosen_idx - 1],
                    "chosen_shape_id": int(trial_options[chosen_idx - 1][0]),
                    "chosen_color_id": trial_options[chosen_idx - 1][1],
                    "choice_start_perf_s": float(choice_perf),
                    "choice_time_perf_s": float(click_perf),
                    "reaction_time_s": float(click_perf - choice_perf),
                    "touch_x": float(click_pos[0]),
                    "touch_y": float(click_pos[1]),
                    "is_correct": bool(correct),
                    "target_index": int(target_index),
                    "target_pair": target_pair,
                    "target_shape_id": int(target_pair[0]),
                    "target_color_id": target_pair[1],
                    "trial_type": trial_type,
                    "cue_feature": cue_feature,
                    "choice_feature": choice_feature,
                }
                break
        service_sync_bar(win, deadline_perf_s=choice_transition_request_deadline)
        remaining = choice_transition_request_deadline - time.perf_counter()
        if remaining > 0:
            _core.wait(min(poll_interval_s, remaining))

    if choice_info is None:
        gray_timing = transition_scheduler.flip_at(win, choice_deadline)
        if gray_timing is None:
            return True, None
    else:
        gray_timing = flip_with_timestamps(win)
    gray_perf = gray_timing.actual_perf_s
    _record_gray_flip(gray_timing)
    if trial_meta is not None:
        trial_meta["gray_flip_requested_perf_s"] = float(
            gray_timing.requested_perf_s
        )
        trial_meta["main_display_transition_count"] = (
            transition_scheduler.transition_count
        )
        trial_meta["main_display_transition_misses"] = (
            transition_scheduler.missed_transition_count
        )
        trial_meta["main_display_max_transition_error_s"] = (
            transition_scheduler.maximum_absolute_error_s
        )

    if choice_info is None:
        _log_message(
            msg_logger,
            "INFO",
            (
                f"choice_timeout trial_num={trial_num} trial_type={trial_type} "
                f"target_index={target_index} target_pair={target_pair}"
            ),
        )
    else:
        _log_message(
            msg_logger,
            "INFO",
            (
                f"choice_registered trial_num={trial_num} idx={choice_info['chosen_index']} "
                f"chosen_pair={choice_info['chosen_pair']} "
                f"correct={int(choice_info['is_correct'])} trial_type={trial_type} "
                f"target_index={target_index} target_pair={target_pair}"
            ),
        )

    return False, choice_info

    
# -----------------------------------------------------------------------------------------
# Trial Buffer Manager (for background trial generation with multiprocessing)
# -----------------------------------------------------------------------------------------

def _trial_buffer_worker_generic(
    trial_generator_func: Callable[[int, dict], dict],
    config: dict,
    trial_queue: Any,
    stop_event: Any,
    start_idx: int = 0,
):
    """
    Generic worker process that generates trials in the background.
    
    Args:
        trial_generator_func: Callable that takes (trial_idx, config) and returns trial dict
        config: Configuration dictionary to pass to the generator
        trial_queue: Queue to push generated trials into
        stop_event: Event to signal worker to stop
        start_idx: Starting trial index
    """
    trial_idx = start_idx
    while not stop_event.is_set():
        try:
            trial_data = trial_generator_func(trial_idx, config)
            while not stop_event.is_set():
                try:
                    trial_queue.put(trial_data, timeout=0.1)
                    break
                except queue.Full:
                    continue
            trial_idx += 1
        except Exception as e:
            # Put error into queue for main process to handle
            error_text = str(e) or repr(e)
            error_trace = traceback.format_exc()
            while not stop_event.is_set():
                try:
                    trial_queue.put(
                        {
                            "type": "error",
                            "error": error_text,
                            "traceback": error_trace,
                            "trial_idx": trial_idx,
                        },
                        timeout=0.1,
                    )
                    break
                except queue.Full:
                    continue
            break


class TrialBufferManager:
    """
    Generic trial buffer manager that uses multiprocessing to pre-generate trials
    on a separate core. Works with any task paradigm by taking a user-defined
    trial generation callable.
    
    The trial_generator_func should be a function that takes:
        - trial_idx: int (the index of the trial to generate)
        - config: dict (containing any parameters needed for generation)
    
    And returns a dictionary representing the trial data.
    
    Example usage:
        def my_trial_generator(trial_idx: int, config: dict) -> dict:
            # Generate trial based on config
            return {"trial_idx": trial_idx, "stimuli": [...], ...}
        
        buffer_mgr = TrialBufferManager(
            trial_generator_func=my_trial_generator,
            config={"param1": value1, "param2": value2},
            buffer_size=5
        )
        
        # In your task loop:
        trial_data = buffer_mgr.get_next_trial()
        # Use trial_data...
        
        # When done:
        buffer_mgr.close()
    """
    
    def __init__(
        self, 
        trial_generator_func: Callable[[int, dict], dict],
        config: dict,
        buffer_size: int = 5,
        start_idx: int = 0,
    ):
        """
        Initialize the trial buffer manager.
        
        Args:
            trial_generator_func: A callable that generates trial data.
                                  Must take (trial_idx: int, config: dict) -> dict
            config: Dictionary of configuration parameters to pass to generator
            buffer_size: Maximum number of trials to buffer ahead (default: 5)
            start_idx: Starting trial index (default: 0)
        """
        self.trial_generator_func = trial_generator_func
        self.config = config
        self.buffer_size = buffer_size
        self.start_idx = start_idx
        self.next_trial_idx = start_idx
        
        # Set up multiprocessing with spawn context (required for some libraries like PsychoPy)
        ctx = mp.get_context('spawn')
        self.trial_queue = ctx.Queue(maxsize=buffer_size)
        self.stop_event = ctx.Event()
        
        # Start the worker process
        self.worker = ctx.Process(
            target=_trial_buffer_worker_generic,
            args=(trial_generator_func, config, self.trial_queue, self.stop_event, start_idx)
        )
        self.worker.start()
        self.is_closed = False
    
    def get_next_trial(self, *, timeout=30.0) -> Optional[dict]:
        """
        Get the next pre-generated trial from the buffer.
        
        Returns:
            Dictionary containing the trial data generated by trial_generator_func.
            With a short timeout, returns None while a live worker is preparing
            the next item so callers can keep servicing input and deadlines.
            
        Raises:
            RuntimeError: If the buffer manager has been closed or worker encountered an error
        """
        if self.is_closed:
            raise RuntimeError("TrialBufferManager has been closed")
        
        try:
            trial_data = self.trial_queue.get(timeout=timeout)
            
            # Check if worker sent an error
            if isinstance(trial_data, dict) and trial_data.get("type") == "error":
                error_text = trial_data.get("error", "Unknown worker error")
                trial_idx = trial_data.get("trial_idx")
                trace_text = trial_data.get("traceback")
                details = f"Trial generation error at trial_idx={trial_idx}: {error_text}"
                if trace_text:
                    details = f"{details}\n{trace_text}"
                raise RuntimeError(details)
            
            self.next_trial_idx += 1
            return trial_data
            
        except queue.Empty:
            if timeout < 30.0 and self.worker.is_alive():
                return None
            self.close()
            raise RuntimeError("Trial generation worker timed out or exited") from None
        except Exception as e:
            self.close()
            raise RuntimeError(f"Failed to get next trial: {e}")
    
    def close(self):
        """
        Clean up the worker process and release resources.
        Should be called when done using the buffer manager.
        """
        if self.is_closed:
            return
            
        self.is_closed = True
        self.stop_event.set()
        
        # Give worker time to finish cleanly
        self.worker.join(timeout=2.0)
        
        # Force terminate if still alive
        if self.worker.is_alive():
            self.worker.terminate()
            self.worker.join(timeout=1.0)
    
    def __del__(self):
        """Destructor to ensure cleanup happens even if close() not called."""
        self.close()
