"""Video validation, refresh cadence planning, and shared-frame mirroring."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
import math
from multiprocessing import shared_memory
from pathlib import Path
import random
import shutil
import struct
import subprocess
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .bounded_process import run_command_bounded
from .frame_timing import plan_frame_duration


REQUIRED_VIDEO_CODEC = "hevc"
REQUIRED_VIDEO_PIXEL_FORMAT = "yuv420p"
VideoSourceSpec = str | Path | Sequence[str | Path | float]

_SEQUENCE = struct.Struct("<Q")
_SLOT_METADATA = struct.Struct("<QqIIIddq")
_SHARED_VIDEO_SLOT_COUNT = 4
_HEADER_SIZE = 256


def _slot_metadata_offset(slot_index: int) -> int:
    return _SEQUENCE.size + (int(slot_index) * _SLOT_METADATA.size)


@dataclass(frozen=True)
class VideoSource:
    path: Path
    bounds_s: tuple[float, float] | None = None


def _video_file_entries(video_files):
    if isinstance(video_files, Mapping):
        if any(not isinstance(name, str) or not name.strip() for name in video_files):
            raise ValueError("video_files keys must be non-empty video names")
        entries = video_files.items()
    elif isinstance(video_files, Sequence) and not isinstance(video_files, (str, bytes)):
        entries = enumerate(video_files)
    else:
        raise ValueError("video_files must be a list or a mapping of video names to sources")
    if not video_files:
        raise ValueError("video_files must contain at least one video source")
    return entries


def _video_path(value, field):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{field} must be a non-empty path")
    return Path(value).expanduser()


def _resolve_video_path(path):
    path = path.absolute()
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    return path


def parse_video_source(value, *, field: str) -> VideoSource:
    """Parse a path or a path with allowed seconds measured from the first frame."""
    if not isinstance(value, (list, tuple)):
        return VideoSource(_video_path(value, field))
    if len(value) != 3:
        raise ValueError(f"{field} must be a path or [PATH, START_SECONDS, END_SECONDS]")
    path, start, end = value
    if (
        any(type(bound) not in (int, float) or not math.isfinite(bound) for bound in (start, end))
        or not 0 <= start < end
    ):
        raise ValueError(f"{field} bounds must be finite seconds with 0 <= start < end")
    return VideoSource(_video_path(path, field), (float(start), float(end)))


def resolve_video_files(video_files: Sequence[str] | Mapping[str, str]) -> list[Path]:
    return [
        _resolve_video_path(_video_path(value, f"video_files[{key!r}]"))
        for key, value in _video_file_entries(video_files)
    ]


def resolve_video_sources(
    video_files: Sequence[VideoSourceSpec] | Mapping[str, VideoSourceSpec],
) -> list[VideoSource]:
    """Resolve configured paths without touching media on the network mount."""
    sources = []
    for key, value in _video_file_entries(video_files):
        source = parse_video_source(value, field=f"video_files[{key!r}]")
        sources.append(VideoSource(source.path.absolute(), source.bounds_s))
    return sources


def validate_video_source(
    video_path: Path, stream: dict[str, Any], *, clip_duration_seconds: float,
    frame_rate: float | None, require_pi5_compatible: bool = False,
) -> float:
    """Validate the media and return the frame rate to use for playback."""
    validate_hevc_stream(
        video_path,
        stream,
        require_pi5_compatible=require_pi5_compatible,
    )
    source_duration_s = video_duration_seconds(stream)
    source_time_origin_s = video_time_origin_seconds(stream)
    if source_duration_s <= 0.0:
        raise ValueError(f"Video duration is missing or invalid: {video_path}")
    if source_duration_s + 1e-9 < clip_duration_seconds:
        raise ValueError(
            f"Video is shorter than clip_duration_seconds: {video_path} "
            f"({source_duration_s:.6f}s < {clip_duration_seconds:.6f}s)"
        )
    stream["start_time"] = source_time_origin_s
    probed_rate = parse_frame_rate(
        stream.get("avg_frame_rate") or stream.get("r_frame_rate")
    )
    if probed_rate <= 0.0:
        raise ValueError(f"Video frame rate is missing or invalid: {video_path}")
    if frame_rate is not None and abs(probed_rate - frame_rate) > 0.001:
        raise ValueError(
            f"Video frame rate {probed_rate:.6f} does not match configured "
            f"frame_rate {frame_rate:.6f}: {video_path}. Normalize the "
            "source offline or use its exact configured rate."
        )
    average_rate = parse_frame_rate(stream.get("avg_frame_rate"))
    nominal_rate = parse_frame_rate(stream.get("r_frame_rate"))
    if (
        average_rate > 0.0
        and nominal_rate > 0.0
        and abs(average_rate - nominal_rate) > 0.001
    ):
        raise ValueError(
            f"Video reports inconsistent average/nominal frame rates "
            f"({average_rate:.6f}/{nominal_rate:.6f}): {video_path}. "
            "Normalize it to exact CFR during preprocessing."
        )
    return probed_rate if frame_rate is None else frame_rate


def parse_video_frame_rate(value) -> float | str:
    if value == "source":
        return value
    try:
        rate = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("frame_rate must be a positive finite value or 'source'") from exc
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError("frame_rate must be a positive finite value or 'source'")
    return rate


def parse_frame_rate(value: Any) -> float:
    """Parse an ffprobe frame-rate value such as ``30000/1001``."""
    text = str(value or "").strip()
    if not text or text == "0/0":
        return 0.0
    try:
        return float(Fraction(text))
    except (ValueError, ZeroDivisionError):
        return 0.0


def video_duration_seconds(stream: dict[str, Any]) -> float:
    """Return a validated ffprobe stream/container duration in seconds."""
    try:
        duration = float(stream.get("duration", 0.0) or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    if not math.isfinite(duration) or duration <= 0.0:
        return 0.0
    return duration


def video_time_origin_seconds(stream: dict[str, Any]) -> float:
    """Return the non-negative media PTS origin reported by ffprobe."""
    raw_value = stream.get("start_time", 0.0)
    if raw_value in (None, "", "N/A"):
        return 0.0
    try:
        origin = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError("video start_time is invalid") from exc
    if not math.isfinite(origin) or origin < 0.0:
        raise ValueError(
            "video start_time must be finite and non-negative; "
            "rebase the source timestamps during preprocessing"
        )
    return origin


def probe_video_stream(
    video_path: str | Path,
    ffprobe_bin: str = "ffprobe",
    *, timeout_s: Optional[float] = None,
) -> dict[str, Any]:
    """Return first-video-stream ffprobe metadata, or an empty mapping."""
    ffprobe_path = shutil.which(ffprobe_bin) or ffprobe_bin
    command = [
        ffprobe_path,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        (
            "stream=codec_name,profile,level,width,height,pix_fmt,"
            "r_frame_rate,avg_frame_rate,start_time,duration,field_order,"
            "has_b_frames,nb_frames,color_range,color_space:format=duration"
        ),
        "-of",
        "json",
        str(video_path),
    ]
    try:
        result = (
            subprocess.run(command, check=True, capture_output=True, text=True)
            if timeout_s is None else run_command_bounded(command, check=True, timeout_s=timeout_s)
        )
        payload = json.loads(result.stdout)
    except Exception:
        return {}
    streams = payload.get("streams", [])
    if not streams:
        return {}
    stream = dict(streams[0])
    if video_duration_seconds(stream) <= 0.0:
        format_info = payload.get("format", {})
        if isinstance(format_info, dict):
            format_duration = format_info.get("duration")
            if format_duration not in (None, "", "N/A"):
                stream["duration"] = format_duration
    return stream


@dataclass(frozen=True)
class VideoClipSelection:
    source_duration_s: float
    source_time_origin_s: float
    start_s: float
    end_s: float
    duration_s: float
    start_frame: Optional[int] = None
    frame_count: int = 0
    frame_rate: float = 30.0
    requested_duration_s: float = 0.0


class VideoPlaybackFailure(RuntimeError):
    """A playback error with the presentation data collected up to failure."""

    def __init__(self, error: Exception, playback_info: dict[str, Any]):
        super().__init__(str(error))
        self.playback_info = playback_info
        self.reason = f"playback_error:{type(error).__name__}"


@dataclass(frozen=True)
class VideoRefreshCadence:
    """Nearest-VBL schedule for a fixed sequence of source frames."""

    video_frame_count: int
    video_frame_rate: float
    display_refresh_rate: float
    nominal_refreshes_per_video_frame: float
    frame_refresh_counts: tuple[int, ...]
    refresh_boundaries: tuple[int, ...]
    refresh_count_histogram: tuple[tuple[int, int], ...]
    total_refreshes: int
    source_duration_s: float
    scheduled_display_duration_s: float
    final_phase_error_s: float
    maximum_absolute_phase_error_s: float

    def refreshes_for_source_frames(
        self,
        first_frame_index: int,
        frame_count: int,
    ) -> int:
        """Return physical refreshes occupied by a source-frame interval."""
        first = max(0, min(self.video_frame_count, int(first_frame_index)))
        end = max(first, min(self.video_frame_count, first + int(frame_count)))
        return self.refresh_boundaries[end] - self.refresh_boundaries[first]


def plan_video_refresh_cadence(
    video_frame_count: int,
    video_frame_rate: float,
    display_refresh_rate: float,
) -> VideoRefreshCadence:
    """Map source-frame boundaries to nearest display refreshes.

    Each boundary is rounded independently from its absolute ideal position,
    using round-half-up on an exact rational ratio. Consequently, phase error
    never accumulates beyond half a display refresh. Adjacent boundary
    differences become the per-frame hold counts.
    """
    raw_video_frame_count = video_frame_count
    if isinstance(raw_video_frame_count, bool):
        raise ValueError("video_frame_count must be a positive integer")
    video_frame_count = int(raw_video_frame_count)
    if (
        video_frame_count <= 0
        or video_frame_count != raw_video_frame_count
    ):
        raise ValueError("video_frame_count must be a positive integer")
    video_frame_rate = float(video_frame_rate)
    display_refresh_rate = float(display_refresh_rate)
    if not math.isfinite(video_frame_rate) or video_frame_rate <= 0.0:
        raise ValueError("video_frame_rate must be positive and finite")
    if (
        not math.isfinite(display_refresh_rate)
        or display_refresh_rate <= 0.0
    ):
        raise ValueError("display_refresh_rate must be positive and finite")

    refresh_ratio = Fraction(str(display_refresh_rate)) / Fraction(
        str(video_frame_rate)
    )
    boundaries = [0]
    holds: list[int] = []
    histogram: dict[int, int] = {}
    maximum_absolute_phase_error_s = 0.0

    for boundary_index in range(1, video_frame_count + 1):
        ideal_boundary = boundary_index * refresh_ratio
        # floor(x + 1/2), evaluated with integers to avoid float drift and
        # Python's alternating ties-to-even behavior.
        refresh_boundary = (
            (2 * ideal_boundary.numerator) + ideal_boundary.denominator
        ) // (2 * ideal_boundary.denominator)
        hold_count = int(refresh_boundary - boundaries[-1])
        if hold_count < 1:
            raise ValueError(
                "The measured display rate cannot show every source frame "
                f"at least once: source frame {boundary_index - 1} would "
                "receive zero physical refreshes"
            )
        boundaries.append(int(refresh_boundary))
        holds.append(hold_count)
        histogram[hold_count] = histogram.get(hold_count, 0) + 1
        actual_boundary_s = float(refresh_boundary) / display_refresh_rate
        ideal_boundary_s = float(boundary_index) / video_frame_rate
        maximum_absolute_phase_error_s = max(
            maximum_absolute_phase_error_s,
            abs(actual_boundary_s - ideal_boundary_s),
        )

    total_refreshes = boundaries[-1]
    source_duration_s = video_frame_count / video_frame_rate
    scheduled_display_duration_s = total_refreshes / display_refresh_rate
    return VideoRefreshCadence(
        video_frame_count=video_frame_count,
        video_frame_rate=video_frame_rate,
        display_refresh_rate=display_refresh_rate,
        nominal_refreshes_per_video_frame=float(refresh_ratio),
        frame_refresh_counts=tuple(holds),
        refresh_boundaries=tuple(boundaries),
        refresh_count_histogram=tuple(sorted(histogram.items())),
        total_refreshes=total_refreshes,
        source_duration_s=source_duration_s,
        scheduled_display_duration_s=scheduled_display_duration_s,
        final_phase_error_s=(
            scheduled_display_duration_s - source_duration_s
        ),
        maximum_absolute_phase_error_s=maximum_absolute_phase_error_s,
    )


def video_clip_bounds(
    stream: dict[str, Any], bounds_s: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Limit the configured interval to the available source duration."""
    source_duration_s = video_duration_seconds(stream)
    if bounds_s is None:
        return 0.0, source_duration_s
    return bounds_s[0], min(bounds_s[1], source_duration_s)


def video_clip_start_frames(
    bounds_s: tuple[float, float], frame_count: int, frame_rate: float,
) -> tuple[int, int]:
    """Return the inclusive range of frame-aligned starts that fit the bounds."""
    start_s, end_s = bounds_s
    first = math.ceil(start_s * frame_rate - 1e-9)
    last = math.floor(end_s * frame_rate + 1e-9) - frame_count
    if first > last:
        raise ValueError(
            f"No frame-aligned clip of {frame_count / frame_rate:g}s fits bounds [{start_s:g}, {end_s:g}]"
        )
    return first, last


def select_random_video_clip(
    stream: dict[str, Any],
    clip_duration_s: float,
    *,
    rng: Optional[random.Random] = None,
    frame_rate: float = 30.0,
    bounds_s: tuple[float, float] | None = None,
) -> VideoClipSelection:
    """Select a random clip on the configured video-frame timebase."""
    return plan_video_clip(stream, clip_duration_s, rng=rng, frame_rate=frame_rate, bounds_s=bounds_s)


def plan_video_clip(
    stream: dict[str, Any],
    clip_duration_s: float,
    *,
    start_time_s: Optional[float] = None,
    rng: Optional[random.Random] = None,
    frame_rate: float = 30.0,
    bounds_s: tuple[float, float] | None = None,
) -> VideoClipSelection:
    """Plan a clip at a fixed offset from the source's first frame, or a random offset."""
    clip_duration_s = float(clip_duration_s)
    if not math.isfinite(clip_duration_s) or clip_duration_s <= 0.0:
        raise ValueError("clip_duration_seconds must be a positive finite value")

    source_duration_s = video_duration_seconds(stream)
    if source_duration_s <= 0.0:
        raise ValueError("video duration is missing or invalid")
    source_time_origin_s = video_time_origin_seconds(stream)
    configured_frame_rate = float(frame_rate)
    if not math.isfinite(configured_frame_rate) or configured_frame_rate <= 0.0:
        raise ValueError("frame_rate must be a positive finite value")
    duration_plan = plan_frame_duration(
        clip_duration_s,
        configured_frame_rate,
        minimum_frames=1,
    )
    scheduled_duration_s = duration_plan.scheduled_s
    if scheduled_duration_s > source_duration_s + 1e-9:
        raise ValueError(
            f"clip_duration_seconds={clip_duration_s:.6f} exceeds "
            f"source duration {source_duration_s:.6f}"
        )

    bounds = video_clip_bounds(stream, bounds_s)
    minimum_start_frame, maximum_start_frame = video_clip_start_frames(
        bounds, duration_plan.frame_count, configured_frame_rate,
    )
    if start_time_s is None:
        start_frame = (rng or random.Random()).randint(minimum_start_frame, maximum_start_frame)
    else:
        minimum_start_s, end_s = bounds
        maximum_start_s = end_s - scheduled_duration_s
        if not math.isfinite(start_time_s) or not minimum_start_s <= start_time_s <= maximum_start_s + 1e-9:
            raise ValueError(
                f"Reference start {start_time_s:g}s is outside the valid range "
                f"{minimum_start_s:g}–{maximum_start_s:g}s"
            )
        start_frame = int(math.floor(start_time_s * configured_frame_rate + 0.5))
        if not minimum_start_frame <= start_frame <= maximum_start_frame:
            raise ValueError("Frame-aligned reference clip is outside the allowed bounds")
    start_s = source_time_origin_s + (
        float(start_frame) / configured_frame_rate
    )
    end_s = start_s + scheduled_duration_s
    return VideoClipSelection(
        source_duration_s=source_duration_s,
        source_time_origin_s=source_time_origin_s,
        start_s=start_s,
        end_s=end_s,
        duration_s=scheduled_duration_s,
        start_frame=start_frame,
        frame_count=duration_plan.frame_count,
        frame_rate=configured_frame_rate,
        requested_duration_s=clip_duration_s,
    )


def validate_hevc_stream(
    video_path: str | Path,
    stream: dict[str, Any],
    *,
    require_pi5_compatible: bool = False,
) -> None:
    """Require the HEVC Main/yuv420p format used by the Pi 5 playback path."""
    path = Path(video_path)
    codec = str(stream.get("codec_name", "")).strip().lower()
    pixel_format = str(stream.get("pix_fmt", "")).strip().lower()
    profile = str(stream.get("profile", "")).strip().lower()
    width = int(stream.get("width", 0) or 0)
    height = int(stream.get("height", 0) or 0)
    field_order = str(stream.get("field_order", "")).strip().lower()
    frame_rate = parse_frame_rate(
        stream.get("avg_frame_rate") or stream.get("r_frame_rate")
    )

    problems: list[str] = []
    if codec != REQUIRED_VIDEO_CODEC:
        problems.append(f"codec={codec or 'unknown'} (required hevc/H.265)")
    if pixel_format != REQUIRED_VIDEO_PIXEL_FORMAT:
        problems.append(
            f"pix_fmt={pixel_format or 'unknown'} (required yuv420p 8-bit 4:2:0)"
        )
    if profile != "main":
        problems.append(f"profile={profile or 'unknown'} (required Main)")
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        problems.append(f"size={width}x{height} (required positive even dimensions)")
    if field_order not in {"", "unknown", "progressive"}:
        problems.append(
            f"field_order={field_order} (interlaced motion must be "
            "deinterlaced during preprocessing)"
        )

    if require_pi5_compatible and frame_rate <= 0.0:
        problems.append("frame_rate=unknown (required for Pi playback validation)")

    if problems:
        detail = "; ".join(problems)
        raise ValueError(
            f"Video is not compatible with the required HEVC playback format: "
            f"{path.name}: {detail}. Run bin/preprocess_videos.py first."
        )


def raspberry_pi_model(model_path: str | Path = "/proc/device-tree/model") -> str:
    try:
        return Path(model_path).read_bytes().replace(b"\x00", b"").decode(
            "utf-8", errors="replace"
        ).strip()
    except OSError:
        return ""


def is_raspberry_pi(model_path: str | Path = "/proc/device-tree/model") -> bool:
    return "raspberry pi" in raspberry_pi_model(model_path).lower()


class SharedVideoFrameBuffer:
    """Four-slot, latest-frame-wins shared memory for displayed RGB frames."""

    def __init__(self, maximum_frame_bytes: int):
        self.maximum_frame_bytes = int(maximum_frame_bytes)
        if self.maximum_frame_bytes <= 0:
            raise ValueError("maximum_frame_bytes must be positive")
        total_bytes = _HEADER_SIZE + (
            _SHARED_VIDEO_SLOT_COUNT * self.maximum_frame_bytes
        )
        self._shm = shared_memory.SharedMemory(create=True, size=total_bytes)
        self._sequence = 0
        self._closed = False
        # Fault in the complete preview ring before timing-critical playback.
        # Otherwise the first post-onset preview copy can incur shared-memory
        # page allocation while the main process is racing the next VBL.
        np.ndarray(
            (total_bytes,),
            dtype=np.uint8,
            buffer=self._shm.buf,
        ).fill(0)

    @property
    def name(self) -> str:
        return self._shm.name

    @property
    def sequence(self) -> int:
        return self._sequence

    @property
    def slot_count(self) -> int:
        return _SHARED_VIDEO_SLOT_COUNT

    def descriptor(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "maximum_frame_bytes": self.maximum_frame_bytes,
            "slot_count": self.slot_count,
        }

    def publish_rgb(
        self,
        rgb: np.ndarray,
        *,
        source_frame_index: int,
        source_media_time_s: Optional[float] = None,
        main_display_flip_perf_s: Optional[float] = None,
        trial_num: Optional[int] = None,
    ) -> int:
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Shared video frames must be HxWx3 uint8 RGB")
        if not rgb.flags.c_contiguous:
            raise ValueError("Shared video RGB frames must be contiguous")
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        frame_bytes = width * height * 3
        if width <= 0 or height <= 0 or frame_bytes > self.maximum_frame_bytes:
            raise ValueError(
                f"RGB24 frame {width}x{height} does not fit shared capacity "
                f"{self.maximum_frame_bytes} bytes"
            )

        next_sequence = self._sequence + 1
        slot_index = next_sequence % _SHARED_VIDEO_SLOT_COUNT
        slot_offset = _HEADER_SIZE + (slot_index * self.maximum_frame_bytes)
        # Invalidate the slot before touching its pixels. A reader verifies this
        # per-slot sequence both before and after its copy, so a writer can never
        # make a partially overwritten frame look committed.
        _SEQUENCE.pack_into(
            self._shm.buf,
            _slot_metadata_offset(slot_index),
            0,
        )
        target = np.ndarray(
            (height, width, 3),
            dtype=np.uint8,
            buffer=self._shm.buf,
            offset=slot_offset,
        )
        np.copyto(target, rgb, casting="no")

        media_time = (
            float(source_media_time_s)
            if source_media_time_s is not None
            else math.nan
        )
        main_flip_time = (
            float(main_display_flip_perf_s)
            if main_display_flip_perf_s is not None
            else math.nan
        )
        stored_trial_num = int(trial_num) if trial_num is not None else -1

        # Metadata belongs to the same ring slot as its pixels. The per-slot
        # sequence rejects stale slots; the global sequence below is committed
        # only after both pixels and metadata are complete.
        _SLOT_METADATA.pack_into(
            self._shm.buf,
            _slot_metadata_offset(slot_index),
            next_sequence,
            int(source_frame_index),
            width,
            height,
            frame_bytes,
            media_time,
            main_flip_time,
            stored_trial_num,
        )
        _SEQUENCE.pack_into(self._shm.buf, 0, next_sequence)
        self._sequence = next_sequence
        return next_sequence

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._shm.close()
        try:
            self._shm.unlink()
        except FileNotFoundError:
            pass


@dataclass(frozen=True)
class SharedVideoFrame:
    sequence: int
    source_frame_index: int
    source_media_time_s: Optional[float]
    main_display_flip_perf_s: Optional[float]
    trial_num: Optional[int]
    width: int
    height: int
    rgb: np.ndarray


class SharedVideoFrameReader:
    """Read the newest complete frame from a :class:`SharedVideoFrameBuffer`."""

    def __init__(
        self,
        name: str,
        maximum_frame_bytes: int,
        *,
        slot_count: int = _SHARED_VIDEO_SLOT_COUNT,
    ):
        self.name = str(name)
        self.maximum_frame_bytes = int(maximum_frame_bytes)
        self.slot_count = int(slot_count)
        if self.slot_count != _SHARED_VIDEO_SLOT_COUNT:
            raise ValueError(
                f"Unsupported shared video slot_count={self.slot_count}; "
                f"expected {_SHARED_VIDEO_SLOT_COUNT}"
            )
        self._shm = shared_memory.SharedMemory(name=self.name, create=False)
        self._local = np.empty((self.maximum_frame_bytes,), dtype=np.uint8)
        self._closed = False

    def read_latest(
        self,
        last_sequence: int,
        *,
        minimum_sequence: int = 1,
    ) -> Optional[SharedVideoFrame]:
        sequence_before = _SEQUENCE.unpack_from(self._shm.buf, 0)[0]
        if sequence_before <= int(last_sequence) or sequence_before < int(minimum_sequence):
            return None
        slot_index = sequence_before % self.slot_count
        (
            slot_sequence,
            source_frame_index,
            width,
            height,
            frame_bytes,
            source_media_time_s,
            main_display_flip_perf_s,
            trial_num,
        ) = _SLOT_METADATA.unpack_from(
            self._shm.buf,
            _slot_metadata_offset(slot_index),
        )
        if (
            slot_sequence != sequence_before
            or width <= 0
            or height <= 0
            or frame_bytes != width * height * 3
            or frame_bytes > self.maximum_frame_bytes
        ):
            return None

        slot_offset = _HEADER_SIZE + (slot_index * self.maximum_frame_bytes)
        source = np.ndarray(
            (frame_bytes,),
            dtype=np.uint8,
            buffer=self._shm.buf,
            offset=slot_offset,
        )
        np.copyto(self._local[:frame_bytes], source, casting="no")
        sequence_after = _SEQUENCE.unpack_from(self._shm.buf, 0)[0]
        slot_sequence_after = _SEQUENCE.unpack_from(
            self._shm.buf,
            _slot_metadata_offset(slot_index),
        )[0]
        if (
            sequence_after != sequence_before
            or slot_sequence_after != sequence_before
        ):
            return None

        rgb = self._local[:frame_bytes].reshape((height, width, 3))
        return SharedVideoFrame(
            sequence=int(sequence_before),
            source_frame_index=int(source_frame_index),
            source_media_time_s=(
                float(source_media_time_s)
                if math.isfinite(source_media_time_s)
                else None
            ),
            main_display_flip_perf_s=(
                float(main_display_flip_perf_s)
                if math.isfinite(main_display_flip_perf_s)
                else None
            ),
            trial_num=(int(trial_num) if int(trial_num) >= 0 else None),
            width=int(width),
            height=int(height),
            rgb=rgb,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._shm.close()


def center_crop_bounds(
    content_size: Sequence[int],
    target_size: Sequence[int],
    *,
    alignment: int = 1,
) -> tuple[int, int, int, int]:
    """Return ``left, top, right, bottom`` for an aspect-cover center crop."""
    content_w, content_h = int(content_size[0]), int(content_size[1])
    target_w, target_h = int(target_size[0]), int(target_size[1])
    if min(content_w, content_h, target_w, target_h) <= 0:
        raise ValueError("content and target sizes must be positive")
    alignment = int(alignment)
    if alignment <= 0:
        raise ValueError("crop alignment must be positive")

    content_aspect = content_w / content_h
    target_aspect = target_w / target_h
    if content_aspect > target_aspect:
        crop_h = content_h
        crop_w = max(1, min(content_w, int(round(crop_h * target_aspect))))
    else:
        crop_w = content_w
        crop_h = max(1, min(content_h, int(round(crop_w / target_aspect))))
    if alignment > 1:
        crop_w = max(alignment, crop_w - (crop_w % alignment))
        crop_h = max(alignment, crop_h - (crop_h % alignment))
        crop_w = min(crop_w, content_w - (content_w % alignment))
        crop_h = min(crop_h, content_h - (content_h % alignment))
    left = (content_w - crop_w) // 2
    top = (content_h - crop_h) // 2
    if alignment > 1:
        left -= left % alignment
        top -= top % alignment
    return left, top, left + crop_w, top + crop_h


def make_rgb_video_stim(
    win, frame_size, *, size=None, rotation=0.0, visual_module=None,
):
    """Allocate one RGB texture for repeated uploads in either display."""
    from PIL import Image
    from .image_stim import make_image_stim
    if visual_module is None:
        from psychopy import visual as visual_module
    return make_image_stim(
        win, visual_module=visual_module,
        image=Image.new("RGB", tuple(frame_size), (0, 0, 0)), units="pix",
        size=frame_size if size is None else size, pos=(0.0, 0.0), ori=rotation,
        interpolate=True, flipVert=True, autoLog=False,
    )


def upload_rgb_texture(stim: Any, rgb: np.ndarray) -> None:
    """Upload packed RGB24 with explicit client-memory unpack state.

    OpenGL pixel-unpack settings and PBO bindings are context-global state. A
    stale PsychoPy/pyglet binding would reinterpret the NumPy pointer as a PBO
    byte offset or apply a previous row stride, producing partial/shifted frames
    while leaving timing apparently correct.
    """
    import ctypes

    from pyglet import gl as GL

    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Video texture data must be HxWx3 uint8 RGB")
    if not rgb.flags.c_contiguous:
        raise ValueError("Video texture data must be contiguous")
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    pixel_pointer = rgb.ctypes.data_as(ctypes.POINTER(GL.GLubyte))
    # Discard pre-existing errors so the check below is attributable to this
    # upload. Bound the loop in case a broken context repeats one error.
    for _ in range(16):
        if int(GL.glGetError()) == int(GL.GL_NO_ERROR):
            break
    if hasattr(GL, "GL_PIXEL_UNPACK_BUFFER") and hasattr(GL, "glBindBuffer"):
        GL.glBindBuffer(GL.GL_PIXEL_UNPACK_BUFFER, 0)
    unpack_defaults = (
        ("GL_UNPACK_ALIGNMENT", 1),
        ("GL_UNPACK_ROW_LENGTH", 0),
        ("GL_UNPACK_SKIP_ROWS", 0),
        ("GL_UNPACK_SKIP_PIXELS", 0),
        ("GL_UNPACK_IMAGE_HEIGHT", 0),
        ("GL_UNPACK_SKIP_IMAGES", 0),
        ("GL_UNPACK_SWAP_BYTES", 0),
        ("GL_UNPACK_LSB_FIRST", 0),
    )
    for constant_name, value in unpack_defaults:
        if hasattr(GL, constant_name):
            GL.glPixelStorei(getattr(GL, constant_name), value)
    GL.glActiveTexture(GL.GL_TEXTURE0)
    GL.glBindTexture(GL.GL_TEXTURE_2D, stim._texID)
    GL.glTexSubImage2D(
        GL.GL_TEXTURE_2D,
        0,
        0,
        0,
        width,
        height,
        GL.GL_RGB,
        GL.GL_UNSIGNED_BYTE,
        pixel_pointer,
    )
    upload_error = int(GL.glGetError())
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    if upload_error != int(GL.GL_NO_ERROR):
        raise RuntimeError(
            f"OpenGL RGB texture upload failed with error 0x{upload_error:04x}"
        )
