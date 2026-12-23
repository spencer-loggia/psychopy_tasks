"""Named, fixed-start reference clips for play_video."""
from __future__ import annotations

from collections.abc import Mapping
import csv
from fractions import Fraction
import hashlib
import json
import math
from operator import itemgetter
from pathlib import Path

from bin.reference_order import (
    ReferenceOrder, finish_order, plan_order, reference_probability, select_history,
)
from bin.video_playback import parse_video_frame_rate, parse_video_source


STATE_KEY = "video_reference"
EXPOSURE_PREFIX = "reference_clip "
ORDINARY_ONSET_PREFIX = "ordinary_video_clip "
_identity = itemgetter("clip_name", "video_name", "start_time")


def _clip_rows(clips, files):
    if not isinstance(files, Mapping):
        raise ValueError("Reference clips require video_files to map video names to sources")
    if not isinstance(clips, list) or not clips:
        raise ValueError("reference.clips must be a non-empty list")
    names = set()
    rows = []
    for index, clip in enumerate(clips):
        if not isinstance(clip, (list, tuple)) or len(clip) != 3:
            raise ValueError(f"reference.clips[{index}] must be [CLIP_NAME, VIDEO_NAME, START_TIME]")
        name, video, start = clip
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError(f"reference.clips[{index}] requires a unique non-empty clip name")
        if not isinstance(video, str) or not video.strip() or video not in files:
            raise ValueError(f"Unknown video_files name {video!r} for reference clip {name!r}")
        if type(start) not in (int, float) or not math.isfinite(start) or start < 0:
            raise ValueError(f"Reference clip {name!r} requires a finite non-negative start time in seconds")
        names.add(name)
        rows.append(dict(clip_name=name, video_name=video, start_time=float(start)))
    return rows


def _reference_interval(reference):
    if reference is None:
        return None
    if not isinstance(reference, dict):
        raise ValueError("reference must be an object")
    enabled = reference.get("enabled", bool(reference))
    if not isinstance(enabled, bool):
        raise ValueError("reference.enabled must be a boolean")
    if not enabled:
        return None
    if "ref_every" not in reference and "ref_prob" in reference:
        probability = reference_probability(reference, default_enabled=True)
        return round(1 / Fraction(str(probability))) if probability else None
    interval = reference.get("ref_every")
    if type(interval) is not int or interval < 1:
        raise ValueError("reference.ref_every must be a positive integer")
    return interval


def plan_references(config, state, working_dir: Path, *, block_num=1):
    reference = config.get("reference")
    interval = _reference_interval(reference)
    if interval is None:
        return None
    files = config["video_files"]
    rows = _clip_rows(reference.get("clips"), files)
    sources = {}
    for name in dict.fromkeys(row["video_name"] for row in rows):
        source = parse_video_source(files[name], field=f"video_files[{name!r}]")
        sources[name] = str(working_dir / source.path)
    definition = dict(clips=rows, sources=sources, duration=float(config["clip_duration_seconds"]),
                      frame_rate=parse_video_frame_rate(config.get("frame_rate", 30)))
    definition_id = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()
    progress = select_history(state, STATE_KEY, definition_id)
    saved = config.get("reference_info") if state is None else None
    if saved and saved.get("definition_id") != definition_id:
        saved = None
    info = plan_order(rows, progress, identity=_identity, seed=config.get("seed"),
                      block_num=block_num, saved=saved)
    start_clip_count = saved.get("start_clip_count", 0) if saved else progress.get("clips_shown", 0)
    info.update(definition_id=definition_id, ref_every=interval, start_clip_count=start_clip_count,
                block_num=saved["block_num"] if saved else block_num)
    if state is not None:
        progress.setdefault("history", [])
        state[STATE_KEY] = progress
    return info


def finish_references(progress, info, message_log):
    receipts = finish_order(progress, info, message_log, identity=_identity, prefix=EXPOSURE_PREFIX)
    progress["history"].extend(dict(row, block_num=info["block_num"]) for row in receipts)
    ordinary_shown = 0
    if message_log.exists():
        with message_log.open(encoding="utf-8", newline="") as stream:
            ordinary_shown = sum(
                row["message"].startswith(ORDINARY_ONSET_PREFIX)
                for row in csv.DictReader(stream, delimiter="\t")
            )
    info["num_clips_shown"] = len(receipts) + ordinary_shown
    progress["clips_shown"] = info.get("start_clip_count", 0) + info["num_clips_shown"]


class VideoReferenceSchedule:
    """Select a reference at every configured visible clip interval."""

    def __init__(self, info):
        self.order = ReferenceOrder(info, _identity)
        self.interval = info["ref_every"]
        self.clips_shown = info["start_clip_count"]
        self.shown = 0

    def choose(self):
        return self.order.current if (self.clips_shown + 1) % self.interval == 0 else None

    def record_reveal(self, *, trial_num, onset_ns, selected_clip, message_logger):
        reference = self.choose()
        if reference is None:
            message_logger.log("INFO", f"{ORDINARY_ONSET_PREFIX}trial_num={trial_num}", timestamp_perf_ns=onset_ns)
        else:
            receipt = dict(reference, ref_index=self.shown, trial_num=trial_num,
                           clip_start_s=selected_clip.start_s, duration_s=selected_clip.duration_s)
            message_logger.log("INFO", EXPOSURE_PREFIX + json.dumps(receipt), timestamp_perf_ns=onset_ns)
            self.shown += 1
            self.order.advance()
        self.clips_shown += 1
