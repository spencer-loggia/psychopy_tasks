"""Named, fixed-start reference clips for play_video."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
from operator import itemgetter
from pathlib import Path
import random

from bin.reference_order import (
    ReferenceOrder, finish_order, plan_order, reference_probability, select_history,
)


STATE_KEY = "video_reference"
EXPOSURE_PREFIX = "reference_clip "
_identity = itemgetter("clip_name", "video_name", "start_time")


def _clip_rows(clips, files):
    if not isinstance(files, Mapping):
        raise ValueError("Reference clips require video_files to map video names to paths")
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
        if not isinstance(files[video], (str, Path)) or not str(files[video]).strip():
            raise ValueError(f"video_files[{video!r}] must be a non-empty path")
        if type(start) not in (int, float) or not math.isfinite(start) or start < 0:
            raise ValueError(f"Reference clip {name!r} requires a finite non-negative start time in seconds")
        names.add(name)
        rows.append(dict(clip_name=name, video_name=video, start_time=float(start)))
    return rows


def plan_references(config, state, working_dir: Path, *, block_num=1):
    """Use the configured probability even when the optional enabled flag is absent."""
    reference = config.get("reference")
    probability = reference_probability(reference, default_enabled=bool(reference))
    if not probability:
        return None
    files = config["video_files"]
    rows = _clip_rows(reference.get("clips"), files)
    sources = {r["video_name"]: str(working_dir / Path(files[r["video_name"]]).expanduser()) for r in rows}
    definition = dict(clips=rows, sources=sources, duration=float(config["clip_duration_seconds"]),
                      frame_rate=float(config.get("frame_rate", 30)))
    definition_id = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()
    progress = select_history(state, STATE_KEY, definition_id)
    saved = config.get("reference_info") if state is None else None
    if saved and saved.get("definition_id") != definition_id:
        saved = None
    info = plan_order(rows, progress, identity=_identity, seed=config.get("seed"),
                      block_num=block_num, saved=saved)
    info.update(definition_id=definition_id, ref_prob=probability,
                block_num=saved["block_num"] if saved else block_num)
    if state is not None:
        progress.setdefault("history", [])
        state[STATE_KEY] = progress
    return info


def finish_references(progress, info, message_log):
    receipts = finish_order(progress, info, message_log, identity=_identity, prefix=EXPOSURE_PREFIX)
    progress["history"].extend(dict(row, block_num=info["block_num"]) for row in receipts)


class VideoReferenceSchedule:
    """Choose independently at each clip boundary and commit after playback."""

    def __init__(self, info):
        self.order = ReferenceOrder(info, _identity)
        self.rng = random.Random(f"video-reference:{self.order.seed}")
        self.probability = info["ref_prob"]
        self.shown = 0

    def choose(self):
        return self.order.current if self.rng.random() < self.probability else None

    def record_reveal(self, *, trial_num, onset_ns, selected_clip, message_logger):
        receipt = dict(self.order.current, ref_index=self.shown, trial_num=trial_num,
                       clip_start_s=selected_clip.start_s, duration_s=selected_clip.duration_s)
        message_logger.log("INFO", EXPOSURE_PREFIX + json.dumps(receipt), timestamp_perf_ns=onset_ns)
        self.shown += 1
        self.order.advance()
