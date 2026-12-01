"""Accepted-fixation offset corrections and operator-requested recentering."""

from collections import deque
from copy import copy
import math
import time

from .eye_tracking import pixels_to_fraction


class OffsetRecalibration:
    LOOKBACK_S = 0.050
    ADJUSTMENT_FRACTION = 0.05

    def __init__(self, calibration, *, max_gap_s):
        # Publish a new complete calibration per correction. Readers can keep
        # using the previous snapshot without locks or mixed x/y offsets.
        self.calibration = copy(calibration)
        self.max_gap_s = max_gap_s
        self.update_count = 0
        self.manual_update_count = 0
        self.reset_history()

    def reset_history(self):
        self._history = deque(maxlen=256)
        self._last_key = None

    def observe(self, state):
        if not state.valid or not all(math.isfinite(v) for v in (
            state.timestamp_perf_s, *state.smoothed_position,
        )):
            self.reset_history()
            return
        key = (state.session_id, state.frame_sequence, state.camera_time_ns)
        if key == self._last_key:
            return
        if self._history and (
            state.session_id != self._history[-1].session_id
            or not 0 < state.timestamp_perf_s - self._history[-1].timestamp_perf_s <= self.max_gap_s
        ):
            self.reset_history()
        self._last_key = key
        self._history.append(state)
        cutoff = state.timestamp_perf_s - self.LOOKBACK_S - self.max_gap_s
        while len(self._history) > 1 and self._history[1].timestamp_perf_s <= cutoff:
            self._history.popleft()

    def accept(self, target, *, screen_size, now_s, fixation_start_s):
        """Use the sample holding at acceptance minus 50 ms, if trustworthy.

        The gate supplies a participant-pixel target while holding its history
        lock. Only calibration math uses screen fractions. Short fixations,
        gaps and invalid samples cannot seed a correction.
        """
        reference_s = now_s - self.LOOKBACK_S
        sample = next((state for state in reversed(self._history)
                       if state.timestamp_perf_s <= reference_s + 1e-9), None)
        if sample is None or not (
            fixation_start_s <= sample.timestamp_perf_s
            and -1e-9 <= reference_s - sample.timestamp_perf_s <= self.max_gap_s
            and 0 <= now_s - self._history[-1].timestamp_perf_s <= self.max_gap_s
        ):
            return False
        return self._adjust(sample, target, screen_size, self.ADJUSTMENT_FRACTION)

    def recenter(self, state, target, *, screen_size, now_s, onset_s):
        """Align the latest valid gaze to a visible target on an operator request."""
        if not state.valid or not all(math.isfinite(v) for v in (
            state.timestamp_perf_s, *state.smoothed_position,
        )) or not (onset_s <= state.timestamp_perf_s <= now_s
                   and now_s - state.timestamp_perf_s <= self.max_gap_s):
            return False
        if not self._adjust(state, target, screen_size, 1.0):
            return False
        self.manual_update_count += 1
        return True

    def _adjust(self, sample, target, screen_size, fraction):
        calibration = copy(self.calibration)
        target = pixels_to_fraction(target, screen_size)
        position = calibration.map_position(*sample.smoothed_position)
        offsets = (
            calibration.x_offset + fraction * (target[0] - position[0]),
            calibration.y_offset + fraction * (target[1] - position[1]),
        )
        if not all(math.isfinite(value) for value in offsets):
            return False
        calibration.x_offset, calibration.y_offset = offsets
        self.calibration = calibration
        self.update_count += 1
        return True


def set_recalibration_targets(win, positions, *, onset_s=None):
    """Publish subject-view targets only after their scene actually flips."""
    targets = set(tuple(position) for position in positions)
    win._neuro_recalibration_target = (
        (targets.pop(), time.perf_counter() if onset_s is None else onset_s)
        if len(targets) == 1 else None
    )


def poll_manual_recalibration(win, session, *, event, preview=None, message_logger=None):
    """Consume C on either display; never defer a request to a later scene."""
    requested_s = time.perf_counter() if "c" in event.getKeys(keyList=["c"]) else None
    if preview is not None:
        preview_s = preview.consume_manual_recalibration_request()
        if requested_s is None:
            requested_s = preview_s
    target = getattr(win, "_neuro_recalibration_target", None)
    if requested_s is None or session is None or target is None or session.recalibration is None:
        return False
    position, onset_s = target
    if requested_s < onset_s or session._screen_geometry is None:
        return False
    from .screen import oriented_size

    native_size, rotation = session._screen_geometry
    changed = session.recalibration.recenter(
        session.get_state(), position, screen_size=oriented_size(native_size, rotation),
        now_s=time.perf_counter(), onset_s=onset_s,
    )
    if changed and message_logger is not None:
        calibration = session.calibration
        message_logger.log("INFO", f"manual_recalibration target_px={position} "
                           f"x_offset={calibration.x_offset} y_offset={calibration.y_offset}")
    return changed
