"""Acquire fixation histories off the presentation thread for option-dot gates."""

from dataclasses import replace
import math
import threading

from .eye_tracking import FixationWindow, fraction_to_pixels
from .automatic_recalibration import OffsetRecalibration


# A busy acquisition thread has not reported a fixation loss. Consumers must
# preserve their previous state for this result, but still service deadlines.
FIXATION_UNAVAILABLE = object()
# A tolerated blink preserves an acquired fixation, but cannot authorize a
# new stimulus or reward until a fresh in-window sample arrives.
FIXATION_BLINK = object()
FIXATION_ACCEPT_FRACTION = 1.0 - 1e-6
FIXATION_RADIUS_EPSILON_PX = 1e-9
# More than a second of alternating blink/valid observations at 50 Hz.
_BLINK_HISTORY_SIZE = 32


def _positive_setting(value, name):
    try:
        if isinstance(value, bool):
            raise ValueError
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be positive and finite") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def validate_dot_fixation_config(
    wait_for_saccade_on_dot, *, isi, eye_tracking_enabled,
    fixation_criteria_s, fixation_window_radius, saccade_wait_timeout_s,
    require_saccade_to_all_options=True, sequential=True, interval_field="isi",
):
    """Reject an enabled gate without visible dots, tracking, or valid limits."""
    if not isinstance(wait_for_saccade_on_dot, bool):
        raise ValueError("wait_for_saccade_on_dot must be true or false")
    if not isinstance(require_saccade_to_all_options, bool):
        raise ValueError("require_saccade_to_all_options must be true or false")
    if not wait_for_saccade_on_dot:
        return
    if not eye_tracking_enabled:
        raise ValueError("wait_for_saccade_on_dot requires eye_tracking.enabled=true")
    _positive_setting(isi, f"{interval_field} when wait_for_saccade_on_dot=true")
    _positive_setting(fixation_criteria_s, "fixation_criteria_s")
    _positive_setting(fixation_window_radius, "fixation_window_radius")
    if saccade_wait_timeout_s is not None:
        _positive_setting(saccade_wait_timeout_s, "saccade_wait_timeout_s")
    elif sequential and not require_saccade_to_all_options:
        raise ValueError("saccade_wait_timeout_s must be finite when require_saccade_to_all_options=false")


class DotFixationGate:
    """Require a complete continuous fixation on one displayed dot.

    Targets, gaze, screen size and radius use participant-view pixels. UART
    acquisition calls ``observe``, which maps camera samples into this space.
    The presentation thread reads ``status`` without waiting for the worker.
    An optional blink allowance preserves an already acquired sustained
    fixation; acquisition still requires a complete valid dwell.
    """

    def __init__(self, settings, *, fixation_criteria_s, fixation_window_radius,
                 sustained=False, blink_tolerance_s=0, allow_blink_prefix=False):
        self.fixation_criteria_s = _positive_setting(fixation_criteria_s, "fixation_criteria_s")
        self.fixation_window_radius = _positive_setting(fixation_window_radius, "fixation_window_radius")
        try:
            if isinstance(blink_tolerance_s, bool):
                raise ValueError
            self.blink_tolerance_s = float(blink_tolerance_s)
        except (TypeError, ValueError):
            raise ValueError("blink_tolerance_s must be non-negative and finite") from None
        if not math.isfinite(self.blink_tolerance_s) or self.blink_tolerance_s < 0:
            raise ValueError("blink_tolerance_s must be non-negative and finite")
        self._calibration = replace(settings.calibration)
        self._max_gap_s = settings.uart.max_sample_age_s
        self._blink_prefix_grace_s = min(self.blink_tolerance_s, self._max_gap_s) if allow_blink_prefix else 0
        self.recalibration = OffsetRecalibration(settings.calibration, max_gap_s=self._max_gap_s)
        self._automatic_recalibration = settings.automatic_recalibration
        self._recalibrated_targets = set()
        self._lock = threading.Lock()
        self._targets = ()
        self._windows = ()
        self._screen_size = (1, 1)
        self._onset_perf_s = math.inf
        self._first_entry_perf_s = None
        self._last_accepted_sample_s = None
        self._last_state = None
        self._sustained = sustained
        self._confirmed_windows = set()
        self._accepted_index = None
        self._break_latched = False
        self._blink_started_s = None
        self._pending_blink_s = None
        self._blink_periods = ()
        self.last_sample_perf_s = None
        self.break_perf_s = None

    def start(self, positions, *, screen_size, onset_perf_s):
        """Begin fresh histories at the actual dot flip, excluding older frames."""
        if not math.isfinite(onset_perf_s):
            raise ValueError("onset_perf_s must be finite")
        targets = tuple(tuple(map(float, pos)) for pos in positions)
        windows = tuple(
            # History resets on every miss below. Allow only rounding error
            # in the fraction: subtracting large perf-counter times can make
            # a completely fixated interval fractionally smaller than 1.0.
            FixationWindow(self.fixation_criteria_s, FIXATION_ACCEPT_FRACTION, max_gap_s=self._max_gap_s)
            for _ in targets
        )
        with self._lock:
            self._screen_size = screen_size
            self._targets = targets
            self._windows = windows
            self._onset_perf_s = onset_perf_s
            self._first_entry_perf_s = None
            self._last_accepted_sample_s = None
            self._last_state = None
            self._confirmed_windows.clear()
            self._accepted_index = None
            self._break_latched = False
            self._blink_started_s = None
            self._pending_blink_s = None
            self._blink_periods = ()
            self.last_sample_perf_s = None
            self.break_perf_s = None
            self._recalibrated_targets.clear()
            self.recalibration.reset_history()

    def observe(self, state):
        """Consume each camera observation through the shared fixation detector."""
        with self._lock:
            if not self._windows or state.timestamp_perf_s < self._onset_perf_s:
                return
            previous = self._last_state
            self._last_state = state
            # Publish immutable snapshots only on blink transitions. Keep
            # earlier intervals when a second blink starts just after offset.
            periods = self._blink_periods
            if periods and periods[-1][1] is None:
                if state.valid:
                    self._blink_periods = periods[:-1] + ((periods[-1][0], state.timestamp_perf_s),)
            elif not state.valid and state.rejection_reason == "blink":
                self._blink_periods = (periods + ((state.timestamp_perf_s, None),))[-_BLINK_HISTORY_SIZE:]
            if self._automatic_recalibration:
                self.recalibration.observe(state)
            self._calibration = self.recalibration.calibration
            position = (
                fraction_to_pixels(
                    self._calibration.map_position(*state.smoothed_position), self._screen_size,
                )
                if state.valid else None
            )
            if self._sustained:
                same_sample = previous is not None and (
                    state.session_id, state.frame_sequence, state.camera_time_ns,
                ) == (previous.session_id, previous.frame_sequence, previous.camera_time_ns)
                continuous = previous is not None and state.session_id == previous.session_id and (
                    state.timestamp_perf_s == previous.timestamp_perf_s if same_sample else
                    0 < state.timestamp_perf_s - previous.timestamp_perf_s <= self._max_gap_s
                )
                if not continuous:
                    self._confirmed_windows.clear()
            if self._sustained and self._accepted_index is not None:
                # Dwell is required only to acquire fixation. Camera samples
                # arrive behind the presentation clock: rechecking a rolling
                # dwell at their earlier timestamps can falsely revoke an
                # acceptance even though every sample remains on target.
                in_window = position is not None and math.dist(
                    position, self._targets[self._accepted_index - 1],
                ) <= self.fixation_window_radius + FIXATION_RADIUS_EPSILON_PX
                blink = (not state.valid and state.rejection_reason == "blink"
                         and self.blink_tolerance_s > 0)
                pending = self._pending_blink_s
                if pending is not None:
                    if continuous and same_sample and state.rejection_reason == "lost":
                        return
                    if (not self._break_latched and continuous and blink
                            and state.timestamp_perf_s <= pending + self._blink_prefix_grace_s):
                        # The tracker confirmed a second nondetection. Its
                        # blink started with the preceding unmarked frame.
                        self._blink_started_s = pending
                        self._blink_periods = self._blink_periods[:-1] + ((pending, None),)
                        self._pending_blink_s = None
                    else:
                        self._break_latched = True
                        self.break_perf_s = pending
                        self._pending_blink_s = None
                        self.last_sample_perf_s = state.timestamp_perf_s
                        return
                elif (
                    self._blink_prefix_grace_s and not self._break_latched and self._blink_started_s is None
                    and continuous and not same_sample and state.camera_time_ns > 0
                    and not state.valid and state.rejection_reason == "lost"
                ):
                    # One fresh raw pupil nondetection can precede BLINK.
                    # It cannot authorize a new image or reward in the meantime.
                    self._pending_blink_s = state.timestamp_perf_s
                    self.last_sample_perf_s = state.timestamp_perf_s
                    return
                if blink and self._blink_started_s is None:
                    self._blink_started_s = state.timestamp_perf_s
                # The first blink anchors one deadline. Later blink frames,
                # or a late return before the next poll, cannot extend it.
                within_blink_limit = (
                    self._blink_started_s is None
                    or state.timestamp_perf_s <= self._blink_started_s + self.blink_tolerance_s
                )
                if not (continuous and within_blink_limit and (in_window or blink)) and not self._break_latched:
                    self.break_perf_s = (state.timestamp_perf_s if within_blink_limit else
                                         self._blink_started_s + self.blink_tolerance_s)
                    self._break_latched = True
                if in_window:
                    self._blink_started_s = None
                self.last_sample_perf_s = state.timestamp_perf_s
                return
            for target, window in zip(self._targets, self._windows):
                in_window = position is not None and math.dist(
                    position, target,
                ) <= self.fixation_window_radius + FIXATION_RADIUS_EPSILON_PX
                if in_window:
                    if self._first_entry_perf_s is None:
                        self._first_entry_perf_s = state.timestamp_perf_s
                    # Require two distinct observations for sustained gaze.
                    # A short dwell can prune the first sample on update.
                    if self._sustained and continuous and not same_sample and window.history:
                        self._confirmed_windows.add(window)
                    window.update(state, True)
                else:
                    self._confirmed_windows.discard(window)
                    window.clear()
            self.last_sample_perf_s = state.timestamp_perf_s

    def blink_overlaps(self, start_s, end_s):
        """Check [start_s, end_s) against recent blinks, without waiting on acquisition.

        A blink lasts through its first valid return. Preserve history through
        stop() so the last exposure can still be classified before next start().
        """
        return any(
            onset < end_s and (recovery is None or recovery > start_s)
            for onset, recovery in self._blink_periods
        )

    def exposure_loss(self, start_s, end_s):
        """Read blink evidence, including a pupil loss awaiting confirmation."""
        # Confirmation publishes the backdated blink before clearing pending.
        pending = self._pending_blink_s
        if self.blink_overlaps(start_s, end_s):
            return "blink"
        if pending is not None and pending < end_s:
            return "unconfirmed_loss"
        return None

    def try_set_window_radius(self, radius, *, now_s):
        """Apply a live radius without waiting for eye acquisition.

        Pending acquisition needs a fresh dwell. An accepted fixation continues
        if the latest fresh gaze is inside the new radius; otherwise it breaks
        at the edit time. A radius edit never clears an already latched loss.
        """
        radius = _positive_setting(radius, "fixation_window_radius")
        if not math.isfinite(now_s):
            raise ValueError("now_s must be finite")
        if not self._lock.acquire(blocking=False):
            return None
        try:
            if radius == self.fixation_window_radius:
                return False
            # Re-evaluate a radius edit on fresh gaze after a tolerated blink.
            if (self._blink_started_s is not None or self._pending_blink_s is not None) and not self._break_latched:
                return None
            self.fixation_window_radius = radius
            if not (self._sustained and self._accepted_index is not None):
                self._onset_perf_s = max(self._onset_perf_s, now_s)
            for index, window in enumerate(self._windows, start=1):
                if self._sustained and index == self._accepted_index:
                    state = self._last_state
                    position = (
                        fraction_to_pixels(self._calibration.map_position(*state.smoothed_position), self._screen_size)
                        if state is not None and state.valid else None
                    )
                    inside = (position is not None and 0 <= now_s - state.timestamp_perf_s <= self._max_gap_s
                              and math.dist(position, self._targets[index - 1]) <= radius + FIXATION_RADIUS_EPSILON_PX)
                    if not inside and not self._break_latched:
                        self.break_perf_s = now_s
                        self._break_latched = True
                else:
                    self._confirmed_windows.discard(window)
                    window.clear()
            if self._accepted_index is None:
                self._first_entry_perf_s = None
                self._last_accepted_sample_s = None
            self.recalibration.reset_history()
            return True
        finally:
            self._lock.release()

    def reached_dot_before(self, deadline_perf_s):
        """Read the first valid gaze arrival since dot onset, independently of dwell.

        Acquisition publishes this immutable timestamp once per start; reading
        it needs no lock and cannot stall presentation or miss a brief saccade.
        """
        first_entry = self._first_entry_perf_s
        return first_entry is not None and first_entry <= deadline_perf_s

    def status(self, *, now_s):
        """Return an index, None for loss/expiry, or a blink/unavailable sentinel.

        Lock contention cannot invalidate a fresh acceptance. Its freshness
        budget remains anchored to the camera sample that supported the last
        successful read, never to a retry or a newer, unexamined observation.
        Even persistent contention therefore cannot keep stale fixation alive.
        """
        if self._break_latched:
            return None
        if not self._lock.acquire(blocking=False):
            pending = self._pending_blink_s
            if pending is not None:
                return FIXATION_BLINK if now_s <= pending + self._blink_prefix_grace_s else None
            blink_start = self._blink_started_s
            if blink_start is not None and now_s > blink_start + self.blink_tolerance_s:
                return None
            sample_s = self._last_accepted_sample_s
            if sample_s is not None and not 0 <= now_s - sample_s <= self._max_gap_s:
                return None
            return FIXATION_UNAVAILABLE
        try:
            if self._break_latched:
                return None
            pending = self._pending_blink_s
            if pending is not None:
                if now_s <= pending + self._blink_prefix_grace_s:
                    return FIXATION_BLINK
                self.break_perf_s = pending
                self._break_latched = True
                return None
            if self._sustained and self._accepted_index is not None:
                sample_s = self._last_state.timestamp_perf_s
                if (self._blink_started_s is not None
                        and now_s > self._blink_started_s + self.blink_tolerance_s):
                    self.break_perf_s = self._blink_started_s + self.blink_tolerance_s
                    self._break_latched = True
                    return None
                if (sample_s > now_s and self._last_accepted_sample_s is not None
                        and 0 <= now_s - self._last_accepted_sample_s <= self._max_gap_s):
                    # Acquisition may publish just after the caller reads its
                    # clock. Retry without a reward instead of latching a loss.
                    return FIXATION_UNAVAILABLE
                if 0 <= now_s - sample_s <= self._max_gap_s:
                    self._last_accepted_sample_s = sample_s
                    if self._blink_started_s is not None:
                        return FIXATION_BLINK
                    return self._accepted_index
                self.break_perf_s = now_s
                self._break_latched = True
                return None
            for index, window in enumerate(self._windows, start=1):
                if window.accepts(now_s=now_s):
                    if self._sustained and window not in self._confirmed_windows:
                        continue
                    self._accepted_index = index
                    self._last_accepted_sample_s = window.history[-1][0]
                    if self._automatic_recalibration and index not in self._recalibrated_targets:
                        # Only the first acceptance precedes this dot's reveal.
                        # Polls and later refixations must not keep nudging it.
                        self._recalibrated_targets.add(index)
                        self.recalibration.accept(
                            self._targets[index - 1], now_s=now_s,
                            screen_size=self._screen_size,
                            fixation_start_s=window.history[0][0],
                        )
                    return index
            self._last_accepted_sample_s = None
            return None
        finally:
            self._lock.release()

    def stop(self, *, blocking=True):
        """Stop collecting; an urgent display interruption may skip a busy lock.

        Even when a nonblocking stop cannot clear history, the next ``start``
        always resets it at the actual cue flip before accepting gaze again.
        """
        if not self._lock.acquire(blocking=blocking):
            return False
        try:
            self._targets = ()
            self._windows = ()
            self._onset_perf_s = math.inf
            self._first_entry_perf_s = None
            self._last_accepted_sample_s = None
            self._accepted_index = None
            self._last_state = None
            self._confirmed_windows.clear()
            self._break_latched = False
            self._blink_started_s = None
            self._pending_blink_s = None
            self.break_perf_s = None
            self.recalibration.reset_history()
        finally:
            self._lock.release()
