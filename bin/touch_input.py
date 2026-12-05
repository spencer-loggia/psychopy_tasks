"""Reliable PsychoPy mouse/touch press sampling.

PsychoPy stores both the current button state and a timestamp for the most
recent press since ``Mouse.clickReset()``.  A touchscreen tap can be shorter
than one refresh interval, so both its press and release may be dispatched
together after a blocking ``Window.flip()``.  In that case the current button
state is already up, but the timestamp still records the press.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Optional, Sequence


# Shared AFC presenter constants, also recorded in each active-foraging block.
AFC_INPUT_POLL_INTERVAL_S = 0.002
AFC_TOUCH_ACQUIRE_WINDOW_S = 0.050
# Missing contact gets a little grace. Distant, unaccompanied touches have
# their own shorter check, independent of the hold's dropout tolerance.
AFC_HOLD_MAX_BREAK_S = 0.350
AFC_HOLD_CONFIRMATION_WINDOW_S = 0.100
AFC_HOLD_HITBOX_SCALE = 1.20
AFC_OFF_CUE_MARGIN_PX = 600.0
AFC_OFF_CUE_COINCIDENCE_WINDOW_S = 0.050
AFC_OFF_CUE_RECOVERY_WINDOW_S = 0.250


@dataclass(frozen=True)
class MousePressSample:
    """One sampled pointer position and button state."""

    position: tuple[float, float]
    buttons: tuple[bool, ...]
    press_started: bool
    buffered_press: bool
    observed_perf_ns: int
    timestamp_perf_ns: int
    press_timestamp_valid: bool = False

    @property
    def timestamp_perf_s(self) -> float:
        return self.timestamp_perf_ns / 1_000_000_000

    @property
    def observed_perf_s(self) -> float:
        return self.observed_perf_ns / 1_000_000_000

    @property
    def down(self) -> bool:
        return any(self.buttons)

    @property
    def active(self) -> bool:
        """Whether this sample represents a held or newly buffered press."""
        return self.down or self.press_started

    def contact_time_ns(self, *, max_age_s: float) -> Optional[int]:
        """Return current pressure or a fresh, validated buffered touch time.

        A cursor position alone, a consumed event, or a fallback timestamp is
        not evidence of contact. Buffered positions are only trusted briefly.
        """
        if self.down:
            return self.observed_perf_ns
        if self.press_started and self.press_timestamp_valid:
            age_ns = self.observed_perf_ns - self.timestamp_perf_ns
            if 0 <= age_ns <= round(max_age_s * 1_000_000_000):
                return self.timestamp_perf_ns
        return None


class OffCueTouchGuard:
    """Allow distant touches with a companion or recovery on the cue.

    On-cue contact excuses a distant touch up to 50 ms later (coincidence) or
    250 ms earlier (recovery). Merge these windows, keeping at most eight; a
    steady hold only updates one interval. The presenter supplies the geometry.
    """

    def __init__(self) -> None:
        self._coincidence_ns = round(AFC_OFF_CUE_COINCIDENCE_WINDOW_S * 1_000_000_000)
        self._recovery_ns = round(AFC_OFF_CUE_RECOVERY_WINDOW_S * 1_000_000_000)
        self._on_cue_windows: list[tuple[int, int]] = []
        self._history_floor_ns: Optional[int] = None
        self._pending: Optional[MousePressSample] = None

    @property
    def pending(self) -> bool:
        return self._pending is not None

    @staticmethod
    def touch_time_ns(sample: MousePressSample) -> int:
        return sample.timestamp_perf_ns if sample.press_started else sample.observed_perf_ns

    def _record_on_cue(self, contact_ns: int) -> None:
        start, end = contact_ns - self._recovery_ns, contact_ns + self._coincidence_ns
        if self._on_cue_windows and self._on_cue_windows[-1][0] <= start <= self._on_cue_windows[-1][1]:
            previous_start, previous_end = self._on_cue_windows[-1]
            self._on_cue_windows[-1] = (previous_start, max(previous_end, end))
            return
        # Only a separated contact or a backdated buffered event takes this
        # path. Sorting/merging is bounded to nine intervals, independent of
        # polling rate or trial length.
        merged = []
        for start, end in sorted([*self._on_cue_windows, (start, end)]):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        if len(merged) > 8:
            self._history_floor_ns = max(self._history_floor_ns or merged[-9][1], merged[-9][1])
        self._on_cue_windows = merged[-8:]

    def _has_on_cue_contact(self, touch_ns: int) -> bool:
        # Do not infer an automatic violation from evidence older than the
        # retained history. Such input still cannot qualify the normal hold.
        return ((self._history_floor_ns is not None and touch_ns <= self._history_floor_ns)
                or any(start <= touch_ns <= end for start, end in reversed(self._on_cue_windows)))

    def update(
        self, sample: MousePressSample, *, on_cue: bool, far_from_cue: bool,
        before_perf_ns: Optional[int] = None,
    ) -> Optional[MousePressSample]:
        if on_cue:
            if sample.press_started and sample.press_timestamp_valid:
                self._record_on_cue(sample.timestamp_perf_ns)
            if sample.down:
                self._record_on_cue(sample.observed_perf_ns)
            if self._pending is not None and self._has_on_cue_contact(self.touch_time_ns(self._pending)):
                self._pending = None

        touch_ns = self.touch_time_ns(sample)
        if (sample.active and far_from_cue
                and (before_perf_ns is None or touch_ns < before_perf_ns)
                and not self._has_on_cue_contact(touch_ns)
                and self._pending is None):
            self._pending = sample

        if (self._pending is not None
                and sample.observed_perf_ns > self._pending.observed_perf_ns + self._recovery_ns):
            return self._pending
        return None


@dataclass(frozen=True)
class TouchHoldSample:
    """State of a continuous touch hold after one tracker update."""

    qualified: bool
    released: bool
    missing_since_s: Optional[float]
    missing_since_perf_ns: Optional[int]


class TouchHoldTracker:
    """Track a held touch while tolerating short input-registration gaps.

    ``touch_registered`` means current pressure or a validated buffered touch
    within the required target. Supply ``contact_perf_ns`` only for a buffered
    touch that has already ended. ``press_perf_ns`` can establish when a
    currently-held touch returned if polling was delayed. Tolerated gaps remain
    part of the hold.
    Qualification requires contact evidence spanning the requested duration.
    By default it also requires current contact. A nonzero confirmation window
    allows recent evidence at transitions, without letting a lone tap earn
    hold time just by waiting. Cursor position never refreshes that evidence.
    """

    def __init__(
        self,
        required_hold_s: float,
        *,
        max_break_s: float = 0.100,
        confirmation_window_s: float = 0.0,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        required_hold_s = float(required_hold_s)
        max_break_s = float(max_break_s)
        confirmation_window_s = float(confirmation_window_s)
        if not math.isfinite(required_hold_s) or required_hold_s < 0.0:
            raise ValueError("required_hold_s must be finite and non-negative")
        if not math.isfinite(max_break_s) or max_break_s < 0.0:
            raise ValueError("max_break_s must be finite and non-negative")
        if (not math.isfinite(confirmation_window_s)
                or not 0 <= confirmation_window_s <= max_break_s):
            raise ValueError("confirmation_window_s must be finite and between zero and max_break_s")
        self.required_hold_s = required_hold_s
        self.max_break_s = max_break_s
        self.confirmation_window_s = confirmation_window_s
        self._clock = clock
        self.reset()

    def reset(self) -> None:
        self._started_s: Optional[float] = None
        self._last_contact_s: Optional[float] = None
        self._missing_since_s: Optional[float] = None
        self._missing_since_perf_ns: Optional[int] = None
        self._break_deadline_s: Optional[float] = None
        self._released = False
        self.touch_registered = False

    def start(self, timestamp_s: Optional[float] = None) -> None:
        now = self._resolve_time(timestamp_s)
        self._started_s = now
        self._last_contact_s = None
        self._missing_since_s = None
        self._missing_since_perf_ns = None
        self._break_deadline_s = None
        self._released = False
        self.touch_registered = False

    def update(
        self,
        touch_registered: bool,
        timestamp_s: Optional[float] = None,
        *,
        timestamp_perf_ns: Optional[int] = None,
        contact_perf_ns: Optional[int] = None,
        press_perf_ns: Optional[int] = None,
    ) -> TouchHoldSample:
        now = self._resolve_time(timestamp_s)
        self.touch_registered = bool(touch_registered)
        contact_s = now if contact_perf_ns is None else contact_perf_ns / 1_000_000_000
        if self.touch_registered and (not math.isfinite(contact_s) or contact_s > now):
            raise ValueError("contact time must be finite and no later than its observation")
        press_s = None if press_perf_ns is None else press_perf_ns / 1_000_000_000
        if press_s is not None and (not math.isfinite(press_s) or press_s > now):
            raise ValueError("press time must be finite and no later than its observation")
        if self._started_s is None:
            if not self.touch_registered:
                return self._sample(now)
            self._started_s = contact_s

        latest_contact_s = self._started_s if self._last_contact_s is None else self._last_contact_s
        if self.touch_registered and contact_s < latest_contact_s:
            self.touch_registered = False

        if not self._released:
            # A late returning touch cannot erase a break that already exceeded
            # tolerance while the display or event loop was busy.
            evidence_s = contact_s if self.touch_registered else now
            if (self.touch_registered and contact_perf_ns is None and press_s is not None
                    and press_s > latest_contact_s):
                evidence_s = press_s
            if self._break_deadline_s is not None and evidence_s > self._break_deadline_s + 1e-9:
                self._released = True
            elif self.touch_registered:
                self._last_contact_s = contact_s
                # A buffered press has already ended. Its event time, not the
                # delayed poll, bounds hold survival; log the actual first
                # missing-contact observation separately from that deadline.
                if contact_perf_ns is not None:
                    self._missing_since_s = now
                    self._missing_since_perf_ns = (
                        round(now * 1_000_000_000) if timestamp_perf_ns is None else timestamp_perf_ns
                    )
                    self._break_deadline_s = contact_s + self.max_break_s
                else:
                    self._missing_since_s = None
                    self._missing_since_perf_ns = None
                    self._break_deadline_s = None
            else:
                if self._missing_since_s is None:
                    self._missing_since_s = now
                    self._missing_since_perf_ns = (
                        round(now * 1_000_000_000) if timestamp_perf_ns is None
                        else timestamp_perf_ns
                    )
                    # start() records the acquisition before feedback is
                    # drawn. A slow feedback flip must not extend an initial
                    # tap's lifetime when no later contact has been observed.
                    gap_start_s = self._started_s if self._last_contact_s is None else now
                    self._break_deadline_s = gap_start_s + self.max_break_s
            if self._break_deadline_s is not None and now > self._break_deadline_s + 1e-9:
                self._released = True
        return self._sample(now)

    def _resolve_time(self, timestamp_s: Optional[float]) -> float:
        now = self._clock() if timestamp_s is None else float(timestamp_s)
        if not math.isfinite(now):
            raise ValueError("touch-hold timestamps must be finite")
        return now

    def _sample(self, now: float) -> TouchHoldSample:
        evidenced = self._last_contact_s is not None
        elapsed_s = max(0.0, self._last_contact_s - self._started_s) if evidenced else 0.0
        recent = evidenced and (
            (self.touch_registered or self.confirmation_window_s > 0)
            and now - self._last_contact_s <= self.confirmation_window_s + 1e-9
        )
        return TouchHoldSample(
            qualified=bool(recent and not self._released
                           and elapsed_s + 1e-9 >= self.required_hold_s),
            released=self._released,
            missing_since_s=self._missing_since_s,
            missing_since_perf_ns=self._missing_since_perf_ns,
        )


def _as_bool_tuple(value: Any) -> tuple[bool, ...]:
    try:
        return tuple(bool(item) for item in value)
    except TypeError:
        return ()


def _has_press_timestamp(values: Sequence[Any]) -> bool:
    for value in values:
        try:
            if math.isfinite(float(value)) and float(value) > 0.0:
                return True
        except (TypeError, ValueError):
            continue
    return False


class MousePressTracker:
    """Combine current button state with PsychoPy's buffered press times."""

    def __init__(self, mouse) -> None:
        self.mouse = mouse
        self._previous_down = False
        self._reset_perf_ns = None
        self._observed_perf_ns = None

    def _read_buttons_and_times(self) -> tuple[tuple[bool, ...], tuple[Any, ...]]:
        try:
            result = self.mouse.getPressed(getTime=True)
        except Exception:
            result = self.mouse.getPressed()
        # Capture before decoding results, resetting clocks, position lookup,
        # hit-testing, or logging can delay the detected event.
        self._observed_perf_ns = time.perf_counter_ns()

        if isinstance(result, tuple) and len(result) == 2:
            buttons = _as_bool_tuple(result[0])
            try:
                times = tuple(result[1])
            except TypeError:
                times = ()
            if buttons:
                return buttons, times
        return _as_bool_tuple(result), ()

    def _reset_click_times(self) -> None:
        before_ns = time.perf_counter_ns()
        try:
            self.mouse.clickReset()
        except Exception:
            self._reset_perf_ns = None
        else:
            after_ns = time.perf_counter_ns()
            # PsychoPy's buffered button times are elapsed seconds from this
            # reset. Bracket its clock reset; never substitute the later poll
            # time for an already-dispatched press during a blocking flip.
            self._reset_perf_ns = (before_ns + after_ns) // 2

    def reset(self) -> None:
        """Discard earlier presses and begin a fresh response window.

        This should be called immediately before the flip that opens a response
        window. Capturing the current state prevents an already-held press from
        becoming a new edge; resetting its clock preserves presses that arrive
        during the blocking flip.
        """
        buttons, _ = self._read_buttons_and_times()
        self._previous_down = any(buttons)
        self._reset_click_times()

    def poll(self) -> MousePressSample:
        """Pump events and return held, edge, and short-tap information."""
        buttons, press_times = self._read_buttons_and_times()
        down = any(buttons)
        buffered_press = _has_press_timestamp(press_times)
        timestamp_perf_ns = self._observed_perf_ns
        press_timestamp_valid = False
        if buffered_press and self._reset_perf_ns is not None:
            candidates = []
            for elapsed in press_times:
                try:
                    elapsed = float(elapsed)
                except (ValueError, TypeError):
                    continue
                if math.isfinite(elapsed) and elapsed > 0:
                    candidate = self._reset_perf_ns + round(elapsed * 1_000_000_000)
                    if candidate <= self._observed_perf_ns:
                        candidates.append(candidate)
            if candidates:
                timestamp_perf_ns = min(candidates)
                press_timestamp_valid = True
        press_started = (down and not self._previous_down) or buffered_press
        self._previous_down = down

        # A timestamp remains set after release until clickReset(). Consume it
        # exactly once so a short tap cannot be returned on every poll.
        if buffered_press:
            self._reset_click_times()

        position = self.mouse.getPos()
        return MousePressSample(
            position=(float(position[0]), float(position[1])),
            buttons=buttons,
            press_started=bool(press_started),
            buffered_press=bool(buffered_press),
            observed_perf_ns=self._observed_perf_ns,
            timestamp_perf_ns=timestamp_perf_ns,
            press_timestamp_valid=press_timestamp_valid,
        )
