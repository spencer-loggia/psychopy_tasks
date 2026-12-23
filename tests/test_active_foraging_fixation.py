"""Headless regressions for gaze-gated AFC presentation and flip timing."""

import ast
import csv
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np

from bin.logger import EventCodeLibrary, EventLogger, load_task_event_definitions
from bin.dot_fixation import DotFixationGate, FIXATION_UNAVAILABLE
from bin.eye_tracking import EyeCalibration, EyeTrackerState
from bin.eye_tracking_config import EyeTrackingSettings
from bin.foraging_references import ReferenceSchedule
from bin.participant_view import ParticipantView
from bin.screen import oriented_size, rotate_centered_point
from bin.task_clock import TaskClock
from tests.test_active_foraging_timing import FakeClock


class Stimulus:
    def __init__(self, win=None, **kwargs):
        self.win = win
        self.pos = (0, 0)
        self.size = (20, 20)
        for key, value in kwargs.items():
            setattr(self, key, value)

    def draw(self):
        if getattr(self, "is_background", False):
            # An abort repaints the full back buffer over the prepared scene.
            self.win.pending_images.clear()
        if self.win is not None and getattr(self, "is_image", False):
            self.win.pending_images.append(tuple(self.pos))

    def contains(self, position):
        position = rotate_centered_point((position[0] - self.pos[0], position[1] - self.pos[1]), -getattr(self, "ori", 0))
        return (
            hasattr(self, "width") and hasattr(self, "height")
            and abs(position[0]) <= self.width / 2
            and abs(position[1]) <= self.height / 2
        )


class Display:
    def __init__(self, clock):
        self.clock = clock
        self.size = (800, 600)
        self.anchor_ns = clock.ns
        self.refresh = 0
        self.flips = []
        self.callbacks = []
        self.pending_images = []
        self.scenes = []

    def callOnFlip(self, callback, *args, **kwargs):
        self.callbacks.append((callback, args, kwargs))

    def flip(self):
        self.refresh = max(
            self.refresh + 1,
            math.ceil((self.clock.ns - self.anchor_ns) * 60 / 1e9 - 1e-7),
        )
        self.clock.ns = self.anchor_ns + round(self.refresh / 60 * 1e9)
        self.flips.append(self.clock.ns)
        self.scenes.append(tuple(self.pending_images))
        self.pending_images.clear()
        callbacks, self.callbacks = self.callbacks, []
        for callback, args, kwargs in callbacks:
            callback(*args, **kwargs)
        return self.clock.seconds()


class Gate:
    """Controllable acquisition result; the real sample policy has separate tests."""

    fixation_window_radius = 40
    break_perf_s = None

    def __init__(self, accept_after_s, schedule=None, arrival_after_s=...):
        self.accept_after_s = accept_after_s
        self.schedule = schedule
        self.arrival_after_s = arrival_after_s
        self.starts = []
        self.stopped = False

    def start(self, positions, **kwargs):
        self.starts.append((positions, kwargs))
        self.onset_s = kwargs["onset_perf_s"]
        self.stopped = False

    def status(self, *, now_s):
        if self.schedule is not None:
            accepted = None
            for onset, value in self.schedule:
                if now_s - self.onset_s >= onset - 1e-9:
                    accepted = value
            return accepted
        delay = self._per_dot(self.accept_after_s)
        if delay is None:
            return None
        return 1 if now_s - self.onset_s >= delay - 1e-9 else None

    def _per_dot(self, value):
        return value[len(self.starts) - 1] if isinstance(value, tuple) else value

    def stop(self, *, blocking=True):
        self.stopped = True

    def reached_dot_before(self, deadline_perf_s):
        arrival = self._per_dot(self.arrival_after_s)
        if arrival is ...:
            arrival = (
                next((onset for onset, target in self.schedule if target is not None), None)
                if self.schedule is not None else self._per_dot(self.accept_after_s)
            )
        return arrival is not None and self.onset_s + arrival <= min(
            time.perf_counter(), deadline_perf_s,
        ) + 1e-9


def load_presenter(clock):
    psychopy = types.ModuleType("psychopy")
    psychopy.visual = types.SimpleNamespace(
        Window=Display, ImageStim=Stimulus, Circle=Stimulus, Rect=Stimulus,
        TextStim=Stimulus,
    )
    mouse = Mock()
    mouse.getPressed.return_value = ((False, False, False), (0, 0, 0))
    mouse.getPos.return_value = (0, 0)
    psychopy.event = types.SimpleNamespace(
        Mouse=Mock(return_value=mouse), clearEvents=Mock(),
        getKeys=Mock(return_value=[]),
    )
    psychopy.core = types.SimpleNamespace(wait=clock.sleep)
    path = Path(__file__).resolve().parents[1] / "bin/utils.py"
    spec = importlib.util.spec_from_file_location("bin._foraging_fixation_under_test", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"psychopy": psychopy}):
        spec.loader.exec_module(module)
    return module, psychopy


def buffered_cue_mouse(clock, window, mouse, press_times, *, delivery_delay_s=0):
    """Touchscreen contacts that begin and end between event-loop polls."""
    reset_ns = [window.anchor_ns]
    mouse.clickReset.side_effect = lambda: reset_ns.__setitem__(0, clock.ns)

    def buttons(**kwargs):
        events = [window.anchor_ns + round(t * 1e9) for t in press_times]
        buffered = [ns for ns in events if reset_ns[0] < ns
                    and ns + round(delivery_delay_s * 1e9) <= clock.ns]
        elapsed = (max(buffered) - reset_ns[0]) / 1e9 if buffered else 0
        return ((False, False, False), (elapsed, 0, 0))

    mouse.getPressed.side_effect = buttons


def cue_mouse_with_stray_touch(clock, window, mouse, *, touch_s, return_s=None,
                              position=(700, 0), buffered=True, quiet_s=.07):
    """Hold the cue, briefly lose registration, then report one stray contact."""
    reset_ns = [window.anchor_ns]
    state = {"touch_ns": None, "position": (0, 0)}
    mouse.clickReset.side_effect = lambda: reset_ns.__setitem__(0, clock.ns)
    mouse.getPos.side_effect = lambda: state["position"]

    def buttons(**kwargs):
        elapsed_s = (clock.ns - window.anchor_ns) / 1e9
        if elapsed_s >= touch_s and state["touch_ns"] is None:
            state["position"] = position
            state["touch_ns"] = window.anchor_ns + round(touch_s * 1e9) if buffered else clock.ns
            press_time = (state["touch_ns"] - reset_ns[0]) / 1e9 if buffered else 0
            return ((not buffered, False, False), (press_time, 0, 0))
        on_cue = elapsed_s < touch_s - quiet_s or (return_s is not None and elapsed_s >= return_s)
        if on_cue:
            state["position"] = (0, 0)
        return ((on_cue, False, False), (0, 0, 0))

    mouse.getPressed.side_effect = buttons


class ActiveForagingFixationTests(unittest.TestCase):
    def present(self, *, accepted_after=0.2, sequential=True, memory=True,
                isi=0.1, timeout=0.5, gated=True, abort_after=None,
                schedule=None, duration=0.1, choice_time=0.1, event_logger=None,
                sync_service=None, arrival_after=..., click_after=None,
                click_intervals=None, click_index=1, buffered_touch=None,
                on_choice_start=None, event_profile="active_foraging", hold_cue=False,
                require_saccade_to_all_options=True, num_options=2, msg_logger=None,
                hold_cue_to_init_time_s=0.0, setup_mouse=None, stop_after_s=None,
                require_hold=None, rotation=0, choice_delay=None, on_poll=None,
                pre_options_cue_duration=0, pre_options_delay=0,
                detect_pre_options_cue_touch=False, cue_size=20, initiation_hitbox_scale=1.5,
                reference=None, sync_markers=None, sync_override=False, dot_interval=None):
        clock = FakeClock()
        module, psychopy = load_presenter(clock)
        window = Display(clock)
        if sync_markers is not None:
            def request_transition(event, phase=None):
                window.callOnFlip(lambda: sync_markers.append((event, clock.ns)))

            window._neuro_tasks_sync_display = types.SimpleNamespace(
                request_task_transition=request_transition,
            )
        if stop_after_s is not None:
            psychopy.event.getKeys = lambda *a, **kw: (
                ["escape"] if clock.ns - window.anchor_ns >= stop_after_s * 1e9 else []
            )
        gate = Gate(accepted_after, schedule=schedule, arrival_after_s=arrival_after) if gated else None
        logger = Mock() if event_logger is None else event_logger
        preview = Mock()
        metadata = {}
        options = [(index + 1, 1) for index in range(num_options)]
        preloaded = {option: np.zeros((20, 20, 3), dtype=np.uint8) for option in options}
        if reference is not None:
            self.assertTrue(reference.replace_first(
                options, [(i, 0, 0) for i in range(num_options)], preloaded,
                {reference.pairs[0]: np.full((20, 20, 3), 80, dtype=np.uint8)},
            ))
            self.assertEqual(options[0], reference.pairs[0])
        positions = [(index * 200 - 100, 0) for index in range(num_options)]
        tone_times = []

        def choice_callback():
            tone_times.append(clock.ns)
            if on_choice_start is not None:
                on_choice_start()

        if hold_cue:
            mouse = psychopy.event.Mouse.return_value
            mouse.getPressed.side_effect = lambda **kwargs: (
                (bool(window.flips and not tone_times), False, False), (0, 0, 0),
            )
        if click_after is not None or click_intervals is not None:
            mouse = psychopy.event.Mouse.return_value
            mouse.getPos.return_value = ParticipantView(rotation).to_native(positions[click_index - 1])
            intervals = click_intervals if click_intervals is not None else [(click_after, math.inf)]
            mouse.getPressed.side_effect = lambda **kwargs: (
                (bool(window.flips and any(start <= clock.seconds() - window.flips[0] / 1e9 < stop
                                          for start, stop in intervals)), False, False),
                (0, 0, 0),
            )
        if buffered_touch is not None:
            mouse = psychopy.event.Mouse.return_value
            mouse.getPos.return_value = ParticipantView(rotation).to_native(positions[click_index - 1])
            reset_s = [clock.seconds()]
            sent = []
            mouse.clickReset.side_effect = lambda: reset_s.__setitem__(0, clock.seconds())

            def buffered_buttons(**kwargs):
                observed_after, pressed_after = buffered_touch
                elapsed = 0.0
                if window.flips and not sent and clock.seconds() - window.flips[0] / 1e9 >= observed_after:
                    elapsed = window.flips[0] / 1e9 + pressed_after - reset_s[0]
                    sent.append(True)
                return ((False, False, False), (elapsed, 0, 0))

            mouse.getPressed.side_effect = buffered_buttons

        if setup_mouse is not None:
            setup_mouse(clock, window, psychopy.event.Mouse.return_value)

        def abort():
            if on_poll is not None:
                on_poll(clock, window)
            return bool(abort_after is not None and gate.starts
                        and clock.seconds() - gate.onset_s >= abort_after)

        with patch.dict(sys.modules, {"psychopy": psychopy}), patch(
            "time.perf_counter", side_effect=clock.seconds,
        ), patch("time.perf_counter_ns", side_effect=lambda: clock.ns), patch(
            "time.sleep", side_effect=clock.sleep,
        ), patch.object(module, "make_image_stim_from_array", side_effect=lambda *a, **kw: Stimulus(window, is_image=True)), patch.object(
            module, "service_sync_bar", side_effect=sync_service,
        ), patch.object(module, "serialize_preview_image", return_value=None):
            result = module.present_trial_with_persistent_dots(
                win=window,
                preloaded=preloaded,
                trial_options=options, positions=positions,
                duration=duration if sequential or memory else 0,
                choice_time=choice_time, dot_size=10, dot_color=(50, 50, 50),
                bg_rect=Stimulus(window, is_background=True), fix=None, logger=logger, trial_num=3,
                isi=isi, dot_interval=dot_interval, bg_rgb_255=(128, 128, 128), fps=60,
                sequential=sequential, is_memory=memory, trial_meta=metadata,
                experimenter_preview=preview, external_abort_checker=abort,
                scene_main_size=oriented_size(window.size, rotation), event_profile=event_profile,
                stimulus_rotation_degrees=rotation,
                reward_levels=[3] + [0] * (num_options - 1),
                dot_fixation_gate=gate, saccade_wait_timeout_s=timeout,
                require_saccade_to_all_options=require_saccade_to_all_options,
                msg_logger=msg_logger,
                on_choice_start=choice_callback if on_choice_start is not None or hold_cue else None,
                onset_cue=Stimulus(size=(cue_size, cue_size)) if hold_cue else None,
                initiation_hitbox_scale=initiation_hitbox_scale,
                sync_override=sync_override,
                pressed_onset_cue=Stimulus() if hold_cue else None,
                hold_before_choice=hold_cue if require_hold is None else require_hold,
                hold_cue_to_init_time_s=hold_cue_to_init_time_s,
                choice_delay=choice_delay,
                pre_options_cue_image=(np.zeros((20, 20, 3), dtype=np.uint8)
                                       if pre_options_cue_duration else None),
                pre_options_cue_duration=pre_options_cue_duration,
                pre_options_delay=pre_options_delay,
                detect_pre_options_cue_touch=detect_pre_options_cue_touch,
            )
        events = (
            [call.kwargs for call in logger.method_calls if "event" in call.kwargs]
            if event_logger is None else []
        )
        for event in events:
            if "timestamp_perf_ns" not in event and "timestamp_perf_s" in event:
                event["timestamp_perf_ns"] = round(event["timestamp_perf_s"] * 1e9)
        return result, events, metadata, gate, window, preview

    def test_touch_display_and_logs_share_participant_coordinates_for_all_rotations(self):
        for rotation, native_expected in ((0, (-100, 0)), (90, (0, 100)),
                                          (180, (100, 0)), (270, (0, -100))):
            expected = (-100, 0)
            with self.subTest(rotation=rotation):
                messages = Mock()
                result, _, _, _, window, _ = self.present(
                    sequential=False, memory=False, gated=False, click_after=.12,
                    choice_time=.5, rotation=rotation, msg_logger=messages,
                )
                self.assertFalse(result[0])
                choice = result[1]
                self.assertEqual(choice["chosen_index"], 1)
                self.assertEqual(choice["chosen_pos"], expected)
                self.assertEqual((choice["touch_x"], choice["touch_y"]), expected)
                self.assertTrue(any(native_expected in scene for scene in window.scenes))
                attempts = [c.args[1] for c in messages.log.call_args_list
                            if c.args[1].startswith("choice_touch_attempt ")]
                self.assertTrue(attempts)
                self.assertEqual(ast.literal_eval(attempts[0].split("click_xy=", 1)[1].split(" matched_idx=", 1)[0]), expected)

    def test_manual_recalibration_target_follows_visible_single_target_scenes(self):
        for sequential, count in ((True, 1), (True, 2), (False, 1), (False, 2)):
            with self.subTest(sequential=sequential, count=count):
                observed = []
                _, events, _, _, window, _ = self.present(
                    sequential=sequential, num_options=count, rotation=90,
                    on_poll=lambda clock, win: observed.append(
                        (clock.ns, getattr(win, "_neuro_recalibration_target", None))),
                )
                targets = [target for _, target in observed if target is not None]
                self.assertEqual(bool(targets), sequential or count == 1)
                for position, onset_s in targets:
                    self.assertEqual(position, (-100, 0))  # Participant coordinates, not rotated pixels.
                    self.assertIn(round(onset_s * 1e9), window.flips)
                if sequential and count == 2:
                    second_dot = next(e['timestamp_perf_ns'] for e in events if e['event'] == 'option_2_dot')
                    self.assertTrue(all(target is None for ns, target in observed if ns >= second_dot))
                self.assertIsNone(window._neuro_recalibration_target)

    def test_choice_callback_matches_opening_flip_in_all_modes(self):
        for profile in ("active_foraging", "match2cue"):
            for sequential, memory in ((False, False), (False, True), (True, False), (True, True)):
                for gated in (False, True):
                    with self.subTest(profile=profile, sequential=sequential, memory=memory, gated=gated):
                        times = []

                        def tone():
                            times.append(time.perf_counter_ns())
                            time.sleep(0.004)  # Hardware latency cannot move the captured flip time.

                        result, events, _, _, window, _ = self.present(
                            sequential=sequential, memory=memory, gated=gated,
                            event_profile=profile, on_choice_start=tone,
                        )
                        choice = next(row for row in events if row["event"] == "choice_start")
                        self.assertEqual(times, [choice["timestamp_perf_ns"]])
                        self.assertIn(times[0], window.flips)

    def test_tone_allows_immediate_held_cue_release_and_skips_unreached_choice(self):
        callback = Mock()
        result, events, *_ = self.present(hold_cue=True, on_choice_start=callback)
        self.assertEqual(result, (False, None))
        callback.assert_called_once_with()
        self.assertNotIn("initiation_cue_release", [event["event"] for event in events])
        callback.reset_mock()
        self.present(accepted_after=None, timeout=0.05, on_choice_start=callback)
        callback.assert_not_called()

    def test_choice_delay_starts_at_offset_and_preserves_tone_and_choice_timing(self):
        for sequential, memory in ((True, True), (True, False), (False, True)):
            for gated in (False, True):
                with self.subTest(sequential=sequential, memory=memory, gated=gated):
                    tone_times = []
                    result, events, metadata, _, window, _ = self.present(
                        sequential=sequential, memory=memory, gated=gated,
                        choice_delay=0.066, choice_time=0.2, accepted_after=0.02,
                        on_choice_start=lambda: tone_times.append(time.perf_counter_ns()),
                    )
                    self.assertEqual(result, (False, None))
                    delay = next(e for e in events if e["event"] == "choice_delay_start")
                    choice = next(e for e in events if e["event"] == "choice_start")
                    last_on = next(e for e in reversed(events[:events.index(delay)])
                                   if e["event"] in ("option_1_on", "option_2_on", "options_on"))
                    self.assertAlmostEqual((delay["timestamp_perf_ns"] - last_on["timestamp_perf_ns"]) / 1e9,
                                           0.1, places=8)
                    self.assertAlmostEqual((choice["timestamp_perf_ns"] - delay["timestamp_perf_ns"]) / 1e9,
                                           4 / 60, places=8)
                    self.assertEqual(delay["requested_duration"], 0.066)
                    self.assertEqual(tone_times, [choice["timestamp_perf_ns"]])
                    self.assertAlmostEqual((metadata["gray_flip_perf_ns"] - choice["timestamp_perf_ns"]) / 1e9,
                                           0.2, places=8)
                    self.assertEqual(window.scenes[window.flips.index(delay["timestamp_perf_ns"])], ())
                    offsets = [e for e in events if e["event"].endswith("_off")
                               and e["timestamp_perf_ns"] == delay["timestamp_perf_ns"]]
                    self.assertTrue(offsets)
                    self.assertFalse(any(e["event"] == "option_touch" for e in events))

    def test_null_and_zero_choice_delay_keep_offset_and_choice_on_the_same_flip(self):
        for delay in (None, 0.0):
            for sequential in (False, True):
                with self.subTest(delay=delay, sequential=sequential):
                    _, events, _, _, window, _ = self.present(
                        sequential=sequential, memory=True, gated=False, choice_delay=delay,
                    )
                    self.assertNotIn("choice_delay_start", [e["event"] for e in events])
                    choice = next(e for e in events if e["event"] == "choice_start")
                    final_off = next(e for e in reversed(events) if e["event"].endswith("_off"))
                    self.assertEqual(final_off["timestamp_perf_ns"], choice["timestamp_perf_ns"])
                    self.assertEqual(window.scenes[-2:], [(), ()])

    def test_trial_sync_marks_each_visual_flip_once_without_adding_swaps(self):
        for delay in (0.0, 0.066):
            with self.subTest(delay=delay):
                settings = dict(hold_cue=True, choice_delay=delay)
                _, _, _, _, baseline, _ = self.present(**settings)
                markers = []
                _, events, metadata, _, window, _ = self.present(
                    **settings, sync_markers=markers, sync_override=True,
                )
                expected = [
                    "onset_cue_on", "onset_cue_pressed", "option_1_dot", "option_1_on",
                    "option_1_off", "option_2_dot", "option_2_on",
                ]
                if delay:
                    expected.append("choice_delay_start")
                expected.extend(("choice_start", "trial_clear"))
                self.assertEqual(window.flips, baseline.flips)
                self.assertEqual(markers, list(zip(expected, window.flips)))
                final_offset = next(row for row in events if row["event"] == "option_2_off")
                related_event = "choice_delay_start" if delay else "choice_start"
                self.assertEqual(final_offset["timestamp_perf_ns"], dict(markers)[related_event])
                self.assertEqual(metadata["gray_flip_perf_ns"], dict(markers)["trial_clear"])

    def test_trial_sync_marks_incomplete_clear_and_leaves_other_profiles_unchanged(self):
        for profile, override in (("active_foraging", True), ("active_foraging", False), ("match2cue", True)):
            with self.subTest(profile=profile, override=override):
                markers = []
                _, events, metadata, _, window, _ = self.present(
                    hold_cue=True, timeout=0.05, accepted_after=None,
                    event_profile=profile, sync_markers=markers, sync_override=override,
                )
                self.assertIn("saccade_timeout", [event["event"] for event in events])
                if profile == "active_foraging" and override:
                    self.assertEqual(markers, list(zip(
                        ("onset_cue_on", "onset_cue_pressed", "option_1_dot", "trial_clear"), window.flips,
                    )))
                    self.assertEqual(metadata["gray_flip_perf_ns"], dict(markers)["trial_clear"])
                else:
                    self.assertEqual(markers, [])

    def test_trial_sync_marks_offer_clear_on_orderly_exit(self):
        markers = []
        result, events, _, _, window, _ = self.present(
            accepted_after=0.02, abort_after=0.16,
            sync_markers=markers, sync_override=True,
        )
        self.assertEqual(result, (True, None))
        self.assertEqual([name for name, _ in markers], [
            "option_1_dot", "option_1_on", "trial_clear",
        ])
        offset = next(row for row in events if row["event"] == "option_1_off")
        self.assertEqual(offset["timestamp_perf_ns"], window.flips[-1])
        self.assertEqual(markers[-1][1], window.flips[-1])

    def test_choice_delay_does_not_apply_when_presentation_and_choice_share_one_phase(self):
        for gated in (False, True):
            with self.subTest(gated=gated):
                _, events, metadata, _, _, _ = self.present(
                    sequential=False, memory=False, gated=gated, choice_delay=0.066,
                )
                self.assertNotIn("choice_delay_start", [e["event"] for e in events])
                start = next(e for e in events if e["event"] == ("options_dot" if gated else "options_on"))
                choice = next(e for e in events if e["event"] == "choice_start")
                self.assertEqual(start["timestamp_perf_ns"], choice["timestamp_perf_ns"])
                self.assertAlmostEqual((metadata["gray_flip_perf_ns"] - choice["timestamp_perf_ns"]) / 1e9,
                                       0.1, places=8)

    def test_choice_delay_keeps_hold_enforced_and_can_abort_without_tone(self):
        for sequential in (False, True):
            with self.subTest(sequential=sequential):
                callback = Mock()
                result, events, *_ = self.present(
                    sequential=sequential, hold_cue=True, choice_delay=0.3,
                    on_choice_start=callback,
                )
                self.assertEqual(result, (False, None))
                callback.assert_called_once_with()
                self.assertNotIn("initiation_cue_release", [e["event"] for e in events])

                def release_during_delay(clock, window, mouse):
                    mouse.getPressed.side_effect = lambda **kw: (
                        (bool(window.flips and clock.seconds() - window.flips[0] / 1e9 < 0.25), False, False),
                        (0, 0, 0),
                    )

                callback = Mock()
                result, events, *_ = self.present(
                    sequential=sequential, num_options=1, gated=False, hold_cue=True,
                    choice_delay=0.4, on_choice_start=callback, setup_mouse=release_during_delay,
                )
                self.assertEqual(result, (False, None))
                names = [e["event"] for e in events]
                self.assertIn("choice_delay_start", names)
                self.assertIn("initiation_cue_release", names)
                self.assertNotIn("choice_start", names)
                callback.assert_not_called()

    def test_choice_delay_ignores_early_taps_and_honors_escape(self):
        # Two ungated options reach final offset 0.5 s after the first dot.
        for stop, expected_abort in ((None, False), (0.6, True)):
            with self.subTest(stop=stop):
                callback = Mock()
                result, events, *_ = self.present(
                    gated=False, choice_delay=0.3, click_intervals=[(0.55, 0.60)],
                    on_choice_start=callback, stop_after_s=stop,
                )
                self.assertEqual(result, (expected_abort, None))
                self.assertIn("choice_delay_start", [e["event"] for e in events])
                self.assertNotIn("option_touch", [e["event"] for e in events])
                self.assertEqual(callback.call_count, 0 if expected_abort else 1)

    def test_pending_touch_hold_never_extends_a_scheduled_offer(self):
        for option, delay, recovers, isi in itertools.product((1, 2), (0, .2), (False, True), (0, .1)):
            with self.subTest(option=option, delay=delay, recovers=recovers, isi=isi):
                position = ((option - 1) * 200 - 100, 0)
                missing_at = []

                def setup(clock, window, mouse):
                    def buttons(**kwargs):
                        if not missing_at and (position,) in window.scenes:
                            onset = window.flips[window.scenes.index((position,))]
                            missing_at.append(onset + 120_000_000)
                        down = bool(window.flips) and (
                            not missing_at or clock.ns < missing_at[0]
                            or (recovers and clock.ns >= missing_at[0] + 170_000_000)
                        )
                        return ((down, False, False), (0, 0, 0))

                    mouse.getPressed.side_effect = buttons

                tone = Mock()
                result, events, meta, *_ = self.present(
                    gated=False, hold_cue=True, setup_mouse=setup, duration=.25,
                    choice_delay=delay, on_choice_start=tone, isi=isi, dot_interval=.1,
                )
                self.assertEqual(result, (False, None))
                by_name = {event["event"]: event for event in events}
                onset = by_name[f"option_{option}_on"]["timestamp_perf_ns"]
                off = by_name[f"option_{option}_off"]["timestamp_perf_ns"]
                self.assertEqual(off - onset, 250_000_000)
                self.assertEqual(tone.call_count, int(recovers))
                self.assertEqual("choice_start" in by_name, recovers)
                self.assertEqual(meta.get("initiation_cue_released", False), not recovers)

    def test_sequential_isi_is_used_for_both_dots_and_inter_offer_gap(self):
        for isi, scheduled_ns in ((.103, 100_000_000), (.157, 150_000_000), (.211, 216_666_667)):
            with self.subTest(isi=isi):
                _, events, *_ = self.present(gated=False, isi=isi, duration=.25, choice_delay=.2)
                phases = {event["event"]: event for event in events}
                for onset, offset in (("option_1_dot", "option_1_on"), ("option_1_off", "option_2_dot"),
                                      ("option_2_dot", "option_2_on")):
                    self.assertAlmostEqual(
                        phases[offset]["timestamp_perf_ns"] - phases[onset]["timestamp_perf_ns"], scheduled_ns, delta=1,
                    )
                self.assertEqual(phases["option_2_dot"]["requested_duration"], isi)
                self.assertEqual(phases["inter_stimulus_interval"]["requested_duration"], isi)
                self.assertAlmostEqual(phases["choice_start"]["timestamp_perf_ns"]
                                       - phases["option_2_off"]["timestamp_perf_ns"], 200_000_000, delta=1)

    def test_explicit_dot_interval_and_gap_quantize_independently(self):
        _, events, *_ = self.present(gated=False, isi=.055, dot_interval=.211, duration=.25, choice_delay=.2)
        phases = {event["event"]: event for event in events}
        for dot, stimulus in (("option_1_dot", "option_1_on"), ("option_2_dot", "option_2_on")):
            self.assertAlmostEqual(phases[stimulus]["timestamp_perf_ns"] - phases[dot]["timestamp_perf_ns"],
                                   216_666_667, delta=1)
            self.assertEqual(phases[dot]["requested_duration"], .211)
        self.assertEqual(phases["option_2_dot"]["timestamp_perf_ns"] - phases["option_1_off"]["timestamp_perf_ns"],
                         50_000_000)
        self.assertEqual(phases["inter_stimulus_interval"]["requested_duration"], .055)
        self.assertEqual(phases["choice_start"]["timestamp_perf_ns"] - phases["option_2_off"]["timestamp_perf_ns"],
                         200_000_000)

    def test_zero_gap_switches_directly_to_second_dot_with_fixation_gate(self):
        _, events, *_ = self.present(accepted_after=.02, isi=0, dot_interval=.15, duration=.25, choice_delay=.2)
        phases = {event["event"]: event for event in events}
        self.assertNotIn("inter_stimulus_interval", phases)
        self.assertEqual(phases["option_2_dot"]["timestamp_perf_ns"], phases["option_1_off"]["timestamp_perf_ns"])
        self.assertEqual(phases["option_2_on"]["timestamp_perf_ns"] - phases["option_2_dot"]["timestamp_perf_ns"],
                         150_000_000)

    def test_linked_gaze_interval_keeps_legacy_one_frame_gap(self):
        _, events, *_ = self.present(accepted_after=0, isi=.001, duration=.25, choice_delay=.2)
        phases = {event["event"]: event for event in events}
        self.assertAlmostEqual(phases["option_2_dot"]["timestamp_perf_ns"] - phases["option_1_off"]["timestamp_perf_ns"],
                               16_666_667, delta=1)
        self.assertAlmostEqual(phases["option_2_on"]["timestamp_perf_ns"] - phases["option_2_dot"]["timestamp_perf_ns"],
                               16_666_667, delta=1)

    def test_simultaneous_gaze_uses_dot_interval_for_earliest_reveal(self):
        _, events, *_ = self.present(sequential=False, accepted_after=.01, isi=.3, dot_interval=.15)
        phases = {event["event"]: event for event in events}
        self.assertNotIn("inter_stimulus_interval", phases)
        self.assertEqual(phases["option_1_on"]["timestamp_perf_ns"] - phases["options_dot"]["timestamp_perf_ns"],
                         150_000_000)

    def test_delayed_choice_logs_offset_and_measures_reaction_time_from_choice_onset(self):
        with tempfile.TemporaryDirectory() as tmp:
            definitions, patterns = load_task_event_definitions("active_foraging")
            logger = EventLogger(tmp, TaskClock(origin_perf_ns=10_000_000_000),
                                 EventCodeLibrary(definitions, event_patterns=patterns), auto_flush=False)
            try:
                result, *_ = self.present(
                    gated=False, choice_delay=0.3, choice_time=0.2, event_logger=logger,
                    click_intervals=[(0.55, 0.60), (0.85, 0.90)],
                )
            finally:
                logger.close()
            self.assertFalse(result[0])
            self.assertEqual(result[1]["chosen_index"], 1)
            self.assertAlmostEqual(result[1]["reaction_time_s"], 0.05, delta=0.005)
            with logger.path.open() as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))
            delay = next(row for row in rows if row["event"] == "choice_delay_start")
            offset = next(row for row in rows if row["event"] == "option_2_off")
            choice = next(row for row in rows if row["event"] == "choice_start")
            self.assertEqual(delay["task_time_ns"], offset["task_time_ns"])
            self.assertEqual(int(choice["task_time_ns"]) - int(delay["task_time_ns"]), 300_000_000)

    def test_delayed_choice_uses_the_opening_flip_for_buffered_touches_without_hold(self):
        for delay, press_offset in itertools.product((.15, .30, .45), (-.003, 0, .003)):
            with self.subTest(delay=delay, press_offset=press_offset):
                go_after_first_dot = .95 + delay  # Two 250 ms images and three 150 ms dot intervals.
                tone_times = []
                result, events, metadata, _, window, _ = self.present(
                    gated=False, isi=.15, duration=.25, choice_delay=delay, choice_time=1,
                    buffered_touch=(go_after_first_dot + .004, go_after_first_dot + press_offset),
                    on_choice_start=lambda: tone_times.append(time.perf_counter_ns()),
                )
                self.assertFalse(result[0])
                go = window.flips[0] + round(go_after_first_dot * 1e9)
                self.assertEqual(tone_times, [go])
                self.assertEqual(next(e["timestamp_perf_ns"] for e in events if e["event"] == "choice_start"), go)
                touches = [e["timestamp_perf_ns"] for e in events if e["event"] == "option_touch"]
                if press_offset < 0:
                    self.assertIsNone(result[1])
                    self.assertEqual(touches, [])
                    self.assertEqual(metadata["gray_flip_perf_ns"] - go, 1_000_000_000)
                else:
                    self.assertEqual(result[1]["chosen_index"], 1)
                    self.assertEqual(touches, [go + round(press_offset * 1e9)])
                    self.assertAlmostEqual(result[1]["reaction_time_s"], press_offset)

    def test_reference_keeps_identical_display_flips_and_choice_timing(self):
        info = dict(start_permutation=0, start_position=0, block_seed=22,
                    permutation=[dict(set_id="A", shape_index=2, color_index=1)])
        reference = ReferenceSchedule(info, ref_prob=1, shape_ids=[1, 2, 3],
                                      color_id_matrix=np.array([[1, 2]]))
        settings = dict(hold_cue=True, isi=0.15, duration=0.25, choice_delay=0.15,
                        hold_cue_to_init_time_s=0.1, accepted_after=0.10, stop_after_s=3)
        ordinary = self.present(**settings)
        replaced = self.present(reference=reference, **settings)
        self.assertIn("choice_start", [event["event"] for event in replaced[1]])
        self.assertEqual(ordinary[4].flips, replaced[4].flips)
        self.assertEqual(ordinary[1], replaced[1])
        for key in ("option_1_on_perf_ns", "gray_flip_perf_ns", "main_display_transition_count",
                    "main_display_transition_misses", "main_display_max_transition_error_s"):
            self.assertEqual(ordinary[2][key], replaced[2][key])

    def test_first_option_timestamp_uses_actual_flip_including_skips_and_repeated_gaze(self):
        for settings in [
            dict(accepted_after=None, timeout=0.15),
            dict(accepted_after=(0.02, None), timeout=0.15),
            dict(memory=False),
            dict(sequential=False, gated=False),
            dict(sequential=False, memory=False, choice_time=0.35, schedule=[(0.02, 2)]),
            dict(sequential=False, memory=False, choice_time=0.35,
                 schedule=[(0.02, 2), (0.14, None), (0.20, 1), (0.29, None), (0.33, 1)]),
        ]:
            with self.subTest(settings=settings):
                _, events, metadata, *_ = self.present(**settings)
                expected = next((event["timestamp_perf_ns"] for event in events
                                 if event["event"] in ("options_on", "option_1_on")), None)
                self.assertEqual(metadata.get("option_1_on_perf_ns"), expected)

    def test_each_sequential_dot_waits_for_fixation_and_logs_once(self):
        result, events, metadata, gate, window, preview = self.present()
        self.assertEqual(result, (False, None))
        self.assertNotIn("saccade_timeout", metadata)
        accepted = [event for event in events if event["event"] == "fixation_accepted"]
        self.assertEqual(len(accepted), 2)
        self.assertEqual(len(gate.starts), 2)
        for index, acceptance in enumerate(accepted, 1):
            dot = next(event for event in events if event["event"] == f"option_{index}_dot")
            stimulus = next(event for event in events if event["event"] == f"option_{index}_on")
            self.assertGreaterEqual(acceptance["timestamp_perf_ns"] - dot["timestamp_perf_ns"], 200_000_000 - 1)
            self.assertGreaterEqual(stimulus["timestamp_perf_ns"], acceptance["timestamp_perf_ns"])
            self.assertLess(stimulus["timestamp_perf_ns"] - acceptance["timestamp_perf_ns"], 20_000_000)
        self.assertTrue(gate.stopped)
        # Static waiting does not create repeated subject-screen swaps.
        self.assertEqual(len(window.flips), 7)
        circles = [circle for call in preview.show_static_scene.call_args_list
                   for circle in call.kwargs.get("circles", [])]
        self.assertTrue(circles)
        self.assertTrue(all(circle["radius"] == 40 for circle in circles))

    def test_fast_fixation_does_not_shorten_minimum_isi(self):
        _, events, _, _, _, _ = self.present(accepted_after=0.02, isi=0.2)
        for index in (1, 2):
            dot = next(event for event in events if event["event"] == f"option_{index}_dot")
            stimulus = next(event for event in events if event["event"] == f"option_{index}_on")
            self.assertAlmostEqual((stimulus["timestamp_perf_ns"] - dot["timestamp_perf_ns"]) / 1e9, 0.2, places=8)

    def test_sequential_break_before_reveal_or_during_image_aborts_only_attempt(self):
        for loss, revealed in ((.07, False), (.098, True), (.14, True)):
            with self.subTest(loss=loss):
                tone = Mock()
                result, events, metadata, gate, window, _ = self.present(
                    schedule=[(.02, 1), (loss, None)], hold_cue=True, on_choice_start=tone,
                )
                names = [e["event"] for e in events]
                self.assertEqual(result, (False, None))
                self.assertTrue(gate.stopped)
                self.assertTrue(metadata["fixation_broken"])
                self.assertEqual(names.count("fixation_broken"), 1)
                self.assertNotIn("saccade_timeout", names)
                self.assertNotIn("option_2_dot", names)
                self.assertNotIn("choice_start", names)
                self.assertEqual(names.count("option_1_on"), int(revealed))
                self.assertEqual(names.count("option_1_off"), int(revealed))
                broken = events[names.index("fixation_broken")]["timestamp_perf_ns"]
                self.assertLessEqual(metadata["gray_flip_perf_ns"] - broken, 16_666_667)
                if revealed:
                    self.assertEqual(events[names.index("option_1_off")]["timestamp_perf_ns"],
                                     metadata["gray_flip_perf_ns"])
                self.assertEqual(window.scenes[-1], ())
                tone.assert_not_called()

    def test_second_option_loss_hides_only_that_image_and_cancels_choice(self):
        def status(gate, *, now_s):
            if len(gate.starts) == 2 and now_s - gate.onset_s >= .14:
                return None
            return 1

        with patch.object(Gate, "status", status):
            for memory in (False, True):
                with self.subTest(memory=memory):
                    _, events, meta, _, _, _ = self.present(memory=memory, choice_delay=.2)
                    names = [e["event"] for e in events]
                    self.assertEqual(names.count("option_1_off"), 1)
                    self.assertEqual(names.count("option_2_off"), 1)
                    self.assertEqual(events[names.index("option_2_off")]["timestamp_perf_ns"],
                                     meta["gray_flip_perf_ns"])
                    self.assertIn("fixation_broken", names)
                    self.assertNotIn("choice_delay_start", names)
                    self.assertNotIn("choice_start", names)

    def test_sequential_delayed_sample_uses_actual_image_offset_as_cutoff(self):
        # Return an out-of-window sample and recovery together, after image
        # offset but before choice. Only the pre-offset loss invalidates it.
        for lost_ms in (190, 200, 210):
            with self.subTest(lost_ms=lost_ms):
                gate = DotFixationGate(
                    EyeTrackingSettings(calibration=EyeCalibration(x_scale=1, y_scale=1)),
                    fixation_criteria_s=.02, fixation_window_radius=40, sustained=True,
                )
                next_ms = 0

                def deliver(clock, window):
                    nonlocal next_ms
                    if not window.flips:
                        return
                    elapsed_ms = (clock.ns - window.flips[0]) / 1e6
                    while next_ms + 30 <= elapsed_ms:
                        if next_ms == lost_ms and next_ms + 40 > elapsed_ms:
                            return
                        gate.observe(EyeTrackerState(
                            timestamp_perf_s=(window.flips[0] + next_ms * 1_000_000) / 1e9,
                            frame_sequence=next_ms + 1, valid=True,
                            x_smooth_px=0 if next_ms == lost_ms else -.125,
                        ))
                        next_ms += 10

                with patch(__name__ + ".Gate", return_value=gate):
                    result, events, meta, _, window, _ = self.present(
                        on_poll=deliver, num_options=1, choice_delay=.1,
                    )
                names = [e["event"] for e in events]
                self.assertEqual(result, (False, None))
                self.assertEqual(names.count("option_1_off"), 1)
                self.assertEqual(window.flips[2] - window.flips[1], 100_000_000)
                self.assertEqual("choice_start" in names, lost_ms >= 200)
                self.assertEqual("fixation_broken" in names, lost_ms < 200)
                if lost_ms < 200:
                    broken = events[names.index("fixation_broken")]
                    self.assertEqual(broken["timestamp_perf_ns"] - window.flips[0], lost_ms * 1_000_000)
                self.assertEqual(meta["main_display_transition_misses"], 0)

    def test_loss_in_last_swap_suppresses_choice_tone_and_touch(self):
        tone = Mock()
        # Last poll before the swap is ~8 ms before offset at 60 Hz.
        result, events, meta, _, _, _ = self.present(
            schedule=[(.02, 1), (.198, None)], num_options=1,
            on_choice_start=tone, click_after=.21,
        )
        self.assertTrue(meta["fixation_broken"])
        self.assertEqual(result, (False, None))
        names = [e["event"] for e in events]
        self.assertEqual(names.count("option_1_off"), 1)
        self.assertNotIn("choice_start", names)
        self.assertNotIn("option_touch", names)
        tone.assert_not_called()

    def test_sequential_busy_gate_and_post_offset_loss_preserve_schedule(self):
        _, _, _, _, baseline, _ = self.present(accepted_after=.02, choice_delay=.1)
        _, events, meta, _, window, _ = self.present(
            schedule=[(.02, 1), (.08, FIXATION_UNAVAILABLE), (.14, 1), (.21, None)],
            choice_delay=.1,
        )
        self.assertFalse(meta.get("fixation_broken"))
        self.assertEqual(window.flips, baseline.flips)
        self.assertEqual(sum(e["event"] == "fixation_accepted" for e in events), 2)

    def test_sequential_non_foraging_gate_still_ends_on_acceptance(self):
        _, events, meta, _, _, _ = self.present(
            schedule=[(.02, 1), (.07, None)], event_profile="match2cue",
        )
        self.assertFalse(meta.get("fixation_broken"))
        self.assertIn("choice_start", [e["event"] for e in events])

    def test_timeout_clears_without_presenting_stimulus_or_opening_choice(self):
        result, events, metadata, gate, window, _ = self.present(accepted_after=None, timeout=0.25)
        self.assertEqual(result, (False, None))
        self.assertTrue(metadata["saccade_timeout"])
        names = [event["event"] for event in events]
        self.assertNotIn("option_1_on", names)
        self.assertNotIn("choice_start", names)
        self.assertNotIn("fixation_accepted", names)
        dot = next(event for event in events if event["event"] == "option_1_dot")
        self.assertGreaterEqual(metadata["gray_flip_perf_ns"] - dot["timestamp_perf_ns"], 250_000_000)
        self.assertLess(metadata["gray_flip_perf_ns"] - dot["timestamp_perf_ns"], 270_000_000)
        self.assertEqual(len(window.flips), 2)
        self.assertTrue(gate.stopped)

    def test_manual_abort_still_stops_task(self):
        result, events, metadata, gate, _, _ = self.present(accepted_after=None, abort_after=0.05)
        self.assertEqual(result, (True, None))
        self.assertFalse(metadata.get("saccade_timeout", False))
        self.assertNotIn("fixation_accepted", [event["event"] for event in events])
        self.assertTrue(gate.stopped)

    def test_simultaneous_reveals_only_accepted_option_and_hides_on_gaze_loss(self):
        result, events, metadata, gate, window, _ = self.present(
            sequential=False, memory=False, choice_time=0.35,
            schedule=[(0.02, 1), (0.14, None), (0.20, 2), (0.29, None), (0.33, 1)],
        )
        self.assertEqual(result, (False, None))
        self.assertFalse(metadata.get("saccade_timeout"))
        self.assertEqual(len(gate.starts), 1)
        self.assertEqual(list(gate.starts[0][0]), [(-100, 0), (100, 0)])
        self.assertEqual(window.scenes, [(), ((-100, 0),), (), ((100, 0),), (), ((-100, 0),), ()])
        names = [event["event"] for event in events]
        self.assertNotIn("options_on", names)
        self.assertEqual(names.count("fixation_accepted"), 3)
        dots = next(event for event in events if event["event"] == "options_dot")
        first = next(event for event in events if event["event"] == "option_1_on")
        choice = next(event for event in events if event["event"] == "choice_start")
        self.assertAlmostEqual((first["timestamp_perf_ns"] - dots["timestamp_perf_ns"]) / 1e9, 0.1, places=8)
        self.assertEqual(choice["timestamp_perf_ns"], dots["timestamp_perf_ns"])
        self.assertAlmostEqual((metadata["gray_flip_perf_ns"] - choice["timestamp_perf_ns"]) / 1e9, 0.35, places=8)
        self.assertTrue(gate.stopped)

    def test_simultaneous_memory_returns_to_dots_for_the_entire_choice_window(self):
        _, events, metadata, _, window, _ = self.present(
            sequential=False, memory=True, choice_time=0.2, duration=0.15,
            schedule=[(0.02, 1), (0.15, 2)],
        )
        names = [event["event"] for event in events]
        self.assertEqual(names.count("choice_start"), 1)
        first = next(event for event in events if event["event"] == "option_1_on")
        choice = next(event for event in events if event["event"] == "choice_start")
        self.assertAlmostEqual((choice["timestamp_perf_ns"] - first["timestamp_perf_ns"]) / 1e9, 0.15, places=8)
        self.assertAlmostEqual((metadata["gray_flip_perf_ns"] - choice["timestamp_perf_ns"]) / 1e9, 0.2, places=8)
        self.assertEqual(window.scenes, [(), ((-100, 0),), ((100, 0),), (), ()])

    def test_unavailable_fixation_does_not_hide_or_log_another_acceptance(self):
        _, events, metadata, _, window, _ = self.present(
            sequential=False, memory=False, choice_time=0.4,
            schedule=[(0.02, 1), (0.14, FIXATION_UNAVAILABLE), (0.20, 1),
                      (0.25, None), (0.30, 1)],
        )
        self.assertEqual(window.scenes, [(), ((-100, 0),), (), ((-100, 0),), ()])
        names = [event["event"] for event in events]
        self.assertEqual(names.count("fixation_accepted"), 2)
        self.assertEqual(names.count("option_1_on"), 2)
        self.assertEqual(names.count("option_1_off"), 2)
        choice = next(event for event in events if event["event"] == "choice_start")
        self.assertEqual(metadata["gray_flip_perf_ns"] - choice["timestamp_perf_ns"], 400_000_000)

    def test_unavailable_fixation_cannot_accept_or_suspend_deadlines(self):
        for sequential in (False, True):
            with self.subTest(sequential=sequential):
                result, events, metadata, _, window, _ = self.present(
                    sequential=sequential, memory=False, choice_time=0.3,
                    timeout=0.15, arrival_after=None, schedule=[(0, FIXATION_UNAVAILABLE)],
                )
                self.assertEqual(result, (False, None))
                self.assertTrue(metadata["saccade_timeout"])
                self.assertNotIn("fixation_accepted", [event["event"] for event in events])
                self.assertEqual(window.scenes, [(), ()])
        _, events, metadata, _, window, _ = self.present(
            sequential=False, memory=False, choice_time=0.3,
            schedule=[(0.02, 1), (0.14, FIXATION_UNAVAILABLE)],
        )
        choice = next(event for event in events if event["event"] == "choice_start")
        self.assertEqual(metadata["gray_flip_perf_ns"] - choice["timestamp_perf_ns"], 300_000_000)
        self.assertEqual(window.scenes, [(), ((-100, 0),), ()])

    def test_gray_clear_logs_offsets_for_exactly_the_visible_options(self):
        cases = (
            (dict(sequential=False, memory=False, schedule=[(0.02, 1)]), [1]),
            (dict(sequential=False, memory=False, schedule=[(0.02, 1), (0.14, None)]), []),
            (dict(sequential=False, memory=False, schedule=[(0.02, 1)], click_after=0.2), [1]),
            (dict(sequential=False, memory=False, gated=False), [1, 2]),
            (dict(sequential=True, memory=False, gated=False), [1, 2]),
            (dict(sequential=False, memory=True, schedule=[(0.02, 1)]), []),
            (dict(sequential=True, memory=True, gated=False), []),
        )
        for options, indices in cases:
            with self.subTest(options=options):
                _, events, metadata, _, _, _ = self.present(choice_time=0.3, **options)
                final_off = [event for event in events if event["event"].endswith("_off")
                             and event["timestamp_perf_ns"] == metadata["gray_flip_perf_ns"]]
                self.assertEqual([event["event"] for event in final_off],
                                 [f"option_{index}_off" for index in indices])
                for event in final_off:
                    self.assertEqual(event["requested_timestamp_perf_ns"], metadata["gray_flip_requested_perf_ns"])

    def test_memory_choice_logs_offset_at_dot_flip_without_duplicate_at_gray(self):
        _, events, _, _, _, _ = self.present(
            sequential=False, memory=True, schedule=[(0.02, 1)], choice_time=0.2,
        )
        choice = next(event for event in events if event["event"] == "choice_start")
        offsets = [event for event in events if event["event"] == "option_1_off"]
        self.assertEqual(len(offsets), 1)
        self.assertEqual(offsets[0]["timestamp_perf_ns"], choice["timestamp_perf_ns"])

    def test_touch_and_failed_hold_log_original_detection_times_with_real_logger(self):
        for during_initiation in (False, True):
            with self.subTest(during_initiation=during_initiation), tempfile.TemporaryDirectory() as tmp:
                definitions, patterns = load_task_event_definitions("active_foraging")
                logger = EventLogger(tmp, TaskClock(origin_perf_ns=10_000_000_000),
                                     EventCodeLibrary(definitions, event_patterns=patterns), auto_flush=False)
                captures = {}

                def setup(clock, window, mouse):
                    def buttons(**kwargs):
                        down = bool(window.flips and clock.ns < window.flips[0] + 170_000_003)
                        if down:
                            captures.setdefault("press", clock.ns)
                        elif "press" in captures:
                            captures.setdefault("release", clock.ns)
                        return ((down, False, False), (0, 0, 0))

                    def position():
                        clock.ns += 3_000_007  # Position lookup must not shift either capture.
                        return (0, 0)

                    mouse.getPressed.side_effect = buttons
                    mouse.getPos.side_effect = position

                try:
                    result, _, metadata, _, _, _ = self.present(
                        hold_cue=True, setup_mouse=setup, event_logger=logger,
                        hold_cue_to_init_time_s=1.0 if during_initiation else 0.0,
                        accepted_after=0.02, duration=0.5,
                    )
                finally:
                    logger.close()
                self.assertEqual(result, (False, None))
                with logger.path.open() as handle:
                    rows = list(csv.DictReader(handle, delimiter="\t"))
                press = next(row for row in rows if row["event"] == "cue_touch")
                release = next(row for row in rows if row["event"] == "initiation_cue_release")
                self.assertEqual(int(press["task_time_ns"]), captures["press"] - 10_000_000_000)
                self.assertEqual(int(release["task_time_ns"]), captures["release"] - 10_000_000_000)
                self.assertEqual(metadata["initiation_cue_release_perf_ns"], captures["release"])
                self.assertEqual(metadata["initiation_cue_release_task_time_ns"], int(release["task_time_ns"]))
                self.assertGreater(metadata["gray_flip_perf_ns"] - captures["release"], 200_000_000)
                if not during_initiation:
                    offsets = [row for row in rows if row["event"] == "option_1_off"]
                    self.assertEqual(len(offsets), 1)
                    self.assertEqual(int(offsets[0]["task_time_ns"]), metadata["gray_flip_perf_ns"] - 10_000_000_000)

    def test_current_contact_initiates_when_already_down_or_sliding_into_cue(self):
        for profile in ("active_foraging", "match2cue"):
            for slide_in in (False, True):
                with self.subTest(profile=profile, slide_in=slide_in):
                    def setup(clock, window, mouse):
                        mouse.getPressed.side_effect = lambda **kw: ((True, False, False), (0, 0, 0))
                        mouse.getPos.side_effect = lambda: (
                            (100, 100) if slide_in and clock.ns - window.anchor_ns < 80_000_000 else (0, 0)
                        )

                    result, events, metadata, _, _, _ = self.present(
                        hold_cue=True, setup_mouse=setup, stop_after_s=2,
                        hold_cue_to_init_time_s=.05, event_profile=profile,
                        sequential=False, memory=False, gated=False,
                    )
                    self.assertEqual(result, (False, None))
                    touch = next(event for event in events if event["event"] == "cue_touch")
                    choice = next(event for event in events if event["event"] == "choice_start")
                    self.assertGreaterEqual(choice["timestamp_perf_ns"] - touch["timestamp_perf_ns"], 50_000_000)
                    self.assertNotIn("initiation_cue_released", metadata)

    def test_required_hold_rejects_cursor_only_and_outside_contact(self):
        for mode in ("cursor", "outside"):
            for require_hold, hold_s in ((True, 0), (False, .05)):
                with self.subTest(mode=mode, require_hold=require_hold):
                    def setup(clock, window, mouse):
                        mouse.getPressed.side_effect = lambda **kw: (
                            (mode == "outside", False, False), (0, 0, 0)
                        )
                        mouse.getPos.return_value = (100, 100) if mode == "outside" else (0, 0)

                    result, events, _, _, _, _ = self.present(
                        hold_cue=True, require_hold=require_hold, hold_cue_to_init_time_s=hold_s,
                        setup_mouse=setup, stop_after_s=.3,
                    )
                    self.assertEqual(result, (True, None))
                    self.assertNotIn("choice_start", [event["event"] for event in events])
                    self.assertNotIn("cue_touch", [event["event"] for event in events])

    def test_frequent_buffered_contacts_can_acquire_and_sustain_a_required_hold(self):
        for profile in ("active_foraging", "match2cue"):
            for require_hold in (False, True):
                with self.subTest(profile=profile, require_hold=require_hold):
                    def setup(clock, window, mouse):
                        buffered_cue_mouse(clock, window, mouse, [.02 + i * .08 for i in range(10)])

                    result, events, metadata, _, _, _ = self.present(
                        hold_cue=True, setup_mouse=setup, stop_after_s=2,
                        event_profile=profile, hold_cue_to_init_time_s=.1, require_hold=require_hold,
                        sequential=False, memory=False, gated=False,
                    )
                    self.assertEqual(result, (False, None))
                    touch = next(e for e in events if e["event"] == "cue_touch")
                    dots = next(e for e in events if e["event"] == "options_dot")
                    self.assertGreaterEqual(dots["timestamp_perf_ns"] - touch["timestamp_perf_ns"], 100_000_000)
                    self.assertIn("choice_start", [e["event"] for e in events])
                    self.assertNotIn("initiation_cue_released", metadata)

    def test_isolated_or_stale_buffered_tap_cannot_satisfy_required_hold(self):
        for delay in (0, .15):
            for hold_s in (0, .1):
                with self.subTest(delay=delay, hold_s=hold_s):
                    def setup(clock, window, mouse):
                        buffered_cue_mouse(clock, window, mouse, [.02], delivery_delay_s=delay)

                    _, events, _, _, _, _ = self.present(
                        hold_cue=True, setup_mouse=setup, stop_after_s=.6,
                        hold_cue_to_init_time_s=hold_s,
                        sequential=False, memory=False, gated=False,
                    )
                    names = [e["event"] for e in events]
                    self.assertNotIn("options_dot", names)
                    self.assertNotIn("choice_start", names)
                    self.assertEqual("cue_touch" in names, delay == 0)

    def test_active_foraging_fixed_cue_and_hitbox_boundaries(self):
        for rotation, position in itertools.product(
            (0, 90, 180, 270), ((175, 175), (-175, -175), (176, 0), (0, -176)),
        ):
            accepted = max(abs(value) for value in position) <= 175
            with self.subTest(rotation=rotation, position=position):
                def setup(clock, window, mouse):
                    mouse.getPressed.side_effect = lambda **kw: ((True, False, False), (0, 0, 0))
                    mouse.getPos.return_value = ParticipantView(rotation).to_native(position)

                _, events, metadata, _, _, _ = self.present(
                    hold_cue=True, cue_size=300, initiation_hitbox_scale=350 / 300,
                    hold_cue_to_init_time_s=.05, setup_mouse=setup, stop_after_s=.6,
                    rotation=rotation, sequential=False, memory=False, gated=False,
                )
                self.assertEqual(any(e["event"] == "choice_start" for e in events), accepted)
                self.assertNotIn("initiation_cue_released", metadata)

    def test_enlarged_cue_hitbox_applies_to_acquisition_and_holding(self):
        for rotation in (0, 90, 180, 270):
            for mode in ("edge", "acquire_outside", "withdraw"):
                with self.subTest(rotation=rotation, mode=mode):
                    def setup(clock, window, mouse):
                        mouse.getPressed.side_effect = lambda **kw: ((True, False, False), (0, 0, 0))

                        def position():
                            outside = (mode == "acquire_outside" or
                                       (mode == "withdraw" and clock.ns - window.anchor_ns >= 40_000_000))
                            x = 16 if outside else 15  # Cue width is 20 px; enlarged half-width is 15 px.
                            return ParticipantView(rotation).to_native((x, 0))

                        mouse.getPos.side_effect = position

                    _, events, metadata, _, _, _ = self.present(
                        hold_cue=True, setup_mouse=setup, stop_after_s=.6, rotation=rotation,
                        hold_cue_to_init_time_s=.1, sequential=False, memory=False, gated=False,
                    )
                    names = [e["event"] for e in events]
                    self.assertEqual("choice_start" in names, mode == "edge")
                    if mode == "acquire_outside":
                        self.assertNotIn("cue_touch", names)
                    elif mode == "withdraw":
                        self.assertTrue(metadata["initiation_cue_released"])

    def test_initiation_waits_for_contact_to_return_and_tolerates_100_ms_gap(self):
        for profile in ("active_foraging", "match2cue"):
            with self.subTest(profile=profile):
                def setup(clock, window, mouse):
                    mouse.getPressed.side_effect = lambda **kw: (
                        (not 40_000_000 <= clock.ns - window.anchor_ns < 140_000_000, False, False), (0, 0, 0)
                    )

                result, events, metadata, _, window, _ = self.present(
                    hold_cue=True, setup_mouse=setup, stop_after_s=2,
                    hold_cue_to_init_time_s=.05, event_profile=profile,
                    sequential=False, memory=False, gated=False,
                )
                self.assertEqual(result, (False, None))
                dot = next(event for event in events if event["event"] == "options_dot")
                self.assertGreaterEqual(dot["timestamp_perf_ns"] - window.anchor_ns, 140_000_000)
                self.assertNotIn("initiation_cue_released", metadata)

    def test_tap_only_initiation_still_accepts_a_buffered_tap(self):
        def setup(clock, window, mouse):
            mouse.getPressed.side_effect = lambda **kw: ((False, False, False), (.001, 0, 0))
        result, events, _, _, _, _ = self.present(
            hold_cue=True, require_hold=False, setup_mouse=setup, stop_after_s=2,
            sequential=False, memory=False, gated=False,
        )
        self.assertEqual(result, (False, None))
        self.assertIn("choice_start", [event["event"] for event in events])

    def test_release_during_pressed_feedback_cannot_initiate_required_hold(self):
        def setup(clock, window, mouse):
            mouse.getPressed.side_effect = lambda **kw: ((len(window.flips) == 1, False, False), (0, 0, 0))
        result, events, metadata, _, _, _ = self.present(
            hold_cue=True, setup_mouse=setup, stop_after_s=2,
            sequential=False, memory=False, gated=False,
        )
        self.assertEqual(result, (False, None))
        self.assertTrue(metadata["initiation_cue_released"])
        self.assertNotIn("options_dot", [event["event"] for event in events])
        self.assertNotIn("choice_start", [event["event"] for event in events])

    def test_initiation_feedback_logs_actual_pressed_and_reset_flips(self):
        def setup(clock, window, mouse):
            mouse.getPressed.side_effect = lambda **kw: (
                (bool(window.flips and clock.ns < window.anchor_ns + 40_000_000), False, False),
                (0, 0, 0),
            )
        _, events, _, _, window, _ = self.present(
            hold_cue=True, require_hold=False, hold_cue_to_init_time_s=1,
            setup_mouse=setup, stop_after_s=.6, sequential=False, memory=False, gated=False,
        )
        touch = next(event for event in events if event["event"] == "cue_touch")
        pressed = next(event for event in events if event["event"] == "onset_cue_pressed")
        reset = next(event for event in events if event["event"] == "onset_cue_reset")
        self.assertGreater(pressed["timestamp_perf_ns"], touch["timestamp_perf_ns"])
        self.assertGreater(reset["timestamp_perf_ns"], pressed["timestamp_perf_ns"])
        for event in (pressed, reset):
            self.assertIn(event["timestamp_perf_ns"], window.flips)
            self.assertLessEqual(event["requested_timestamp_perf_ns"], event["timestamp_perf_ns"])
        definitions, _ = load_task_event_definitions("active_foraging")
        for name, code in (("onset_cue_pressed", 128), ("onset_cue_reset", 129)):
            self.assertEqual(definitions[name].code, code)
            self.assertEqual(definitions[name].default_type, "frame_flip")

    def test_choice_waits_after_100_ms_but_allows_200_ms_dropout_and_rejects_longer_break(self):
        for profile in ("active_foraging", "match2cue"):
            for release_length in (.15, .2, .22):
                for memory in (False, True):
                    with self.subTest(profile=profile, release_length=release_length, memory=memory):
                        # Dot onset is 50 ms, choice would normally open at
                        # 150 ms (non-memory) or 250 ms (memory).
                        missing_start = .14 if memory else .04

                        def setup(clock, window, mouse):
                            mouse.getPressed.side_effect = lambda **kw: (
                                (not missing_start <= (clock.ns - window.anchor_ns) / 1e9
                                 < missing_start + release_length, False, False), (0, 0, 0)
                            )

                        result, events, metadata, _, window, _ = self.present(
                            hold_cue=True, setup_mouse=setup, stop_after_s=2,
                            event_profile=profile, sequential=False, memory=memory, gated=False,
                        )
                        self.assertEqual(result, (False, None))
                        choices = [event for event in events if event["event"] == "choice_start"]
                        if release_length <= .2:
                            self.assertEqual(len(choices), 1)
                            self.assertGreaterEqual((choices[0]["timestamp_perf_ns"] - window.anchor_ns) / 1e9,
                                                    missing_start + release_length)
                            self.assertNotIn("initiation_cue_released", metadata)
                        else:
                            self.assertFalse(choices)
                            self.assertTrue(metadata["initiation_cue_released"])

    def test_choice_can_open_with_recent_evidence_but_never_at_an_outside_position(self):
        for outside in (False, True):
            with self.subTest(outside=outside):
                def setup(clock, window, mouse):
                    mouse.getPressed.side_effect = lambda **kw: (
                        (outside or clock.ns - window.anchor_ns < 80_000_000, False, False), (0, 0, 0)
                    )
                    mouse.getPos.side_effect = lambda: (
                        (100, 100) if outside and clock.ns - window.anchor_ns >= 80_000_000 else (0, 0)
                    )

                _, events, metadata, _, window, _ = self.present(
                    hold_cue=True, setup_mouse=setup, stop_after_s=1,
                    sequential=False, memory=False, gated=False,
                )
                choices = [e for e in events if e["event"] == "choice_start"]
                if outside:
                    self.assertFalse(choices)
                    self.assertTrue(metadata["initiation_cue_released"])
                else:
                    self.assertEqual(len(choices), 1)
                    self.assertEqual(choices[0]["timestamp_perf_ns"] - window.anchor_ns, 150_000_000)
                    self.assertNotIn("initiation_cue_released", metadata)

    def test_off_cue_contact_before_initiation_waits_for_cue_for_all_rotations(self):
        for rotation, x in itertools.product((0, 90, 180, 270), (300, 900)):
            with self.subTest(rotation=rotation, x=x):
                def setup(clock, window, mouse):
                    mouse.getPressed.side_effect = lambda **kw: ((True, False, False), (0, 0, 0))
                    mouse.getPos.return_value = ParticipantView(rotation).to_native((x, 0))

                result, events, metadata, _, _, _ = self.present(
                    hold_cue=True, setup_mouse=setup, rotation=rotation, stop_after_s=.4,
                )
                self.assertEqual(result, (True, None))  # Exit only at the simulated Escape.
                self.assertNotIn("cue_touch", [event["event"] for event in events])
                self.assertNotIn("initiation_cue_released", metadata)

    def test_off_cue_contact_uses_normal_hold_grace_in_every_pre_choice_phase(self):
        phases = (
            ("initiation", .12, {"hold_cue_to_init_time_s": .3}),
            ("dot", .12, {}),
            ("stimulus", .22, {}),
            ("inter_stimulus", .32, {}),
            ("choice_delay", .62, {"choice_delay": .2}),
            ("match_cue", .12, {"event_profile": "match2cue", "pre_options_cue_duration": .2,
                                 "pre_options_delay": .15, "detect_pre_options_cue_touch": True}),
            ("match_delay", .32, {"event_profile": "match2cue", "pre_options_cue_duration": .2,
                                   "pre_options_delay": .15}),
        )
        for buffered, x, recovery_s in itertools.product((False, True), (300, 900), (.10, .12, .15, None)):
            for phase, touch_s, options in phases:
                with self.subTest(phase=phase, buffered=buffered, x=x, recovery_s=recovery_s):
                    def setup(clock, window, mouse):
                        cue_mouse_with_stray_touch(
                            clock, window, mouse, touch_s=touch_s, position=(x, 0),
                            return_s=None if recovery_s is None else touch_s + recovery_s,
                            buffered=buffered,
                        )

                    result, events, metadata, _, _, _ = self.present(
                        hold_cue=True, setup_mouse=setup, stop_after_s=2, gated=False, **options,
                    )
                    self.assertEqual(result, (False, None))
                    self.assertNotIn("option_touch", [event["event"] for event in events])
                    if recovery_s is not None and recovery_s <= .12:
                        self.assertNotIn("initiation_cue_released", metadata)
                        self.assertIn("choice_start", [event["event"] for event in events])
                    else:
                        self.assertEqual(metadata["initiation_cue_release_reason"], "contact_lost")
                        self.assertNotIn("choice_start", [event["event"] for event in events])
                        release_delay_ns = (metadata["gray_flip_perf_ns"]
                                            - metadata["initiation_cue_release_perf_ns"])
                        self.assertGreaterEqual(release_delay_ns, 200_000_000)
                        self.assertLess(release_delay_ns, 250_000_000)

    def test_buffered_touch_across_choice_flip_uses_event_time_without_delaying_choice(self):
        for touch_s in (.148, .15, .152):
            with self.subTest(touch_s=touch_s):
                def setup(clock, window, mouse):
                    cue_mouse_with_stray_touch(clock, window, mouse, touch_s=touch_s, position=(900, 0))

                result, events, metadata, _, window, _ = self.present(
                    hold_cue=True, setup_mouse=setup, stop_after_s=2, num_options=6,
                    sequential=False, memory=False, gated=False,
                )
                self.assertFalse(result[0])
                choice = next(event for event in events if event["event"] == "choice_start")
                self.assertEqual(choice["timestamp_perf_ns"] - window.anchor_ns, 150_000_000)
                self.assertNotIn("initiation_cue_released", metadata)
                if touch_s >= .15:
                    self.assertEqual(result[1]["chosen_index"], 6)
                else:
                    self.assertIsNone(result[1])
                    self.assertNotIn("option_touch", [event["event"] for event in events])
                    self.assertEqual(metadata["gray_flip_perf_ns"] - choice["timestamp_perf_ns"], 100_000_000)

    def test_recontact_before_gap_deadline_survives_a_late_input_poll(self):
        for press_s, timestamp_valid, valid_hold in ((.1, True, True), (.5, True, False), (.1, False, False)):
            with self.subTest(press_s=press_s, timestamp_valid=timestamp_valid):
                def setup(clock, window, mouse):
                    reset_ns = [window.anchor_ns]
                    stalled = []
                    mouse.clickReset.side_effect = lambda: reset_ns.__setitem__(0, clock.ns)

                    def buttons(**kwargs):
                        elapsed_s = (clock.ns - window.anchor_ns) / 1e9
                        if elapsed_s >= .08 and not stalled:
                            stalled.append(True)
                            clock.ns += 500_000_000
                            press_ns = window.anchor_ns + round(press_s * 1e9)
                            press_time = (press_ns - reset_ns[0]) / 1e9 if timestamp_valid else 0
                            return ((True, False, False), (press_time, 0, 0))
                        return ((elapsed_s < .04 or bool(stalled), False, False), (0, 0, 0))

                    mouse.getPressed.side_effect = buttons

                result, events, metadata, _, _, _ = self.present(
                    hold_cue=True, setup_mouse=setup, stop_after_s=2,
                    sequential=False, memory=False, gated=False,
                )
                self.assertEqual(result, (False, None))
                self.assertEqual("choice_start" in [event["event"] for event in events], valid_hold)
                self.assertEqual(metadata.get("initiation_cue_released", False), not valid_hold)

    def test_delayed_pre_choice_touch_does_not_fail_hold_or_count_as_choice(self):
        def setup(clock, window, mouse):
            reset_ns = [window.anchor_ns]
            sent = []
            position = [(0, 0)]
            mouse.clickReset.side_effect = lambda: reset_ns.__setitem__(0, clock.ns)
            mouse.getPos.side_effect = lambda: position[0]

            def buttons(**kwargs):
                if clock.ns - window.anchor_ns >= 150_000_000 and not sent:
                    sent.append(True)
                    position[0] = (900, 0)
                    press_ns = window.anchor_ns + 80_000_000
                    return ((False, False, False), ((press_ns - reset_ns[0]) / 1e9, 0, 0))
                position[0] = (0, 0)
                return ((True, False, False), (0, 0, 0))

            mouse.getPressed.side_effect = buttons

        result, events, metadata, _, window, _ = self.present(
            hold_cue=True, setup_mouse=setup, stop_after_s=2, num_options=6,
            sequential=False, memory=False, gated=False,
        )
        self.assertEqual(result, (False, None))
        choice = next(event for event in events if event["event"] == "choice_start")
        self.assertEqual(choice["timestamp_perf_ns"] - window.anchor_ns, 150_000_000)
        self.assertNotIn("initiation_cue_released", metadata)
        self.assertNotIn("option_touch", [event["event"] for event in events])

    def test_buffered_hold_recovery_survives_a_late_poll_without_crediting_stale_contact(self):
        for press_s, valid in ((.15, True), (.27, False)):
            with self.subTest(press_s=press_s):
                def setup(clock, window, mouse):
                    reset_ns = [window.anchor_ns]
                    stalled = []
                    mouse.clickReset.side_effect = lambda: reset_ns.__setitem__(0, clock.ns)

                    def buttons(**kwargs):
                        elapsed_s = (clock.ns - window.anchor_ns) / 1e9
                        if elapsed_s >= .08 and not stalled:
                            stalled.append(True)
                            clock.ns = window.anchor_ns + 300_000_000
                            press_ns = window.anchor_ns + round(press_s * 1e9)
                            return ((False, False, False), ((press_ns - reset_ns[0]) / 1e9, 0, 0))
                        return ((elapsed_s < .05 or elapsed_s >= .32, False, False), (0, 0, 0))

                    mouse.getPressed.side_effect = buttons

                _, events, metadata, _, window, _ = self.present(
                    hold_cue=True, hold_cue_to_init_time_s=.1, setup_mouse=setup, stop_after_s=2,
                    sequential=False, memory=False, gated=False,
                )
                self.assertEqual(metadata.get("initiation_cue_released", False), not valid)
                dots = [event for event in events if event["event"] == "options_dot"]
                self.assertEqual(bool(dots), valid)
                if valid:
                    self.assertGreaterEqual(dots[0]["timestamp_perf_ns"] - window.anchor_ns, 320_000_000)

    def test_touch_buffered_during_choice_closing_flip_is_not_lost_or_counted_after_choice(self):
        for sequential, memory, gated, offset_ns in itertools.product(
            (False, True), (False, True), (False, True), (-1_000_000, 0, 1_000_000),
        ):
            with self.subTest(sequential=sequential, memory=memory, gated=gated, offset_ns=offset_ns):
                choice_times = []

                def setup(clock, window, mouse):
                    reset_ns = [window.anchor_ns]
                    sent = []
                    position = [(0, 0)]
                    mouse.clickReset.side_effect = lambda: reset_ns.__setitem__(0, clock.ns)
                    mouse.getPos.side_effect = lambda: position[0]

                    def buttons(**kwargs):
                        if choice_times and clock.ns >= choice_times[0] + 100_000_000 and not sent:
                            sent.append(True)
                            clock.ns += 2_000_000  # Event delivery follows the closing flip.
                            position[0] = (-100, 0)
                            press_ns = choice_times[0] + 100_000_000 + offset_ns
                            return ((False, False, False), ((press_ns - reset_ns[0]) / 1e9, 0, 0))
                        return ((bool(window.flips and not choice_times), False, False), (0, 0, 0))

                    mouse.getPressed.side_effect = buttons

                result, events, metadata, _, _, _ = self.present(
                    hold_cue=True, setup_mouse=setup, stop_after_s=3,
                    sequential=sequential, memory=memory, gated=gated, accepted_after=.02, isi=.05,
                    choice_delay=.45 if sequential or memory else None,
                    on_choice_start=lambda: choice_times.append(time.perf_counter_ns()),
                )
                self.assertFalse(result[0])
                self.assertEqual(metadata["gray_flip_perf_ns"] - choice_times[0], 100_000_000)
                self.assertNotIn("initiation_cue_released", metadata)
                if offset_ns < 0:
                    self.assertEqual(result[1]["chosen_index"], 1)
                    touch = next(event for event in events if event["event"] == "option_touch")
                    self.assertEqual(touch["timestamp_perf_ns"], choice_times[0] + 99_000_000)
                else:
                    self.assertIsNone(result[1])
                    self.assertNotIn("option_touch", [event["event"] for event in events])

    def test_valid_hold_jitter_preserves_flip_and_event_timing_in_all_modes(self):
        combinations = itertools.product((False, True), (False, True), (False, True),
                                         (0, 90, 180, 270), ("active_foraging", "match2cue"))
        for sequential, memory, gated, rotation, profile in combinations:
            with self.subTest(sequential=sequential, memory=memory, gated=gated,
                              rotation=rotation, profile=profile):
                schedules = []
                for jitter in (False, True):
                    choice_times = []

                    def setup(clock, window, mouse):
                        def buttons(**kwargs):
                            elapsed_s = (clock.ns - window.anchor_ns) / 1e9
                            missing = jitter and .04 <= elapsed_s % .1 < .048
                            return ((not missing and not choice_times, False, False), (0, 0, 0))

                        mouse.getPressed.side_effect = buttons
                        mouse.getPos.side_effect = lambda: ParticipantView(rotation).to_native(
                            (11, 0) if jitter and clock.ns - window.anchor_ns >= 40_000_000 else (0, 0)
                        )

                    result, events, metadata, _, window, _ = self.present(
                        hold_cue=True, setup_mouse=setup, stop_after_s=3, hold_cue_to_init_time_s=.1,
                        sequential=sequential, memory=memory, gated=gated, rotation=rotation,
                        event_profile=profile, accepted_after=.02,
                        pre_options_cue_duration=.05 if profile == "match2cue" else 0,
                        pre_options_delay=.05 if profile == "match2cue" else 0,
                        detect_pre_options_cue_touch=profile == "match2cue",
                        choice_delay=.05 if sequential or memory else None,
                        on_choice_start=lambda: choice_times.append(time.perf_counter_ns()),
                    )
                    self.assertEqual(result, (False, None))
                    self.assertNotIn("initiation_cue_released", metadata)
                    self.assertEqual(len(choice_times), 1)
                    event_times = [(event["event"], event["timestamp_perf_ns"]) for event in events
                                   if event["event"] in {"cue_touch", "choice_start"}]
                    schedules.append((window.flips, event_times, choice_times))
                self.assertEqual(schedules[0], schedules[1])

    def test_one_match_cue_contact_updates_hold_and_touch_detection(self):
        def setup(clock, window, mouse):
            reset_ns = [window.anchor_ns]
            companion = []
            mouse.clickReset.side_effect = lambda: reset_ns.__setitem__(0, clock.ns)

            def buttons(**kwargs):
                elapsed_s = (clock.ns - window.anchor_ns) / 1e9
                if elapsed_s >= .09 and not companion:
                    companion.append(clock.ns)
                    press_ns = window.anchor_ns + 90_000_000
                    return ((False, False, False), ((press_ns - reset_ns[0]) / 1e9, 0, 0))
                return ((elapsed_s < .06 or elapsed_s >= .28, False, False), (0, 0, 0))

            mouse.getPressed.side_effect = buttons

        result, events, metadata, _, _, _ = self.present(
            hold_cue=True, setup_mouse=setup, stop_after_s=2, event_profile="match2cue",
            pre_options_cue_duration=.5, detect_pre_options_cue_touch=True,
            sequential=False, memory=False, gated=False,
        )
        self.assertEqual(result, (False, None))
        self.assertIn("match_cue_touch", [event["event"] for event in events])
        self.assertIn("choice_start", [event["event"] for event in events])
        self.assertNotIn("initiation_cue_released", metadata)

    def test_buffered_choice_touch_keeps_press_timestamp_in_event_and_attempt_log(self):
        messages = Mock()
        _, events, _, _, window, _ = self.present(
            sequential=False, memory=False, choice_time=0.4, accepted_after=0.02,
            buffered_touch=(0.25, 0.20), msg_logger=messages,
        )
        press_ns = window.flips[0] + 200_000_000
        touch = next(event for event in events if event["event"] == "option_touch")
        self.assertEqual(touch["timestamp_perf_ns"], press_ns)
        attempts = [call for call in messages.log.call_args_list if call.args[1].startswith("choice_touch_attempt ")]
        self.assertEqual(len(attempts), 1)
        self.assertEqual(attempts[0].kwargs["timestamp_perf_ns"], press_ns)

    def test_late_fixation_does_not_rescue_initial_timeout(self):
        for sequential in (False, True):
            with self.subTest(sequential=sequential):
                result, events, metadata, gate, window, _ = self.present(
                    sequential=sequential, memory=False,
                    accepted_after=0.3, timeout=0.25, choice_time=0.5,
                )
                self.assertEqual(result, (False, None))
                self.assertTrue(metadata["saccade_timeout"])
                self.assertNotIn("fixation_accepted", [event["event"] for event in events])
                self.assertEqual(window.scenes, [(), ()])
                self.assertTrue(gate.stopped)

    def test_simultaneous_timeout_is_satisfied_once_and_not_rearmed_by_gaze_loss(self):
        for memory in (False, True):
            with self.subTest(memory=memory):
                result, events, metadata, gate, _, _ = self.present(
                    sequential=False, memory=memory, timeout=0.1,
                    duration=0.1, choice_time=0.4,
                    schedule=[(0.02, 1), (0.16, None), (0.29, 2)],
                )
                self.assertEqual(result, (False, None))
                self.assertFalse(metadata.get("saccade_timeout"))
                names = [event["event"] for event in events]
                self.assertEqual(names.count("fixation_accepted"), 2)
                self.assertIn("choice_start", names)
                self.assertNotIn("saccade_timeout", names)
                if not memory:
                    self.assertIn("option_2_on", names)
                choice = next(event for event in events if event["event"] == "choice_start")
                self.assertAlmostEqual((metadata["gray_flip_perf_ns"] - choice["timestamp_perf_ns"]) / 1e9, 0.4, places=8)
                self.assertTrue(gate.stopped)

    def test_null_timeout_allows_fixation_after_an_indefinite_wait(self):
        for sequential, memory in ((True, False), (False, True)):
            with self.subTest(sequential=sequential, memory=memory):
                result, events, metadata, gate, _, _ = self.present(
                    sequential=sequential, memory=memory,
                    timeout=None, accepted_after=1.5,
                )
                self.assertEqual(result, (False, None))
                self.assertFalse(metadata.get("saccade_timeout"))
                self.assertEqual([event["event"] for event in events].count("fixation_accepted"), 2 if sequential else 1)
                self.assertTrue(gate.stopped)

    def test_nonmemory_choice_ends_on_time_even_without_any_fixation(self):
        for timeout in (None, 0.3, 1.0):
            with self.subTest(timeout=timeout):
                result, events, metadata, gate, window, _ = self.present(
                    sequential=False, memory=False, accepted_after=None,
                    choice_time=0.3, timeout=timeout,
                )
                self.assertEqual(result, (False, None))
                self.assertFalse(metadata.get("saccade_timeout"))
                names = [event["event"] for event in events]
                self.assertNotIn("fixation_accepted", names)
                self.assertNotIn("saccade_timeout", names)
                choice = next(event for event in events if event["event"] == "choice_start")
                dots = next(event for event in events if event["event"] == "options_dot")
                self.assertEqual(choice["timestamp_perf_ns"], dots["timestamp_perf_ns"])
                self.assertAlmostEqual((metadata["gray_flip_perf_ns"] - dots["timestamp_perf_ns"]) / 1e9, 0.3, places=8)
                self.assertEqual(window.scenes, [(), ()])
                self.assertTrue(gate.stopped)

    def test_late_first_fixation_does_not_extend_nonmemory_choice(self):
        _, events, metadata, _, window, _ = self.present(
            sequential=False, memory=False, accepted_after=0.25,
            choice_time=0.3, timeout=None,
        )
        choice = next(event for event in events if event["event"] == "choice_start")
        reveal = next(event for event in events if event["event"] == "option_1_on")
        self.assertGreaterEqual(reveal["timestamp_perf_ns"] - choice["timestamp_perf_ns"], 250_000_000)
        self.assertAlmostEqual((metadata["gray_flip_perf_ns"] - choice["timestamp_perf_ns"]) / 1e9, 0.3, places=8)
        self.assertEqual(window.scenes, [(), ((-100, 0),), ()])

    def test_final_refresh_gaze_changes_do_not_delay_choice_clear(self):
        cases = (
            ([(0.29, 1)], [(), ()]),
            ([(0.02, 1), (0.29, None)], [(), ((-100, 0),), ()]),
        )
        for schedule, expected_scenes in cases:
            with self.subTest(schedule=schedule):
                result, events, metadata, _, window, _ = self.present(
                    sequential=False, memory=False, schedule=schedule,
                    choice_time=0.3, timeout=None,
                )
                self.assertEqual(result, (False, None))
                choice = next(event for event in events if event["event"] == "choice_start")
                self.assertAlmostEqual((metadata["gray_flip_perf_ns"] - choice["timestamp_perf_ns"]) / 1e9, 0.3, places=8)
                self.assertEqual(window.scenes, expected_scenes)

    def test_timeout_inside_final_refresh_is_not_mistaken_for_normal_choice_end(self):
        result, events, metadata, _, window, _ = self.present(
            sequential=False, memory=False, accepted_after=None,
            choice_time=0.1, timeout=0.099,
        )
        self.assertEqual(result, (False, None))
        self.assertTrue(metadata["saccade_timeout"])
        dots = next(event for event in events if event["event"] == "options_dot")
        timeout = next(event for event in events if event["event"] == "saccade_timeout")
        self.assertAlmostEqual((timeout["timestamp_perf_ns"] - dots["timestamp_perf_ns"]) / 1e9, 0.099, delta=0.002)
        self.assertEqual(window.scenes, [(), ()])

    def test_expired_choice_wins_over_equal_or_later_timeout_after_a_delayed_poll(self):
        for timeout in (0.3, 0.5):
            with self.subTest(timeout=timeout):
                delayed = []

                def delay_once(window, *, deadline_perf_s=None):
                    if not delayed and window.clock.ns - window.flips[0] >= 50_000_000:
                        window.clock.ns += 1_000_000_000
                        delayed.append(True)

                result, events, metadata, _, _, _ = self.present(
                    sequential=False, memory=False, accepted_after=None,
                    choice_time=0.3, timeout=timeout, sync_service=delay_once,
                )
                self.assertTrue(delayed)
                self.assertEqual(result, (False, None))
                self.assertFalse(metadata.get("saccade_timeout"))
                self.assertNotIn("saccade_timeout", [event["event"] for event in events])

    def test_nonmemory_dot_choice_is_rejected_until_an_option_has_flipped(self):
        for click_after in (0, 0.05):
            with self.subTest(click_after=click_after):
                result, events, metadata, _, window, _ = self.present(
                    sequential=False, memory=False, accepted_after=None,
                    choice_time=0.3, timeout=None, click_after=click_after,
                )
                self.assertEqual(result, (False, None))
                self.assertNotIn("fixation_accepted", [event["event"] for event in events])
                self.assertNotIn("option_touch", [event["event"] for event in events])
                self.assertEqual(window.scenes, [(), ()])
                self.assertAlmostEqual((metadata["gray_flip_perf_ns"] - window.flips[0]) / 1e9, 0.3, places=8)

    def test_held_early_touch_does_not_become_a_choice_after_reveal(self):
        result, events, _, _, _, _ = self.present(
            sequential=False, memory=False, accepted_after=0.12,
            choice_time=0.3, timeout=None, click_after=0.05,
        )
        self.assertEqual(result, (False, None))
        self.assertIn("option_1_on", [e["event"] for e in events])
        self.assertNotIn("option_touch", [e["event"] for e in events])

    def test_fresh_touch_after_reveal_succeeds_after_an_early_rejected_touch(self):
        result, events, _, _, _, _ = self.present(
            sequential=False, memory=False, accepted_after=0.12,
            choice_time=0.3, timeout=None, click_intervals=[(0.05, 0.07), (0.20, 0.22)],
        )
        self.assertEqual(result[1]["chosen_index"], 1)
        self.assertAlmostEqual(result[1]["reaction_time_s"], 0.2, delta=0.002)
        self.assertEqual([e["event"] for e in events].count("option_touch"), 1)

    def test_buffered_pre_reveal_touch_is_rejected_when_polled_after_reveal(self):
        result, events, _, _, _, _ = self.present(
            sequential=False, memory=False, accepted_after=0.02,
            choice_time=0.3, timeout=None, buffered_touch=(0.12, 0.09),
        )
        self.assertEqual(result, (False, None))
        self.assertIn("option_1_on", [e["event"] for e in events])
        self.assertNotIn("option_touch", [e["event"] for e in events])

    def test_fixation_acceptance_alone_does_not_unlock_choices_before_actual_reveal(self):
        result, events, _, _, _, _ = self.present(
            sequential=False, memory=False, accepted_after=0.02,
            isi=0.2, choice_time=0.3, timeout=None, click_intervals=[(0.05, 0.07)],
        )
        self.assertEqual(result, (False, None))
        self.assertIn("fixation_accepted", [e["event"] for e in events])
        self.assertIn("option_1_on", [e["event"] for e in events])
        self.assertNotIn("option_touch", [e["event"] for e in events])

    def test_any_option_is_selectable_after_one_reveal_and_status_persists_after_hiding(self):
        result, events, _, _, window, preview = self.present(
            sequential=False, memory=False, schedule=[(0.02, 1), (0.14, None)],
            choice_time=0.3, timeout=None, click_after=0.2, click_index=2,
        )
        self.assertEqual(result[1]["chosen_index"], 2)
        self.assertNotIn("option_2_on", [e["event"] for e in events])
        scenes = [c.kwargs for c in preview.show_static_scene.call_args_list]
        option_scenes = [s for s in scenes if "overlay_dots" in s]
        self.assertTrue(option_scenes)
        for scene in option_scenes:
            self.assertEqual(len(scene["images"]), 2)
            self.assertEqual([b["color"] for b in scene["hit_boxes"]], [[60, 180, 75], [220, 60, 60]])
        self.assertEqual(len(option_scenes[0]["overlay_dots"]), 2)
        self.assertEqual(option_scenes[0]["status_boxes"], [])
        self.assertEqual([d["pos"] for d in option_scenes[1]["overlay_dots"]], [(100.0, 0.0)])
        self.assertEqual(option_scenes[1]["status_boxes"][0]["color"], (50, 130, 255))
        chosen = option_scenes[-1]
        self.assertEqual(len(chosen["overlay_dots"]), 2)
        self.assertEqual([b["color"] for b in chosen["status_boxes"]], [(50, 130, 255), (180, 80, 255)])
        for status in chosen["status_boxes"]:
            reward = next(b for b in chosen["hit_boxes"] if tuple(b["pos"]) == tuple(status["pos"]))
            self.assertTrue(all(a > b for a, b in zip(status["size"], reward["size"])))
        self.assertEqual(scenes[-1]["images"], [])
        self.assertEqual(window.scenes, [(), ((-100, 0),), (), ()])

    def test_preview_visibility_matches_each_main_flip_in_all_presentation_modes(self):
        for sequential in (False, True):
            for memory in (False, True):
                for gated in (False, True):
                    with self.subTest(sequential=sequential, memory=memory, gated=gated):
                        _, _, _, _, window, preview = self.present(
                            sequential=sequential, memory=memory, gated=gated,
                            accepted_after=0.02, choice_time=0.3,
                        )
                        scenes = [c.kwargs for c in preview.show_static_scene.call_args_list]
                        self.assertEqual(len(scenes), len(window.scenes))
                        revealed = set()
                        for main_images, scene in zip(window.scenes, scenes):
                            if "overlay_dots" not in scene:
                                self.assertEqual(main_images, ())
                                continue
                            identities = {tuple(i["pos"]) for i in scene["images"]}
                            hidden = {tuple(d["pos"]) for d in scene["overlay_dots"]}
                            self.assertEqual(identities - hidden, set(main_images))
                            self.assertEqual(len(scene["hit_boxes"]), 2)
                            revealed.update(main_images)
                            self.assertEqual({tuple(b["pos"]) for b in scene["status_boxes"]}, revealed)

    def test_choices_remain_available_after_reveal_in_all_presentation_modes(self):
        for sequential in (False, True):
            for memory in (False, True):
                for gated in (False, True):
                    with self.subTest(sequential=sequential, memory=memory, gated=gated):
                        result, events, _, _, _, preview = self.present(
                            sequential=sequential, memory=memory, gated=gated,
                            accepted_after=0.02, choice_time=1.0, click_after=0.65,
                        )
                        self.assertEqual(result[1]["chosen_index"], 1)
                        touch = next(e for e in events if e["event"] == "option_touch")
                        first = next(e for e in events if e["event"] in ["option_1_on", "options_on"])
                        self.assertGreaterEqual(touch["timestamp_perf_ns"], first["timestamp_perf_ns"])
                        self.assertTrue(any(
                            b["color"] == (180, 80, 255)
                            for c in preview.show_static_scene.call_args_list
                            for b in c.kwargs.get("status_boxes", [])
                        ))

    def test_on_time_saccade_allows_fixation_criterion_to_finish_after_deadline(self):
        for sequential, memory in ((True, True), (False, False), (False, True)):
            with self.subTest(sequential=sequential, memory=memory):
                result, events, metadata, gate, _, _ = self.present(
                    sequential=sequential, memory=memory, accepted_after=0.2,
                    arrival_after=0.08, timeout=0.1, choice_time=0.4,
                )
                self.assertEqual(result, (False, None))
                self.assertFalse(metadata.get("saccade_timeout"))
                self.assertEqual([event["event"] for event in events].count("fixation_accepted"), 2 if sequential else 1)
                self.assertTrue(gate.stopped)

    def test_each_new_sequential_dot_restarts_the_saccade_deadline(self):
        def reached(gate, deadline_perf_s):
            return len(gate.starts) == 1

        def accepted(gate, *, now_s):
            return 1 if len(gate.starts) == 1 and now_s - gate.onset_s >= 0.02 else None

        with patch.object(Gate, "reached_dot_before", reached), patch.object(Gate, "status", accepted):
            result, events, metadata, gate, _, _ = self.present(timeout=0.15)
        self.assertEqual(result, (False, None))
        self.assertTrue(metadata["saccade_timeout"])
        self.assertEqual(len(gate.starts), 2)
        second_dot = next(event for event in events if event["event"] == "option_2_dot")
        timeout = next(event for event in events if event["event"] == "saccade_timeout")
        self.assertAlmostEqual((timeout["timestamp_perf_ns"] - second_dot["timestamp_perf_ns"]) / 1e9, 0.15, delta=0.002)
        self.assertNotIn("option_2_on", [event["event"] for event in events])

    def test_optional_later_dot_skips_to_choice_without_revealing_or_aborting(self):
        for memory in (False, True):
            for isi, timeout in ((0.1, 0.15), (0.2, 0.05)):
                with self.subTest(memory=memory, isi=isi, timeout=timeout):
                    messages, choice_callback = Mock(), Mock()
                    result, events, metadata, gate, window, preview = self.present(
                        memory=memory, accepted_after=(0.02, None), timeout=timeout, isi=isi,
                        require_saccade_to_all_options=False, msg_logger=messages,
                        on_choice_start=choice_callback, hold_cue=True,
                    )
                    self.assertEqual(result, (False, None))
                    self.assertFalse(metadata.get("saccade_timeout"))
                    names = [event["event"] for event in events]
                    self.assertIn("option_1_on", names)
                    self.assertNotIn("option_2_on", names)
                    self.assertNotIn("saccade_timeout", names)
                    self.assertEqual(names.count("fixation_accepted"), 1)
                    choice_callback.assert_called_once_with()
                    dot = next(event for event in events if event["event"] == "option_2_dot")
                    choice = next(event for event in events if event["event"] == "choice_start")
                    elapsed = (choice["timestamp_perf_ns"] - dot["timestamp_perf_ns"]) / 1e9
                    self.assertGreaterEqual(elapsed, max(isi, timeout) - 1e-9)
                    self.assertLess(elapsed, max(isi, timeout) + 1 / 60 + 1e-9)
                    self.assertFalse(any((100, 0) in scene for scene in window.scenes))
                    self.assertEqual(metadata["main_display_transition_misses"], 0)
                    self.assertTrue(gate.stopped)
                    self.assertEqual(len(gate.starts), 2)
                    self.assertTrue(any("option_skipped trial_num=3 option_index=2" in call.args[1]
                                        for call in messages.log.call_args_list))
                    self.assertTrue(any(
                        (100.0, 0.0) in [tuple(dot["pos"]) for dot in call.kwargs.get("overlay_dots", [])]
                        for call in preview.show_static_scene.call_args_list
                    ))

    def test_optional_skip_continues_to_later_options_and_still_requires_the_first(self):
        for memory in (False, True):
            with self.subTest(memory=memory):
                result, events, metadata, gate, window, _ = self.present(
                    memory=memory, accepted_after=(0.02, None, 0.02), num_options=3,
                    timeout=0.15, require_saccade_to_all_options=False,
                )
                self.assertEqual(result, (False, None))
                self.assertFalse(metadata.get("saccade_timeout"))
                names = [event["event"] for event in events]
                self.assertIn("option_1_on", names)
                self.assertIn("option_3_on", names)
                self.assertNotIn("option_2_on", names)
                self.assertFalse(any((100, 0) in scene for scene in window.scenes))
                self.assertEqual(len(gate.starts), 3)
        _, events, metadata, gate, _, _ = self.present(
            accepted_after=None, timeout=0.05, require_saccade_to_all_options=False,
        )
        self.assertTrue(metadata["saccade_timeout"])
        self.assertNotIn("choice_start", [event["event"] for event in events])
        self.assertEqual(len(gate.starts), 1)

    def test_optional_gaze_wait_is_bounded_even_after_a_brief_arrival(self):
        for second_acceptance, revealed in ((0.04, True), (0.2, False), (None, False)):
            with self.subTest(second_acceptance=second_acceptance):
                _, events, metadata, _, _, _ = self.present(
                    accepted_after=(0.02, second_acceptance), arrival_after=(0.01, 0.01),
                    timeout=0.1, require_saccade_to_all_options=False,
                )
                names = [event["event"] for event in events]
                self.assertEqual("option_2_on" in names, revealed)
                self.assertIn("choice_start", names)
                self.assertFalse(metadata.get("saccade_timeout"))

    def test_skipped_sequential_option_remains_selectable_without_being_revealed(self):
        for memory in (False, True):
            with self.subTest(memory=memory):
                result, events, _, _, window, _ = self.present(
                    memory=memory, accepted_after=(0.02, None), timeout=0.15,
                    choice_time=0.3, require_saccade_to_all_options=False,
                    click_after=0.55, click_index=2,
                )
                self.assertEqual(result[1]["chosen_index"], 2)
                self.assertNotIn("option_2_on", [event["event"] for event in events])
                self.assertFalse(any((100, 0) in scene for scene in window.scenes))

    def test_null_timeout_allows_long_gaze_loss_during_simultaneous_choice(self):
        result, events, metadata, _, window, _ = self.present(
            sequential=False, memory=False, timeout=None, choice_time=0.4,
            schedule=[(0.02, 1), (0.14, None)],
        )
        self.assertEqual(result, (False, None))
        self.assertFalse(metadata.get("saccade_timeout"))
        self.assertEqual(window.scenes, [(), ((-100, 0),), (), ()])
        choice = next(event for event in events if event["event"] == "choice_start")
        self.assertAlmostEqual((metadata["gray_flip_perf_ns"] - choice["timestamp_perf_ns"]) / 1e9, 0.4, places=8)

    def test_steady_simultaneous_choice_leaves_headroom_for_sync_swaps_and_clears_preview(self):
        sync_swaps = []

        def service_sync(window, *, deadline_perf_s=None):
            # A pending sync inversion becomes due after choice has opened.
            # Like SyncDisplay, require one refresh of headroom and preserve
            # both the currently visible scene and any prepared next scene.
            now = window.clock.seconds()
            due = window.flips[0] / 1e9 + 0.2
            if sync_swaps or now < due or not window.scenes[-1]:
                return
            if deadline_perf_s is None or deadline_perf_s - now <= 1 / 60:
                return
            headroom = deadline_perf_s - now
            pending = list(window.pending_images)
            window.pending_images[:] = window.scenes[-1]
            window.flip()
            window.pending_images[:] = pending
            sync_swaps.append((window.clock.ns, headroom))

        result, events, metadata, _, window, preview = self.present(
            sequential=False, memory=False, accepted_after=0.02,
            choice_time=0.3, sync_service=service_sync,
        )
        self.assertEqual(result, (False, None))
        self.assertEqual(len(sync_swaps), 1)
        self.assertGreater(sync_swaps[0][1], 1 / 60)
        choice = next(event for event in events if event["event"] == "choice_start")
        self.assertGreater(sync_swaps[0][0], choice["timestamp_perf_ns"])
        self.assertLess(sync_swaps[0][0], metadata["gray_flip_perf_ns"])
        self.assertAlmostEqual((metadata["gray_flip_perf_ns"] - choice["timestamp_perf_ns"]) / 1e9, 0.3, places=8)
        self.assertEqual(window.scenes, [(), ((-100, 0),), ((-100, 0),), ()])
        final_preview = preview.show_static_scene.call_args.kwargs
        self.assertEqual(final_preview["images"], [])
        self.assertEqual(final_preview["dots"], [])
        self.assertEqual(final_preview["circles"], [])

    def test_presenter_events_are_validated_and_written_by_the_real_event_logger(self):
        cases = (
            ({}, {"fixation_accepted": ("205", "interaction"),
                  "option_1_on": ("1101", "frame_flip"), "option_2_on": ("1102", "frame_flip")}),
            ({"accepted_after": None, "timeout": 0.25},
             {"saccade_timeout": ("206", "interaction")}),
            ({"schedule": [(0.02, 1), (0.14, None)]},
             {"fixation_broken": ("207", "interaction"), "option_1_off": ("1201", "frame_flip")}),
            ({"sequential": False, "memory": False, "choice_time": 0.3,
              "schedule": [(0.02, 1), (0.14, None), (0.20, 2)]},
             {"fixation_accepted": ("205", "interaction"),
              "option_1_off": ("1201", "frame_flip"), "option_2_on": ("1102", "frame_flip"),
              "option_2_off": ("1202", "frame_flip")}),
            ({"sequential": False, "memory": False, "choice_time": 0.3,
              "schedule": [(0.02, 1), (0.14, None), (0.20, 1)]},
             {"option_1_on": ("1101", "frame_flip"), "option_1_off": ("1201", "frame_flip")}),
        )
        for options, expected in cases:
            with self.subTest(options=options), tempfile.TemporaryDirectory() as tmp:
                definitions, patterns = load_task_event_definitions("active_foraging")
                library = EventCodeLibrary(definitions, event_patterns=patterns)
                logger = EventLogger(tmp, TaskClock(origin_perf_ns=10_000_000_000), library, auto_flush=False)
                try:
                    result, _, _, _, _, _ = self.present(event_logger=logger, **options)
                    self.assertEqual(result, (False, None))
                finally:
                    logger.close()
                with logger.path.open() as handle:
                    rows = list(csv.DictReader(handle, delimiter="\t"))
                by_name = {row["event"]: row for row in rows}
                for name, (code, kind) in expected.items():
                    self.assertEqual(by_name[name]["event_code"], code)
                    self.assertEqual(by_name[name]["event_type"], kind)
                    self.assertEqual(by_name[name]["trial_num"], "3")
                    self.assertGreater(int(by_name[name]["task_time_ns"]), 0)
                used_path = library.export_used(Path(tmp) / "event_code_library.json")
                used = json.loads(used_path.read_text())
                for row in rows:
                    self.assertEqual(used[row["event_code"]]["event"], row["event"])
                if options.get("schedule", [])[-1:] == [(0.20, 1)]:
                    for name in ("option_1_on", "option_1_off"):
                        repeated = [row for row in rows if row["event"] == name]
                        self.assertEqual(len(repeated), 2)
                        self.assertLess(int(repeated[0]["task_time_ns"]), int(repeated[1]["task_time_ns"]))

    def test_disabled_gate_preserves_scheduled_dot_duration(self):
        _, events, _, _, _, preview = self.present(gated=False)
        self.assertNotIn("fixation_accepted", [event["event"] for event in events])
        for index in (1, 2):
            dot = next(event for event in events if event["event"] == f"option_{index}_dot")
            stimulus = next(event for event in events if event["event"] == f"option_{index}_on")
            self.assertAlmostEqual((stimulus["timestamp_perf_ns"] - dot["timestamp_perf_ns"]) / 1e9, 0.1, places=8)
        self.assertFalse(any(call.kwargs.get("circles") for call in preview.show_static_scene.call_args_list))


if __name__ == "__main__":
    unittest.main()
