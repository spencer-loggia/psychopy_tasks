"""Simulated-clock coverage for RSVP counts, interrupts and reward scheduling."""

import csv
from dataclasses import asdict
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import Mock, patch

import bin
import numpy as np

from bin import frame_timing
from bin.afc_stimuli import generate_sampled_trial, load_afc_stimulus_space
from bin.daqc2_outputs import DOUTPulseEdge, TriggeredDOUTPulseController
from bin.dot_fixation import DotFixationGate, FIXATION_BLINK, FIXATION_UNAVAILABLE
from bin.eye_tracking import EyeCalibration, EyeTrackerState, UARTEyeTrackerConfig
from bin.eye_tracking_config import EyeTrackingSettings, load_eye_tracking_settings
from bin.fixation_reward import SustainedFixationReward
from bin.logger import SessionLogBundle
from bin.live_settings import reward_settings
from bin.screen import ScreenGeometry
from bin.sync_bar import SyncBar, SyncBarConfig
from bin.sync_display import SyncDisplay
from task.rsvp_timing import BEHAVIOR_FIELDS, RSVPSequence
from tests.test_active_foraging_fixation import Display, Stimulus
from tests.test_active_foraging_timing import FakeClock
from tests.test_network_events import FakeZMQ


class SustainedFixationTests(unittest.TestCase):
    def test_example_config_reward_schedule_can_start_without_overlapping_pulses(self):
        cfg = json.loads(Path('config_files/csc2/ephys_rsvp_fixation.json').read_text())
        policy = SustainedFixationReward(
            None, fixation_reward_interval=cfg.get('fixation_reward_interval'),
            fixation_reward_jitter=cfg.get('fixation_reward_jitter'),
            broken_fixation_timeout=cfg.get('broken_fixation_timeout'),
        )
        settings = reward_settings(
            cfg['pump_pulse_time_seconds'], reward_interval=policy.interval,
            interval_name='fixation_reward_interval',
            interval_margin_s=cfg.get('pump_delay_time', 0) + policy.jitter,
            fixation_window_radius=cfg['fixation_window_radius'],
        )
        self.addCleanup(settings.close, Mock())
        self.assertEqual(policy.poll(now_s=0), 'acquired')
        self.assertTrue(policy.take_reward(now_s=0))
        self.assertGreater(policy.next_reward_s,
                           cfg.get('pump_delay_time', 0) + cfg['pump_pulse_time_seconds'])

    def make_gate(self, sustained=True, *, blink_tolerance_s=0, allow_blink_prefix=False):
        gate = DotFixationGate(EyeTrackingSettings(
            calibration=EyeCalibration(x_scale=1, y_scale=1),
            uart=UARTEyeTrackerConfig(max_sample_age_s=0.04),
        ), fixation_criteria_s=0.1, fixation_window_radius=50, sustained=sustained,
            blink_tolerance_s=blink_tolerance_s, allow_blink_prefix=allow_blink_prefix)
        gate.start([(0, 0)], screen_size=(1000, 600), onset_perf_s=0)
        return gate

    def feed(self, gate, start, end, *, valid=True, position=(0, 0), reason=None):
        for ms in range(start, end + 1, 10):
            gate.observe(EyeTrackerState(
                timestamp_perf_s=ms / 1000, frame_sequence=ms + 1,
                camera_time_ns=ms * 1_000_000, valid=valid,
                rejection_reason=reason,
                x_smooth_px=position[0], y_smooth_px=position[1],
            ))

    def test_short_loss_is_latched_only_for_sustained_gates(self):
        for sustained in (False, True):
            gate = self.make_gate(sustained)
            self.feed(gate, 0, 110)
            self.assertEqual(gate.status(now_s=0.11), 1)
            self.feed(gate, 120, 120, valid=False)
            self.feed(gate, 130, 250)
            self.assertEqual(gate.status(now_s=0.25), None if sustained else 1)
            gate.start([(0, 0)], screen_size=(1000, 600), onset_perf_s=0.3)
            self.feed(gate, 250, 290)
            self.assertIsNone(gate.status(now_s=0.3))
            self.feed(gate, 300, 410)
            self.assertEqual(gate.status(now_s=0.41), 1)

    def test_delayed_centered_samples_preserve_one_acquisition_and_reward_schedule(self):
        for delay_ms in (5, 20, 30):
            with self.subTest(delay_ms=delay_ms):
                gate = self.make_gate()
                policy = SustainedFixationReward(gate, fixation_reward_interval=0.3)
                next_sample_ms = 0
                acquisitions, rewards = [], []
                for now_ms in range(0, 1001, 2):
                    while next_sample_ms + delay_ms <= now_ms:
                        self.feed(gate, next_sample_ms, next_sample_ms)
                        next_sample_ms += 10
                    state = policy.poll(now_s=now_ms / 1000)
                    self.assertNotEqual(state, 'broken', f'Centered gaze falsely broke at {now_ms} ms')
                    if state == 'acquired':
                        acquisitions.append(now_ms)
                    if policy.take_reward(now_s=now_ms / 1000):
                        rewards.append(now_ms)
                self.assertEqual(acquisitions, [100])
                self.assertEqual(rewards, [100, 400, 700, 1000])

    def test_sustained_fixation_still_latches_real_losses(self):
        for fault in ('outside', 'blink', 'gap', 'stale'):
            with self.subTest(fault=fault):
                gate = self.make_gate()
                self.feed(gate, 0, 110)
                self.assertEqual(gate.status(now_s=0.11), 1)
                if fault == 'outside':
                    self.feed(gate, 120, 120, position=(0.1, 0))
                elif fault == 'blink':
                    self.feed(gate, 120, 120, valid=False)
                elif fault == 'gap':
                    self.feed(gate, 160, 160)
                else:
                    self.assertIsNone(gate.status(now_s=0.16))
                # Looking back before the next poll must not erase the loss.
                self.feed(gate, 170, 300)
                self.assertIsNone(gate.status(now_s=0.3))

    def test_live_radius_keeps_processing_delayed_samples_after_acquisition(self):
        gate = self.make_gate()
        self.feed(gate, 0, 110)
        self.assertEqual(gate.status(now_s=0.14), 1)
        gate.try_set_window_radius(75, now_s=0.14)
        for sample_ms in range(120, 201, 10):
            self.feed(gate, sample_ms, sample_ms)
            self.assertEqual(gate.status(now_s=(sample_ms + 30) / 1000), 1)

    def test_newer_worker_snapshot_during_poll_is_deferred_without_breaking(self):
        gate = self.make_gate()
        self.feed(gate, 0, 110)
        self.assertEqual(gate.status(now_s=0.11), 1)
        self.feed(gate, 120, 120)
        self.assertIs(gate.status(now_s=0.119), FIXATION_UNAVAILABLE)
        self.assertEqual(gate.status(now_s=0.121), 1)

    def test_sustained_duplicate_samples_cannot_extend_freshness(self):
        gate = self.make_gate()
        self.feed(gate, 0, 110)
        self.assertEqual(gate.status(now_s=0.11), 1)
        for now in (0.12, 0.13, 0.14):
            self.feed(gate, 110, 110)
            self.assertEqual(gate.status(now_s=now), 1)
        self.feed(gate, 110, 110)
        self.assertIsNone(gate.status(now_s=0.151))

    def test_short_blink_preserves_fixation_but_holds_stimuli_and_rewards(self):
        gate = self.make_gate(blink_tolerance_s=0.3)
        policy = SustainedFixationReward(gate, fixation_reward_interval=0.1)
        self.feed(gate, 0, 110)
        self.assertEqual(policy.poll(now_s=0.11), 'acquired')
        self.assertTrue(policy.take_reward(now_s=0.11))
        for ms in range(120, 321, 10):
            self.feed(gate, ms, ms, valid=False, reason='blink')
            self.assertEqual(policy.poll(now_s=ms / 1000), 'blinking')
            self.assertTrue(policy.active)
            self.assertFalse(policy.presentation_ready)
            self.assertFalse(policy.take_reward(now_s=ms / 1000))
        self.feed(gate, 330, 330)
        self.assertEqual(policy.poll(now_s=0.33), 'active')
        self.assertFalse(policy.blinking)
        self.assertTrue(policy.presentation_ready)
        self.assertTrue(policy.take_reward(now_s=0.33))
        self.assertFalse(policy.take_reward(now_s=0.33))
        self.assertAlmostEqual(policy.next_reward_s, 0.43)

    def test_tracker_blink_confirmation_backdates_to_first_lost_sample(self):
        gate = self.make_gate(blink_tolerance_s=0.3, allow_blink_prefix=True)
        self.feed(gate, 0, 110)
        self.assertEqual(gate.status(now_s=0.11), 1)
        self.feed(gate, 120, 120, valid=False, reason='lost')
        self.assertIs(gate.status(now_s=0.12), FIXATION_BLINK)
        self.assertEqual(gate.exposure_loss(0.11, 0.125), 'unconfirmed_loss')
        self.feed(gate, 120, 120, valid=False, reason='lost')
        self.assertIs(gate.status(now_s=0.126), FIXATION_BLINK)
        self.feed(gate, 130, 130, valid=False, reason='blink')
        self.assertEqual(gate.exposure_loss(0.11, 0.125), 'blink')
        self.feed(gate, 140, 170)
        self.assertEqual(gate.status(now_s=0.17), 1)

    def test_unconfirmed_blink_prefix_breaks_at_first_loss(self):
        for next_reason in (None, 'lost', 'stale', 'no_sample'):
            with self.subTest(next_reason=next_reason):
                gate = self.make_gate(blink_tolerance_s=0.3, allow_blink_prefix=True)
                self.feed(gate, 0, 110)
                self.assertEqual(gate.status(now_s=0.11), 1)
                self.feed(gate, 120, 120, valid=False, reason='lost')
                if next_reason == 'no_sample':
                    self.assertIsNone(gate.status(now_s=0.161))
                else:
                    self.feed(gate, 130, 130, valid=next_reason is None, reason=next_reason)
                    self.assertIsNone(gate.status(now_s=0.13))
                self.assertEqual(gate.break_perf_s, 0.12)

    def test_blink_limit_cannot_be_extended_or_erased_before_poll(self):
        for poll_during_blink in (False, True):
            with self.subTest(poll_during_blink=poll_during_blink):
                gate = self.make_gate(blink_tolerance_s=0.3)
                self.feed(gate, 0, 110)
                self.assertEqual(gate.status(now_s=0.11), 1)
                for ms in range(120, 421, 10):
                    self.feed(gate, ms, ms, valid=False, reason='blink')
                    if poll_during_blink:
                        self.assertIs(gate.status(now_s=ms / 1000), FIXATION_BLINK)
                self.feed(gate, 430, 430)
                self.assertIsNone(gate.status(now_s=0.43))

    def test_blink_allowance_does_not_hide_other_losses_or_stale_samples(self):
        for fault in ('outside', 'lost', 'stale', 'uart_error', 'service_restarted', 'gap', 'duplicate'):
            with self.subTest(fault=fault):
                gate = self.make_gate(blink_tolerance_s=0.3)
                self.feed(gate, 0, 110)
                self.assertEqual(gate.status(now_s=0.11), 1)
                self.feed(gate, 120, 120, valid=False, reason='blink')
                self.assertIs(gate.status(now_s=0.12), FIXATION_BLINK)
                if fault == 'outside':
                    self.feed(gate, 130, 130, position=(0.1, 0))
                elif fault == 'gap':
                    self.feed(gate, 170, 170)
                elif fault == 'duplicate':
                    self.feed(gate, 120, 120, valid=False, reason='blink')
                    self.assertIsNone(gate.status(now_s=0.161))
                else:
                    self.feed(gate, 130, 130, valid=False, reason=fault)
                self.feed(gate, 180, 300)
                self.assertIsNone(gate.status(now_s=0.3))

    def test_blink_expires_at_deadline_even_with_busy_acquisition(self):
        for busy in (False, True):
            with self.subTest(busy=busy):
                gate = self.make_gate(blink_tolerance_s=0.3)
                self.feed(gate, 0, 110)
                self.assertEqual(gate.status(now_s=0.11), 1)
                self.feed(gate, 120, 410, valid=False, reason='blink')
                self.assertIs(gate.status(now_s=0.41), FIXATION_BLINK)
                if busy:
                    with gate._lock:
                        self.assertIsNone(gate.status(now_s=0.421))
                else:
                    self.assertIsNone(gate.status(now_s=0.421))
                    self.assertAlmostEqual(gate.break_perf_s, 0.42)

    def test_blink_during_acquisition_still_requires_valid_dwell(self):
        for sustained in (False, True):
            with self.subTest(sustained=sustained):
                gate = self.make_gate(sustained, blink_tolerance_s=0.3)
                self.feed(gate, 0, 90)
                self.feed(gate, 100, 200, valid=False, reason='blink')
                self.assertIsNone(gate.status(now_s=0.2))
                self.feed(gate, 210, 290)
                self.assertIsNone(gate.status(now_s=0.29))
                self.feed(gate, 300, 320)
                self.assertEqual(gate.status(now_s=0.32), 1)

    def test_blink_radius_edit_waits_for_gaze_and_stop_resets_blink(self):
        gate = self.make_gate(blink_tolerance_s=0.3)
        self.feed(gate, 0, 110)
        self.assertEqual(gate.status(now_s=0.11), 1)
        self.feed(gate, 120, 120, valid=False, reason='blink')
        self.assertIsNone(gate.try_set_window_radius(75, now_s=0.12))
        self.assertEqual(gate.fixation_window_radius, 50)
        self.feed(gate, 130, 130)
        self.assertTrue(gate.try_set_window_radius(75, now_s=0.13))
        self.assertEqual(gate.status(now_s=0.13), 1)
        self.feed(gate, 140, 140, valid=False, reason='blink')
        gate.stop()
        gate.start([(0, 0)], screen_size=(1000, 600), onset_perf_s=1)
        self.feed(gate, 1000, 1110)
        self.assertEqual(gate.status(now_s=1.11), 1)

    def test_invalid_blink_tolerances_are_rejected(self):
        for value in (-1, float('inf'), float('nan'), None, True, 'bad'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'blink_tolerance_s'):
                self.make_gate(blink_tolerance_s=value)

    def test_blink_allowance_is_disabled_for_default_gates(self):
        gate = self.make_gate()
        self.feed(gate, 0, 110)
        self.assertEqual(gate.status(now_s=0.11), 1)
        self.feed(gate, 120, 120, valid=False, reason='blink')
        self.assertIsNone(gate.status(now_s=0.12))

    def test_reward_at_registration_then_jitter_and_fresh_acquisition_after_timeout(self):
        gate = self.make_gate()
        rng = Mock()
        rng.uniform.side_effect = [-0.5, 0.5, 0]
        policy = SustainedFixationReward(gate, fixation_reward_interval=2,
            fixation_reward_jitter=0.5, broken_fixation_timeout=3, rng=rng)
        self.feed(gate, 0, 90)
        self.assertEqual(policy.poll(now_s=0.09), "waiting")
        self.assertFalse(policy.take_reward(now_s=0.09))
        self.feed(gate, 100, 110)
        self.assertEqual(policy.poll(now_s=0.11), "acquired")
        self.assertTrue(policy.take_reward(now_s=0.11))
        self.assertFalse(policy.take_reward(now_s=1.60))
        self.feed(gate, 120, 1610)
        self.assertEqual(policy.poll(now_s=1.61), "active")
        self.assertTrue(policy.take_reward(now_s=1.61))
        self.assertAlmostEqual(policy.next_reward_s, 4.11)
        self.feed(gate, 1620, 1620, valid=False)
        self.assertEqual(policy.poll(now_s=1.62), "broken")
        self.assertAlmostEqual(policy.blocked_until_s, 4.62)
        self.feed(gate, 1630, 4620)
        self.assertFalse(policy.take_reward(now_s=4.61))
        gate.start([(0, 0)], screen_size=(1000, 600), onset_perf_s=4.62)
        self.assertEqual(policy.poll(now_s=4.62), "waiting")
        self.feed(gate, 4620, 4730)
        self.assertEqual(policy.poll(now_s=4.73), "acquired")
        self.assertTrue(policy.take_reward(now_s=4.73))

    def test_unavailable_sample_does_not_clear_active_fixation_or_rearm_reward(self):
        gate = Mock(status=Mock(side_effect=[1, FIXATION_UNAVAILABLE, 1, None]))
        policy = SustainedFixationReward(gate, fixation_reward_interval=1)
        self.assertEqual(policy.poll(now_s=0), "acquired")
        self.assertTrue(policy.take_reward(now_s=0))
        self.assertEqual(policy.poll(now_s=0.5), "unavailable")
        self.assertTrue(policy.active)
        self.assertEqual(policy.poll(now_s=0.6), "active")
        self.assertFalse(policy.take_reward(now_s=0.6))
        self.assertEqual(policy.poll(now_s=0.7), "broken")

    def test_invalid_schedules_and_optional_parameters(self):
        for settings in (dict(fixation_reward_interval=0), dict(fixation_reward_interval=float('nan')),
                         dict(fixation_reward_interval=1, fixation_reward_jitter=1),
                         dict(fixation_reward_jitter=-1), dict(broken_fixation_timeout=float('inf'))):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                SustainedFixationReward(Mock(), **settings)
        policy = SustainedFixationReward(Mock(status=Mock(return_value=1)))
        policy.poll(now_s=0)
        self.assertTrue(policy.take_reward(now_s=0))
        self.assertFalse(policy.take_reward(now_s=100))

    def test_touch_inhibition_never_waits_for_busy_eye_acquisition(self):
        gate = self.make_gate()
        self.feed(gate, 0, 110)
        policy = SustainedFixationReward(gate, fixation_reward_interval=1)
        self.assertEqual(policy.poll(now_s=0.11), "acquired")
        gate._lock.acquire()
        try:
            policy.inhibit(now_s=0.12, duration_s=3)
            self.assertFalse(policy.active)
            self.assertFalse(policy.take_reward(now_s=1))
            self.assertEqual(policy.poll(now_s=2), "waiting")
        finally:
            gate._lock.release()
        gate.start([(0, 0)], screen_size=(1000, 600), onset_perf_s=3.12)
        self.assertEqual(policy.poll(now_s=3.12), "waiting")

    def test_missing_gate_accepts_immediately_but_respects_touch_timeouts(self):
        policy = SustainedFixationReward(None, fixation_reward_interval=1)
        self.assertEqual(policy.poll(now_s=0), "acquired")
        self.assertTrue(policy.take_reward(now_s=0))
        self.assertEqual(policy.poll(now_s=0.5), "active")
        self.assertFalse(policy.take_reward(now_s=0.5))
        self.assertTrue(policy.take_reward(now_s=1))
        policy.inhibit(now_s=1.1, duration_s=4)
        self.assertEqual(policy.poll(now_s=5), "waiting")
        self.assertFalse(policy.take_reward(now_s=5))
        self.assertEqual(policy.poll(now_s=5.1), "acquired")
        self.assertTrue(policy.take_reward(now_s=5.1))
        self.assertFalse(policy.take_reward(now_s=5.2))

    def test_live_interval_starts_a_full_jittered_wait_without_an_extra_reward(self):
        rng = Mock()
        rng.uniform.return_value = 0.05
        policy = SustainedFixationReward(None, fixation_reward_interval=1,
                                        fixation_reward_jitter=0.1, rng=rng)
        policy.poll(now_s=0)
        self.assertTrue(policy.take_reward(now_s=0))
        policy.set_reward_interval(0.5, now_s=0.2)
        self.assertAlmostEqual(policy.next_reward_s, 0.75)
        self.assertFalse(policy.take_reward(now_s=0.74))
        policy.set_reward_interval(0.5, now_s=0.3)
        self.assertAlmostEqual(policy.next_reward_s, 0.75)
        self.assertTrue(policy.take_reward(now_s=0.75))
        policy.inhibit(now_s=0.8, duration_s=2)
        policy.set_reward_interval(0.4, now_s=1)
        self.assertEqual(policy.poll(now_s=2), "waiting")
        self.assertFalse(policy.take_reward(now_s=2))
        for invalid in (0, 0.1, float('nan')):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                policy.set_reward_interval(invalid, now_s=2)

    def test_live_radius_requires_new_dwell_only_before_acquisition(self):
        gate = self.make_gate()
        self.feed(gate, 0, 80)
        self.assertTrue(gate.try_set_window_radius(100, now_s=0.08))
        self.feed(gate, 90, 170, position=(0.08, 0))
        self.assertIsNone(gate.status(now_s=0.17))
        self.feed(gate, 180, 200, position=(0.08, 0))
        policy = SustainedFixationReward(gate, fixation_reward_interval=1)
        self.assertEqual(policy.poll(now_s=0.2), 'acquired')
        self.assertTrue(policy.take_reward(now_s=0.2))
        self.assertTrue(gate.try_set_window_radius(90, now_s=0.2))
        self.assertEqual(policy.poll(now_s=0.2), 'active')
        self.assertFalse(policy.take_reward(now_s=0.2))
        self.assertTrue(gate.try_set_window_radius(50, now_s=0.21))
        self.assertEqual(policy.poll(now_s=0.21), 'broken')
        self.assertAlmostEqual(policy.broken_at_s, 0.21)

    def test_live_radius_never_waits_for_acquisition_or_erases_a_latched_break(self):
        gate = self.make_gate()
        self.feed(gate, 0, 110)
        self.assertEqual(gate.status(now_s=0.11), 1)
        gate._lock.acquire()
        try:
            self.assertIsNone(gate.try_set_window_radius(100, now_s=0.11))
            self.assertEqual(gate.fixation_window_radius, 50)
        finally:
            gate._lock.release()
        self.feed(gate, 120, 120, valid=False)
        self.assertTrue(gate.try_set_window_radius(100, now_s=0.13))
        self.assertIsNone(gate.status(now_s=0.13))
        self.assertEqual(gate.break_perf_s, 0.12)

    def test_live_reward_controls_validate_delay_and_jitter_together(self):
        settings = reward_settings(0.1, reward_interval=0.5, interval_name='fixation_reward_interval',
                                   interval_margin_s=0.2, fixation_window_radius=100)
        self.addCleanup(settings.close, Mock())
        for name, value in (('pump_pulse_time', 0.3), ('fixation_reward_interval', 0.3),
                            ('fixation_window_radius', 0), ('fixation_reward_interval', float('inf'))):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                settings.request(name, value)
        settings.request('fixation_reward_interval', 0.6)
        settings.request('pump_pulse_time', 0.3)
        self.assertEqual(settings.apply_pending()['pump_pulse_time'], 0.3)


class RSVPSequenceTests(unittest.TestCase):
    def test_refresh_locked_sequence_and_interrupted_attempt_count(self):
        clock = FakeClock()
        win = Display(clock)
        rows, events = [], []
        logger = Mock()
        logger.task_time_ns.side_effect = lambda **kw: kw['timestamp_perf_ns']
        logger.log_frame_flip.side_effect = lambda **kw: events.append(kw)
        interrupted = False
        interrupt_at = math.inf
        item = dict(pair=(3, 8), metadata=(2, 1, 0), position=(0, 0), outcome="touch")
        def poll():
            nonlocal interrupted
            interrupted = interrupted or clock.seconds() >= interrupt_at
            return interrupted
        sequence = RSVPSequence(win=win, fps=60, duration=0.1, iti=0.1, n=2,
            draw=lambda item: None, poll=poll, logger=logger,
            behavior_logger=types.SimpleNamespace(writerow=rows.append))
        with patch('time.perf_counter', side_effect=clock.seconds), \
             patch('time.perf_counter_ns', side_effect=lambda: clock.ns), \
             patch('time.sleep', side_effect=clock.sleep):
            completed, grey = sequence.present(item)
            self.assertTrue(completed)
            interrupt_at = grey.actual_perf_s + 0.15
            completed, grey = sequence.present(item, target=grey.actual_perf_s + 0.1)
            self.assertFalse(completed)
            interrupted_edges = [e['timestamp_perf_ns'] for e in events
                                 if e['trial_num'] == 2 and e['event'] in ('option_1_on', 'option_1_off')]
            self.assertLess(interrupted_edges[1] - interrupted_edges[0], 100_000_000)
            interrupted, interrupt_at = False, math.inf
            completed, grey = sequence.present(item)
            self.assertTrue(completed)
        self.assertEqual((sequence.trial_num, sequence.completed_trials), (3, 2))
        self.assertEqual([row['trial_num'] for row in rows], [1, 2, 3])
        self.assertEqual([row['completed'] for row in rows], [1, 0, 1])
        self.assertEqual([row['fixation_offset_status'] for row in rows], ['not_tracked'] * 3)
        self.assertEqual(float(rows[0]['exposure_duration_s']), 0.1)
        self.assertLess(float(rows[1]['exposure_timing_error_s']), 0)
        onsets = [row['timestamp_perf_ns'] for row in events if row['event'] == 'option_1_on']
        self.assertEqual(onsets[1] - onsets[0], 200_000_000)
        self.assertEqual(sequence.scheduler.missed_transition_count, 0)

    def test_interruption_during_iti_does_not_create_a_trial(self):
        clock = FakeClock()
        sequence = RSVPSequence(win=Display(clock), fps=60, duration=0.1, iti=0.1, n=2,
            draw=Mock(), poll=lambda: clock.seconds() > 10.05,
            logger=Mock(), behavior_logger=Mock())
        with patch('time.perf_counter', side_effect=clock.seconds), \
             patch('time.perf_counter_ns', side_effect=lambda: clock.ns), \
             patch('time.sleep', side_effect=clock.sleep):
            self.assertEqual(sequence.present({}, target=10.1), (False, None))
        self.assertEqual(sequence.trial_num, 0)
        sequence.behavior.writerow.assert_not_called()

    def test_interruption_while_onset_waits_for_blink_creates_no_trial(self):
        clock = FakeClock()
        win = Display(clock)
        sequence = RSVPSequence(win=win, fps=60, duration=0.1, iti=0.1, n=2,
            draw=Mock(), poll=lambda: clock.seconds() >= 10.15, onset_ready=lambda: False,
            logger=Mock(), behavior_logger=Mock())
        with patch('time.perf_counter', side_effect=clock.seconds), \
             patch('time.perf_counter_ns', side_effect=lambda: clock.ns), \
             patch('time.sleep', side_effect=clock.sleep):
            self.assertEqual(sequence.present({}, target=10.1), (False, None))
        self.assertGreaterEqual(clock.seconds(), 10.15)
        self.assertEqual(win.flips, [])
        self.assertEqual(sequence.trial_num, 0)
        sequence.behavior.writerow.assert_not_called()

    def test_touch_delivered_during_offset_flip_is_not_completed(self):
        clock = FakeClock()
        win = Display(clock)
        sequence = RSVPSequence(win=win, fps=60, duration=0.1, iti=0.1, n=1,
            draw=Mock(), poll=lambda: len(win.flips) >= 2, logger=Mock(), behavior_logger=Mock())
        with patch('time.perf_counter', side_effect=clock.seconds), \
             patch('time.perf_counter_ns', side_effect=lambda: clock.ns), \
             patch('time.sleep', side_effect=clock.sleep):
            complete, _ = sequence.present(dict(pair=(1,1), metadata=(0,0,0), position=(0,0)))
        self.assertFalse(complete)
        self.assertEqual((sequence.trial_num, sequence.completed_trials), (1, 0))

    def test_touch_timestamp_after_offset_preserves_completed_trial(self):
        clock = FakeClock()
        win = Display(clock)
        item = dict(pair=(1,1), metadata=(0,0,0), position=(0,0))
        def poll():
            if len(win.flips) >= 2:
                item['interruption_perf_ns'] = clock.ns + 1
                return True
            return False
        sequence = RSVPSequence(win=win, fps=60, duration=0.1, iti=0.1, n=1,
            draw=Mock(), poll=poll, logger=Mock(), behavior_logger=Mock())
        with patch('time.perf_counter', side_effect=clock.seconds), \
             patch('time.perf_counter_ns', side_effect=lambda: clock.ns), \
             patch('time.sleep', side_effect=clock.sleep):
            complete, _ = sequence.present(item)
        self.assertTrue(complete)

    def test_gaze_coverage_is_reported_separately_from_completion(self):
        for has_sample in (False, True):
            with self.subTest(has_sample=has_sample):
                clock = FakeClock()
                win = Display(clock)
                gate = types.SimpleNamespace(last_sample_perf_s=clock.seconds(), exposure_loss=Mock(return_value=None))
                rows = []

                def poll():
                    if has_sample and len(win.flips) == 2:
                        gate.last_sample_perf_s = clock.seconds()
                    return False

                sequence = RSVPSequence(win=win, fps=60, duration=0.1, iti=0.1, n=1,
                    draw=Mock(), poll=poll, logger=Mock(), fixation_gate=gate,
                    behavior_logger=types.SimpleNamespace(writerow=rows.append))
                with patch('time.perf_counter', side_effect=clock.seconds), \
                     patch('time.perf_counter_ns', side_effect=lambda: clock.ns), \
                     patch('time.sleep', side_effect=clock.sleep):
                    complete, offset = sequence.present(dict(pair=(1, 1), metadata=(0, 0, 0), position=(0, 0)))
                self.assertTrue(complete)
                self.assertEqual(rows[0]['fixation_offset_status'],
                                 'sampled_through_offset' if has_sample else 'unresolved')
                self.assertLess(clock.seconds(), offset.actual_perf_s + 0.1)

    def test_delayed_break_published_while_polling_offset_is_detected(self):
        clock = FakeClock()
        win = Display(clock)
        gate = types.SimpleNamespace(last_sample_perf_s=clock.seconds(), exposure_loss=Mock(return_value=None))
        item = dict(pair=(1, 1), metadata=(0, 0, 0), position=(0, 0))
        published = False

        def poll():
            nonlocal published
            if len(win.flips) < 2:
                return False
            if not published:
                # Model the worker publishing a break and then its watermark
                # after the presentation thread already checked the state.
                gate.last_sample_perf_s = clock.seconds()
                published = True
                return False
            item['outcome'] = 'fixation_broken'
            item['interruption_perf_ns'] = win.flips[1] - 1
            return True

        sequence = RSVPSequence(win=win, fps=60, duration=0.1, iti=0.1, n=1,
            draw=Mock(), poll=poll, logger=Mock(), behavior_logger=Mock(), fixation_gate=gate)
        with patch('time.perf_counter', side_effect=clock.seconds), \
             patch('time.perf_counter_ns', side_effect=lambda: clock.ns), \
             patch('time.sleep', side_effect=clock.sleep):
            complete, _ = sequence.present(item)
        self.assertFalse(complete)
        self.assertEqual(sequence.behavior.writerow.call_args.args[0]['fixation_offset_status'], 'broken')


class TriggeredPumpTests(unittest.TestCase):
    def test_cancel_pending_and_active_pulses_without_waiting_for_presentation(self):
        on, off = threading.Event(), threading.Event()
        edges = []
        def write(bit, active):
            edges.append(active)
            (on if active else off).set()
        outputs = types.SimpleNamespace(validate_bit=int, open=Mock(), write=write)
        pump = TriggeredDOUTPulseController(outputs, bit=0)
        pump.start()
        try:
            pump.request(duration_s=1, delay_s=10, trial_num=1)
            pump.cancel()
            pump.request(duration_s=1, trial_num=2)
            self.assertTrue(on.wait(1))
            off.clear()
            pump.cancel()
            self.assertTrue(off.wait(0.5))
        finally:
            pump.stop()
        logged = pump.drain_edges()
        self.assertEqual([e.trial_num for e in logged], [2, 2])
        self.assertEqual([e.active for e in logged], [True, False])
        self.assertFalse(edges[-1])


class SamplingTests(unittest.TestCase):
    def test_uniform_rsvp_uses_the_active_foraging_sampler_with_uniform_luminance(self):
        space = load_afc_stimulus_space(
            colors_tsv='task/resources/csc2/mt2_062026_amoledB_colors.tsv',
            shapes_tsv='task/resources/csc2/shape_definitions.tsv',
            n_colors=36, n_shapes=36, n_lum_levels=11)
        self.assertEqual(len(space.stimuli), 36 * 36 * 11)
        cfg = dict(base_pairs=[(0,0),(0,1),(1,0),(1,1)], shape_ids=[10,20],
            color_id_matrix=[[100,101],[102,103]], flat_probs=[0.25]*4,
            num_afc=1, n_lum_levels=2, n_trials=0, image_size=(2,2), bg=(0,0,0),
            total_nonzero=4, shapes={'10':'a.svg','20':'b.svg'},
            colors={str(i):(1,2,3) for i in range(100,104)}, seed=7)
        observed = set()
        with patch('bin.afc_stimuli.render_afc_stimulus', return_value=np.zeros((2,2,3))):
            for index in range(1, 100):
                first = generate_sampled_trial(index, cfg)
                second = generate_sampled_trial(index, cfg)
                self.assertEqual(first['trial_options'], second['trial_options'])
                observed.add(tuple(first['trial_option_meta'][0]))
        self.assertEqual(observed, {(s,c,l) for s in range(2) for c in range(2) for l in range(2)})

    def test_luminance_weights_apply_independently_to_each_option(self):
        cfg = dict(
            base_pairs=[(0, 0), (0, 1)], shape_ids=[10],
            color_id_matrix=[[100, 101], [102, 103], [104, 105], [106, 107]],
            flat_probs=[0.5, 0.5], num_afc=2, n_lum_levels=4, n_trials=0,
            use_luminance_levels=(3, 1, 2), luminance_level_dist=[0.1, 0.2, 0, 0.7000000001],
            image_size=(2, 2), bg=(0, 0, 0), total_nonzero=2, shapes={'10': 'a.svg'},
            colors={str(i): (1, 2, 3) for i in range(100, 108)}, seed=7,
        )
        with patch('bin.afc_stimuli.render_afc_stimulus', return_value=np.zeros((2, 2, 3))):
            trials = [generate_sampled_trial(i, cfg)['trial_option_meta'] for i in range(1, 501)]
        levels = np.array(trials)[:, :, 2]
        self.assertEqual(set(levels.flat), {1, 3})
        self.assertTrue(np.any(levels[:, 0] != levels[:, 1]))
        np.testing.assert_allclose((levels == 1).mean(axis=0), [2 / 9, 2 / 9], atol=0.05)


def load_rsvp():
    psychopy = types.ModuleType('psychopy')
    psychopy.event = types.SimpleNamespace(getKeys=lambda *args, **kwargs: [], Mouse=Mock())
    psychopy.visual = types.SimpleNamespace(Circle=Stimulus)
    utils = types.ModuleType('bin.utils')
    for name in ('set_debug', 'setup_task_window', 'close_task_window', 'resolve_frame_rate',
                 'verify_task_window_vblank', 'make_bg_rect', 'make_fixation_cross',
                 'make_image_stim_from_array', 'TrialBufferManager', 'configure_sync_bar', 'finish_block_sync'):
        setattr(utils, name, Mock())
    spec = importlib.util.spec_from_file_location('_rsvp_under_test', Path('task/rsvp.py'))
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'psychopy':psychopy, 'bin.utils':utils}), patch.object(bin,'utils',utils,create=True):
        spec.loader.exec_module(module)
    return module


class SyncClockDisplay(Display):
    """Fake refresh clock with PsychoPy-style queues for the real sync wrapper."""

    def __init__(self, clock):
        super().__init__(clock)
        self._toCall = []

    def callOnFlip(self, callback, *args, **kwargs):
        self._toCall.append(dict(function=callback, args=args, kwargs=kwargs))

    def flip(self):
        self.callbacks.extend((call["function"], call["args"], call["kwargs"]) for call in self._toCall)
        self._toCall.clear()
        return super().flip()


class SyncSceneBuffer:
    def __init__(self, win):
        self.win = win

    def save_and_show_front(self):
        self.pending = self.win.pending_images[:]
        self.win.pending_images[:] = self.win.scenes[-1] if self.win.scenes else ()

    def restore(self):
        self.win.pending_images[:] = self.pending

    def close(self):
        pass


class RSVPTaskTests(unittest.TestCase):
    def exercise(self, *, interruption=None, network=False, eye_tracking_enabled=True, config_updates=None,
                 with_preview=False, live_edits=None, edit_phase="stimulus", manual_source=None,
                 gaze_delay_s=None, gaze_break_phase=None, gaze_position=(0, 0), gaze_blinks=(),
                 record_checkpoints=False, worker_stalled=False, gaze_blink_prefix=False,
                 fail_display_close=False):
        task = load_rsvp()
        clock = FakeClock()
        win = SyncClockDisplay(clock)
        def configure_sync(win, config, *, event_logger, msg_logger, frame_duration_s, event_driven, **_):
            settings = SyncBarConfig.from_mapping(config, sync_pin=None)
            if not settings.enabled:
                return None
            bar = SyncBar(win, settings, event_logger=event_logger, message_logger=msg_logger,
                          rect_factory=lambda *args, **kwargs: Mock())
            display = SyncDisplay(win, bar, frame_duration_s, event_driven=event_driven,
                                  scene_buffer=SyncSceneBuffer(win))
            # Header/footer codewords have their own tests. Model a completed
            # header here so changes in task phase are directly observable.
            bar.start()
            display.last_flip_perf_s = clock.seconds()
            win._neuro_tasks_sync_display = display
            frame_timing.set_background_presenter(display)
            self.addCleanup(display.close)
            task.utils.finish_block_sync.side_effect = lambda *args, **kwargs: display.close()
            return display
        task.utils.configure_sync_bar.side_effect = configure_sync
        task.utils.setup_task_window.return_value = (
            win, ScreenGeometry(0,0,0,800,600,rotation='normal'),
            ScreenGeometry(1,800,0,800,600) if with_preview else None,
        )
        if fail_display_close:
            task.utils.close_task_window.side_effect = RuntimeError('Display restore failed')
        preview = Mock()
        preview.poll.return_value = False
        preview.consume_manual_reward_request.return_value = False
        preview.consume_manual_recalibration_request.return_value = None
        manual_sent = False
        def manual_request():
            nonlocal manual_sent
            if not manual_sent and win.scenes and win.scenes[-1] and clock.ns > win.flips[-1] + 20_000_000:
                manual_sent = True
                return True
            return False
        if manual_source == 'keyboard':
            task.event.getKeys = lambda keyList: ['r'] if 'r' in keyList and manual_request() else []
        elif manual_source == 'button':
            preview.consume_manual_reward_request.side_effect = manual_request
        if interruption == "exit":
            def escape_during_image(keyList):
                if "escape" in keyList and win.scenes and win.scenes[-1] and clock.ns > win.flips[-1] + 20_000_000:
                    return ["escape"]
                return []
            task.event.getKeys = escape_during_image
        task.ExperimenterPreview = Mock(return_value=preview)
        task.utils.resolve_frame_rate.return_value = (60, 1/60)
        task.utils.make_image_stim_from_array.side_effect = lambda *a, **kw: Stimulus(win, is_image=True, **kw)
        task.utils.make_bg_rect.return_value = Stimulus(win)
        task.utils.make_fixation_cross.return_value = Stimulus(win)
        generated = 0
        def get_trial(**kwargs):
            nonlocal generated
            if worker_stalled:
                clock.sleep(kwargs['timeout'])
                return None
            generated += 1
            return dict(type='trial', trial_options=[[17, 302]], trial_option_meta=[[2, 4, 7]],
                        rendered={'17_302': np.zeros((20,20,3), dtype=np.uint8)})
        task.utils.TrialBufferManager.return_value.get_next_trial.side_effect = get_trial
        gate = Mock()
        gate.onset = math.inf
        gate.last_sample_perf_s = None
        gate.exposure_loss.return_value = None
        gate.recalibration = None
        gate.fixation_criteria_s, gate.fixation_window_radius = 0.1, 100
        gate.break_perf_s = None
        gate.try_set_window_radius.side_effect = lambda radius, **kw: setattr(gate, 'fixation_window_radius', radius) or True
        starts = []
        gate.start.side_effect = lambda *a, **kw: (setattr(gate,'onset',kw['onset_perf_s']), starts.append(kw['onset_perf_s']))
        fired = False
        def gate_status(*, now_s):
            nonlocal fired
            if now_s < gate.onset + 0.1:
                return None
            if interruption == 'fixation_broken' and not fired and win.scenes and win.scenes[-1]:
                if now_s > gate.onset + 0.15:
                    fired = True
                    return None
            return 1
        gate.status.side_effect = gate_status
        next_sample_ns = clock.ns
        observed = None
        gaze_break_sent = False
        self.last_gaze_samples = []
        def feed_delayed_gaze():
            nonlocal next_sample_ns, gaze_break_sent
            self.assertLess(clock.ns - win.anchor_ns, 30_000_000_000, 'RSVP failed to complete')
            while next_sample_ns + round(gaze_delay_s * 1e9) <= clock.ns:
                stimulus_onsets = [ns for ns, scene in zip(win.flips, win.scenes) if scene]
                lose_fixation = False
                if gaze_break_phase and not gaze_break_sent and stimulus_onsets:
                    break_ns = stimulus_onsets[0] + (450_000_000 if gaze_break_phase == 'stimulus' else 550_000_000)
                    lose_fixation = next_sample_ns >= break_ns
                    gaze_break_sent = lose_fixation
                blinking = bool(stimulus_onsets) and any(
                    onset <= (next_sample_ns - stimulus_onsets[0]) / 1e9 < offset
                    for onset, offset in gaze_blinks
                )
                reason = 'lost' if lose_fixation else 'blink' if blinking else None
                if blinking and gaze_blink_prefix:
                    last_elapsed = (next_sample_ns - 10_000_000 - stimulus_onsets[0]) / 1e9
                    if not any(start <= last_elapsed < end for start, end in gaze_blinks):
                        reason = 'lost'
                self.last_gaze_samples.append((next_sample_ns, clock.ns, reason))
                observed(EyeTrackerState(
                    timestamp_perf_s=next_sample_ns / 1e9, frame_sequence=next_sample_ns // 10_000_000,
                    camera_time_ns=next_sample_ns, valid=reason is None,
                    rejection_reason=reason,
                    x_smooth_px=gaze_position[0], y_smooth_px=gaze_position[1],
                ))
                next_sample_ns += 10_000_000
        def make_gate(settings, **kwargs):
            nonlocal gate
            if gaze_delay_s is not None:
                gate = DotFixationGate(settings, **kwargs)
                start = gate.start
                def start_and_record(*args, **options):
                    starts.append(options['onset_perf_s'])
                    self.assertLessEqual(len(starts), 2 if gaze_break_phase or gaze_blinks else 1,
                                         'Centered gaze caused an unexpected reacquisition dot')
                    gate.onset = options['onset_perf_s']
                    start(*args, **options)
                gate.start = start_and_record
            else:
                gate.blink_tolerance_s = kwargs['blink_tolerance_s']
            return gate
        def mouse_poll():
            nonlocal fired
            if gaze_delay_s is not None:
                feed_delayed_gaze()
            press = interruption == 'touch' and not fired and win.scenes and bool(win.scenes[-1]) and clock.seconds() > gate.onset + 0.15
            if not eye_tracking_enabled and interruption == 'touch' and not fired:
                press = bool(win.scenes and win.scenes[-1]) and clock.ns > win.flips[0] + 50_000_000
            if interruption == 'touch_waiting' and not fired:
                press = gate.onset + 0.02 < clock.seconds() < gate.onset + 0.1
            if interruption == 'touch_iti' and not fired:
                press = clock.seconds() > gate.onset + 0.25
            if press:
                fired = True
            return types.SimpleNamespace(press_started=press, down=False, timestamp_perf_ns=clock.ns)
        task.MousePressTracker = Mock(return_value=types.SimpleNamespace(reset=Mock(), poll=mouse_poll))
        cfg = dict(config_name='test', subject='Test', n=3, duration=0.1, iti=0.1,
            image_size=[20,20], shapes_tsv='shapes', colors_tsv='colors', n_shapes=1,n_colors=1,n_lum_levels=1,
            fixation_reward_interval=0.3, fixation_reward_jitter=0.05, broken_fixation_timeout=0.3,
            timeout_duration_seconds=0.4, pump_pulse_time_seconds=0.01,
            eye_tracking={'enabled':eye_tracking_enabled})
        cfg['seed'] = 17
        cfg.update(config_updates or {})
        real_logs = SessionLogBundle
        fake_network = FakeZMQ()
        edited = False
        live_settings = None
        self.last_checkpoint_rows = []
        def preview_poll():
            nonlocal edited
            if live_edits and not edited and win.scenes:
                if ((edit_phase == "stimulus" and win.scenes[-1] and clock.ns > win.flips[-1] + 20_000_000)
                    or (edit_phase == "cue" and starts and clock.seconds() > starts[0] + 0.02)):
                    for name, value in live_edits.items():
                        live_settings.request(name, value)
                    edited = True
            return False
        preview.poll.side_effect = preview_poll
        if network:
            cfg.update(send_network_events=True, source_config_file='config_files/csc2/ephys_rsvp_fixation.json')
        def logs_factory(**kwargs):
            nonlocal live_settings, observed
            live_settings = kwargs['live_settings']
            observed = kwargs['on_eye_state']
            if eye_tracking_enabled:
                self.assertIs(kwargs['eye_recalibration'], gate.recalibration)
            if not eye_tracking_enabled:
                self.assertIsNone(kwargs['eye_tracking_config'])
                self.assertIsNone(kwargs['on_eye_state'])
                self.assertIsNone(kwargs['eye_recalibration'])
            for key in ('eye_tracking_config', 'on_eye_state', 'eye_recalibration'):
                kwargs.pop(key)
            with patch.dict(sys.modules, {'zmq': fake_network}):
                logs = real_logs(**kwargs)
            if record_checkpoints:
                flush = logs.flush

                def record_checkpoint():
                    flush()
                    with logs.behavior_logger.path.open() as stream:
                        rows = list(csv.DictReader(stream, delimiter='\t'))
                    self.last_checkpoint_rows.append((len(rows), bool(win.scenes and win.scenes[-1])))

                logs.flush = record_checkpoint
            return logs
        color_ids = range(2, 2 + cfg['n_lum_levels'])
        space = types.SimpleNamespace(native_svg_mode=False, shapes={1:Path('shape')}, n_colors=1,
            color_id_matrix=np.array([[cid] for cid in color_ids]), n_lum_levels=len(color_ids),
            bg=(128,128,128), colors={cid:(10,20,30) for cid in color_ids})
        with tempfile.TemporaryDirectory() as directory, \
             patch('time.perf_counter', side_effect=clock.seconds), \
             patch('time.perf_counter_ns', side_effect=lambda: clock.ns), \
             patch('time.sleep', side_effect=clock.sleep), \
             patch.object(task, 'SessionLogBundle', side_effect=logs_factory), \
             patch.object(task,'DotFixationGate',side_effect=make_gate) as gate_factory, \
             patch.object(task,'load_afc_stimulus_space',return_value=space), \
             patch.object(task,'load_eye_tracking_settings', side_effect=lambda cfg:
                          load_eye_tracking_settings({**asdict(EyeCalibration()), **cfg})), \
             patch.object(task,'TriggeredDOUTPulseController') as pump_class, \
             patch.object(task,'build_main_and_worker_affinity_plan',return_value={}):
            cfg['output_dir'] = directory
            pump = pump_class.return_value
            pump.failure = None
            pump.request_times = []
            pending_edges = []
            self.last_recalibration_targets = []
            def request_pulse(*, duration_s, trial_num, delay_s):
                pump.request_times.append(clock.seconds())
                onset = clock.ns + round(delay_s * 1e9)
                offset = onset + round(duration_s * 1e9)
                index = len(pump.request_times)
                pending_edges.extend([
                    DOUTPulseEdge(True, index, onset, onset, duration_s, trial_num),
                    DOUTPulseEdge(False, index, offset, offset, None, trial_num),
                ])
            def drain_edges():
                self.last_recalibration_targets.append(
                    (clock.ns, getattr(win, '_neuro_recalibration_target', None)))
                ready = [edge for edge in pending_edges if edge.actual_perf_ns <= clock.ns]
                pending_edges[:] = [edge for edge in pending_edges if edge.actual_perf_ns > clock.ns]
                return ready
            def cancel_pulse():
                # Pending pulses have not started; active ones clear now.
                pending_edges[:] = [edge if edge.actual_perf_ns <= clock.ns else
                    DOUTPulseEdge(False, edge.pulse_index, clock.ns, clock.ns, None, edge.trial_num)
                    for edge in pending_edges if not edge.active or edge.actual_perf_ns <= clock.ns]
            pump.request.side_effect = request_pulse
            pump.drain_edges.side_effect = drain_edges
            pump.cancel.side_effect = cancel_pulse
            pump.stop.side_effect = cancel_pulse
            expected_status = "experimenter_exit" if interruption == "exit" else "done"
            self.assertEqual(task.run_task(cfg,screen_config={}), expected_status)
            def read_log(name):
                with next(Path(directory).rglob(name)).open() as stream:
                    return list(csv.DictReader(stream, delimiter='\t'))
            rows = read_log('behavior_log.tsv')
            events = read_log('event_log.tsv')
            self.last_messages = read_log('message_log.tsv')
            self.last_code_library = json.loads(next(Path(directory).rglob('event_code_library.json')).read_text())
            self.last_network = fake_network.messages
            self.last_live_settings = live_settings
            self.last_preview = preview
            self.last_gate = gate
            if with_preview:
                self.assertIs(task.ExperimenterPreview.call_args.kwargs['live_settings'], live_settings)
            if not eye_tracking_enabled:
                gate_factory.assert_not_called()
                self.assertEqual(gate.mock_calls, [])
        return rows, events, starts, generated, pump, win

    def assert_sync_matches_exposure_flips(self, events):
        visual = [e for e in events if e["event"] in ("option_1_on", "option_1_off")]
        sync = [e for e in events if e["event"] == "sync_bar_flip"]
        phases = {int(e["task_time_ns"]): e["sync_phase"] for e in sync}
        self.assertEqual(len(phases), len(sync))
        self.assertEqual(list(phases.values()), ["1", "0"] * (len(sync) // 2) + ["1"] * (len(sync) % 2))
        self.assertEqual(len(visual) % 2, 0)
        for onset, offset in zip(visual[::2], visual[1::2]):
            start, end = int(onset["task_time_ns"]), int(offset["task_time_ns"])
            self.assertEqual(onset["event"], "option_1_on")
            self.assertEqual(offset["event"], "option_1_off")
            self.assertEqual(onset["trial_num"], offset["trial_num"])
            self.assertEqual([t for t in phases if start <= t <= end], [start, end])
        return visual, sync

    def test_long_uninterrupted_bout_flushes_behavior_rows_during_grey(self):
        rows, _, _, _, _, win = self.exercise(eye_tracking_enabled=False, record_checkpoints=True,
            config_updates={'n': 14, 'duration': 0.25, 'iti': 0.25})
        self.assertEqual(len(rows), 14)
        self.assertTrue(any(0 < count < len(rows) and not image_visible
                            for count, image_visible in self.last_checkpoint_rows))
        onsets = [ns for ns, scene in zip(win.flips, win.scenes) if scene]
        self.assertEqual([j - i for i, j in zip(onsets, onsets[1:])], [500_000_000] * 13)

    def test_unresponsive_preparation_worker_cannot_hang_before_sync_header(self):
        with self.assertRaisesRegex(RuntimeError, 'RSVP stimulus preparation timed out'):
            self.exercise(eye_tracking_enabled=False, worker_stalled=True)

    def test_display_failure_in_cleanup_still_saves_behavior_rows(self):
        with self.assertRaisesRegex(RuntimeError, 'Display restore failed'):
            self.exercise(eye_tracking_enabled=False, fail_display_close=True, record_checkpoints=True)
        self.assertEqual(self.last_checkpoint_rows[-1], (3, False))

    def test_tracker_lost_then_blink_retries_the_image_without_reacquisition(self):
        rows, _, starts, _, _, _ = self.exercise(
            gaze_delay_s=0.02, gaze_blinks=((0.145, 0.185),), gaze_blink_prefix=True,
            config_updates={'duration': 0.25, 'iti': 0.25},
        )
        self.assertEqual(len(starts), 1)
        self.assertEqual([r['outcome'] for r in rows], ['blink', 'completed', 'completed', 'completed'])
        self.assertEqual(rows[0]['fixation_offset_status'], 'blink')
        self.assertEqual(float(rows[0]['exposure_duration_s']), 0.25)

    def test_regular_sync_continues_during_long_fixation_acquisition(self):
        _, events, _, _, _, _ = self.exercise(gaze_delay_s=0.02, config_updates={
            'fixation_criteria_s': 0.72,
            'sync_bar': {'enabled': True, 'interval_mean_seconds': 0.5, 'interval_variance_seconds': 0},
        })
        first = next(int(e['task_time_ns']) for e in events if e['event'] == 'option_1_on')
        self.assertTrue(any(e['event'] == 'sync_bar_flip' and int(e['task_time_ns']) < first for e in events))

    def test_event_driven_sync_inverts_high_idle_on_first_image_without_reset(self):
        rows, events, _, _, _, win = self.exercise(gaze_delay_s=0.02, config_updates={
            "sync_override": True, "fixation_criteria_s": 0.72,
            # Both active intervals exceed the random edge interval.
            "duration": 0.65, "iti": 0.65,
            "sync_bar": {"enabled": True, "interval_mean_seconds": 0.5, "interval_variance_seconds": 0},
        })
        visual, sync = self.assert_sync_matches_exposure_flips(events)
        first = int(visual[0]["task_time_ns"])
        idle = [e for e in sync if int(e["task_time_ns"]) < first]
        self.assertEqual([e["sync_phase"] for e in idle], ["1"])
        self.assertEqual([e["sync_phase"] for e in sync[1:]], ["0", "1"] * len(rows))
        accepted = next(int(e["task_time_ns"]) for e in events if e["event"] == "fixation_accepted")
        self.assertGreaterEqual(first, accepted)
        self.assertLessEqual(first - accepted, 1e9 / 60 + 1)
        self.assertEqual(len(win.flips), 1 + len(sync))  # Dot, idle edge, and image flips.
        self.assertFalse(any(int(r["main_display_transition_misses"]) for r in rows))

    def test_event_driven_sync_marks_touch_clear_and_services_timeout(self):
        rows, events, _, _, _, _ = self.exercise(
            interruption="touch", eye_tracking_enabled=False, config_updates={
                "sync_override": True, "timeout_duration_seconds": 0.8,
                "sync_bar": {"enabled": True, "interval_mean_seconds": 0.5, "interval_variance_seconds": 0},
            },
        )
        visual, sync = self.assert_sync_matches_exposure_flips(events)
        cleared = int(visual[1]["task_time_ns"])
        resumed = int(visual[2]["task_time_ns"])
        self.assertEqual(rows[0]["outcome"], "touch")
        self.assertLess(cleared - int(visual[0]["task_time_ns"]), 100_000_000)
        self.assertEqual([e["sync_phase"] for e in sync if cleared < int(e["task_time_ns"]) < resumed],
                         ["1"])
        self.assertGreaterEqual(resumed - cleared, 800_000_000)
        self.assertLessEqual(resumed - cleared, 835_000_000)

    def test_event_driven_sync_can_resume_from_an_extended_blink_gap(self):
        rows, events, starts, _, _, _ = self.exercise(
            gaze_delay_s=0.02, gaze_blinks=((0.15, 0.52),), config_updates={
                "sync_override": True, "fixation_blink_tolerance_s": 0.5,
                "sync_bar": {"enabled": True, "interval_mean_seconds": 0.25, "interval_variance_seconds": 0},
            },
        )
        visual, sync = self.assert_sync_matches_exposure_flips(events)
        cleared = int(visual[1]["task_time_ns"])
        resumed = int(visual[2]["task_time_ns"])
        self.assertEqual([e["sync_phase"] for e in sync if cleared < int(e["task_time_ns"]) < resumed],
                         ["1"])
        self.assertGreaterEqual(resumed - int(visual[0]["task_time_ns"]), 540_000_000)
        self.assertEqual(len(starts), 1)
        self.assertEqual([row["completed"] for row in rows], ["1"] * 3)
        self.assertFalse(any(int(r["main_display_transition_misses"]) for r in rows))

    def test_event_driven_sync_clears_visible_image_on_experimenter_exit(self):
        rows, events, _, _, _, _ = self.exercise(
            interruption="exit", eye_tracking_enabled=False, config_updates={
                "sync_override": True, "sync_bar": {"enabled": True},
            },
        )
        visual, sync = self.assert_sync_matches_exposure_flips(events)
        self.assertEqual([row["outcome"] for row in rows], ["experimenter_exit"])
        self.assertEqual(len(sync), 2)
        self.assertLess(int(visual[1]["task_time_ns"]) - int(visual[0]["task_time_ns"]), 100_000_000)

    def test_sync_override_is_opt_in_and_requires_enabled_sync(self):
        for cfg in (
            {"sync_bar": {"enabled": True, "interval_mean_seconds": 1, "interval_variance_seconds": 0}},
            {"sync_bar": {"enabled": False}, "sync_override": True},
        ):
            with self.subTest(cfg=cfg):
                rows, events, _, _, _, win = self.exercise(
                    eye_tracking_enabled=False, config_updates={**cfg, "n": 1},
                )
                self.assertEqual(len(rows), 1)
                self.assertFalse(any(e["event"] == "sync_bar_flip" for e in events))
                self.assertTrue(win.scenes[0])
                self.assertAlmostEqual(win.flips[0] - win.anchor_ns, 1e9 / 60, delta=1)

    def test_manual_target_exists_only_during_actual_dot_or_stimulus_display(self):
        _, _, starts, _, _, win = self.exercise(config_updates={'center_point': [30, 40]})
        for ns, target in self.last_recalibration_targets:
            displayed = [(flip, scene) for flip, scene in zip(win.flips, win.scenes) if flip <= ns]
            if not displayed:
                self.assertIsNone(target)
                continue
            flip, scene = displayed[-1]
            if scene or flip in [round(onset * 1e9) for onset in starts]:
                self.assertEqual(target, ((30, 40), flip / 1e9))
            else:
                self.assertIsNone(target)

    def test_real_detector_continues_across_stimuli_grey_and_rewards_with_latency(self):
        rows, events, starts, _, pump, _ = self.exercise(
            gaze_delay_s=0.02, config_updates={'n': 8},
        )
        self.assertEqual(len(starts), 1)
        self.assertEqual([row['completed'] for row in rows], ['1'] * 8)
        self.assertEqual(sum(e['event'] == 'fixation_accepted' for e in events), 1)
        self.assertFalse(any(e['event'] in ('timeout_interval', 'fixation_broken') for e in events))
        visual = [e['event'] for e in events if e['event'] in ('option_1_dot', 'option_1_on', 'option_1_off')]
        self.assertEqual(visual, ['option_1_dot'] + ['option_1_on', 'option_1_off'] * 8)
        self.assertGreater(len(pump.request_times), 3)
        for trial in range(1, 9):
            flips = [int(e['task_time_ns']) for e in events if e['trial_num'] == str(trial)
                     and e['event'] in ('option_1_on', 'option_1_off')]
            self.assertEqual(flips[1] - flips[0], 100_000_000)

    def test_tolerated_blinks_invalidate_exposures_but_preserve_bout_and_cadence(self):
        for blink in ((0, 0.125), (0.05, 0.08), (0.05, 0.25), (0.09, 0.12),
                      (0.15, 0.35), (0.16, 0.35)):
            with self.subTest(blink=blink):
                rows, events, starts, _, pump, win = self.exercise(
                    gaze_delay_s=0.02, gaze_blinks=(blink,),
                    config_updates={'n': 8, 'automatic_recalibration': True},
                )
                self.assertEqual(len(starts), 1)
                overlaps = blink[0] < 0.1
                self.assertEqual([row['completed'] for row in rows], ['0'] * overlaps + ['1'] * 8)
                if overlaps:
                    self.assertEqual(rows[0]['outcome'], 'blink')
                    self.assertEqual(rows[0]['completed_trials'], '0')
                self.assertEqual(sum(e['event'] == 'fixation_accepted' for e in events), 1)
                self.assertEqual(self.last_gate.recalibration.update_count, 1)
                self.assertFalse(any(e['event'] in ('timeout_interval', 'fixation_broken') for e in events))
                samples = self.last_gaze_samples
                blink_indices = [i for i, (_, _, reason) in enumerate(samples) if reason == 'blink']
                blink_observed = samples[blink_indices[0]][1]
                clear_observed = samples[blink_indices[-1] + 1][1]
                onsets = [ns for ns, scene in zip(win.flips, win.scenes) if scene]
                earliest = max(onsets[0] + 200_000_000, clear_observed)
                self.assertGreaterEqual(onsets[1], earliest)
                self.assertLess(onsets[1] - earliest, 1e9 / 60 + 2_000_000)
                self.assertFalse(any(blink_observed <= round(at * 1e9) < clear_observed
                                     for at in pump.request_times))
                for trial in range(1, len(rows) + 1):
                    flips = [int(e['task_time_ns']) for e in events if e['trial_num'] == str(trial)
                             and e['event'] in ('option_1_on', 'option_1_off')]
                    self.assertEqual(flips[1] - flips[0], 100_000_000)
                self.assertTrue(all(row['main_display_transition_misses'] == '0' for row in rows))
                self.assertTrue(all(b - a == 200_000_000 for a, b in zip(onsets[1:], onsets[2:])))

    def test_ephys_blink_excludes_full_exposure_without_shifting_frames(self):
        rows, _, starts, generated, _, win = self.exercise(
            gaze_delay_s=0.02, gaze_blinks=((0, 0.26),),
            config_updates={'n': 3, 'duration': 0.25, 'iti': 0.25, 'fixation_blink_tolerance_s': 0.3},
        )
        self.assertEqual(len(starts), 1)
        self.assertEqual(generated, 3)
        self.assertEqual([r['outcome'] for r in rows], ['blink'] + ['completed'] * 3)
        self.assertEqual([r['completed_trials'] for r in rows], ['0', '1', '2', '3'])
        onsets = [ns for ns, scene in zip(win.flips, win.scenes) if scene]
        self.assertEqual([ns - onsets[0] for ns in onsets], [i * 500_000_000 for i in range(4)])
        self.assertTrue(all(row['main_display_transition_misses'] == '0' for row in rows))

    def test_long_blink_times_out_while_next_stimulus_is_waiting(self):
        rows, events, starts, _, _, _ = self.exercise(
            gaze_delay_s=0.02, gaze_blinks=((0.15, 0.65),), config_updates={'n': 8},
        )
        self.assertEqual(len(starts), 2)
        self.assertEqual([row['completed'] for row in rows], ['1'] * 8)
        self.assertEqual(sum(e['event'] == 'fixation_broken' for e in events), 1)
        self.assertEqual(sum(e['event'] == 'timeout_interval' for e in events), 1)
        self.assertEqual(sum(e['event'] == 'fixation_accepted' for e in events), 2)
        timeout = next(e for e in events if e['event'] == 'timeout_interval')
        first = next(e for e in events if e['event'] == 'option_1_on')
        elapsed = int(timeout['task_time_ns']) - int(first['task_time_ns'])
        self.assertGreaterEqual(elapsed, 450_000_000)
        self.assertLess(elapsed, 500_000_000)
        second_on = [e for e in events if e['event'] == 'option_1_on'][1]
        second_dot = [e for e in events if e['event'] == 'option_1_dot'][1]
        self.assertGreater(int(second_on['task_time_ns']), int(second_dot['task_time_ns']))

    def test_zero_blink_tolerance_restores_immediate_loss(self):
        rows, events, starts, _, _, _ = self.exercise(
            gaze_delay_s=0.02, gaze_blinks=((0.15, 0.35),),
            config_updates={'n': 8, 'fixation_blink_tolerance_s': 0},
        )
        self.assertEqual(len(starts), 2)
        self.assertEqual([row['completed'] for row in rows], ['1'] * 8)
        self.assertEqual(sum(e['event'] == 'fixation_broken' for e in events), 1)
        first = next(e for e in events if e['event'] == 'option_1_on')
        timeout = next(e for e in events if e['event'] == 'timeout_interval')
        self.assertLess(int(timeout['task_time_ns']) - int(first['task_time_ns']), 200_000_000)

    def test_recalibration_config_corrects_once_per_accepted_acquisition(self):
        for interruption in (None, 'grey'):
            with self.subTest(interruption=interruption):
                rows, events, starts, _, _, _ = self.exercise(
                    gaze_delay_s=0.02, gaze_break_phase=interruption, gaze_position=(.02, -.02),
                    config_updates=dict(n=8, automatic_recalibration=True, x_scale=1, y_scale=1),
                )
                expected = 1 if interruption is None else 2
                recalibration = self.last_gate.recalibration
                self.assertEqual(len(starts), expected)
                self.assertEqual(recalibration.update_count, expected)
                self.assertEqual(sum(e['event'] == 'fixation_accepted' for e in events), expected)
                self.assertEqual(sum(int(row['completed']) for row in rows), 8)
                offset = .001 if expected == 1 else .00195
                self.assertAlmostEqual(recalibration.calibration.x_offset, -offset)
                self.assertAlmostEqual(recalibration.calibration.y_offset, offset)
                settings = json.loads(next(m['message'].removeprefix('rsvp_settings ')
                    for m in self.last_messages if m['message'].startswith('rsvp_settings ')))
                self.assertTrue(settings['gate']['automatic_recalibration'])

    def test_real_detector_reacquires_only_after_loss_during_stimulus_or_grey(self):
        for phase in ('stimulus', 'grey'):
            with self.subTest(phase=phase):
                rows, events, starts, _, _, _ = self.exercise(
                    gaze_delay_s=0.02, gaze_break_phase=phase, config_updates={'n': 8},
                )
                self.assertEqual(len(starts), 2)
                self.assertEqual(sum(int(r['completed']) for r in rows), 8)
                self.assertEqual(len(rows), 9 if phase == 'stimulus' else 8)
                self.assertEqual(sum(e['event'] == 'fixation_accepted' for e in events), 2)
                self.assertEqual(sum(e['event'] == 'fixation_broken' for e in events), 1)
                timeout = next(e for e in events if e['event'] == 'timeout_interval')
                second_dot = [e for e in events if e['event'] == 'option_1_dot'][1]
                self.assertGreaterEqual(int(second_dot['task_time_ns']) - int(timeout['task_time_ns']), 300_000_000)
                self.assertEqual([r['trial_num'] for r in rows], [str(i) for i in range(1, len(rows) + 1)])

    def test_manual_juice_from_keyboard_and_preview_preserves_trial_timing(self):
        for source in ('keyboard', 'button'):
            with self.subTest(source=source):
                rows, events, _, _, pump, _ = self.exercise(
                    with_preview=source == 'button', manual_source=source,
                )
                manual = [m for m in self.last_messages if m['message'].startswith('manual_reward ')]
                self.assertEqual(len(manual), 1)
                self.assertIn('trial_num=1 pump_pulse_time=0.01', manual[0]['message'])
                self.assertEqual([r['completed'] for r in rows], ['1'] * 3)
                edges = [e for e in events if e['event'] == 'pump_on']
                self.assertTrue(any(e['task_time_ns'] == manual[0]['task_time_ns'] for e in edges))
                for row in rows:
                    visual = [int(e['task_time_ns']) for e in events
                              if e['trial_num'] == row['trial_num'] and e['event'] in ('option_1_on', 'option_1_off')]
                    self.assertEqual(visual[1] - visual[0], 100_000_000)

    def test_disabled_tracking_starts_on_first_flip_without_fixation_events(self):
        rows, events, starts, generated, pump, win = self.exercise(
            eye_tracking_enabled=False, network=True,
            # These inactive gaze/cue settings must neither be needed nor used.
            config_updates=dict(fixation_criteria_s=None, fixation_window_radius=None,
                                broken_fixation_timeout=-1, fixation_blink_tolerance_s=None, dot_size=None),
        )
        self.assertTrue(win.scenes[0])
        self.assertEqual(win.flips[0] - win.anchor_ns, round(1e9 / 60))
        self.assertEqual(starts, [])
        self.assertEqual(generated, 3)
        self.assertEqual([r['completed'] for r in rows], ['1'] * 3)
        self.assertFalse({'option_1_dot', 'fixation_accepted', 'fixation_broken'} & {e['event'] for e in events})
        self.assertLess(pump.request_times[0], win.flips[0] / 1e9)
        self.assertGreaterEqual(len(pump.request_times), 2)
        settings = json.loads(next(m['message'].removeprefix('rsvp_settings ')
                                   for m in self.last_messages if m['message'].startswith('rsvp_settings ')))
        self.assertEqual(settings['gate'], {'eye_tracking_enabled': False})
        self.assertNotIn('dot_size', settings['presentation'])
        self.assertNotIn('fixation_accept_fraction', settings['implementation'])
        self.assertEqual([m['row'] for m in self.last_network if m['type'] == 'event_log'], events)
        self.assertEqual([m['row'] for m in self.last_network if m['type'] == 'behavior_log'], rows)

    def test_disabled_tracking_resumes_automatically_after_touch_timeout(self):
        rows, events, starts, _, pump, _ = self.exercise(eye_tracking_enabled=False, interruption='touch')
        self.assertEqual(starts, [])
        self.assertEqual([r['trial_num'] for r in rows], ['1', '2', '3', '4'])
        self.assertEqual([r['completed'] for r in rows], ['0', '1', '1', '1'])
        self.assertEqual(rows[0]['outcome'], 'touch')
        self.assertFalse({'option_1_dot', 'fixation_accepted', 'fixation_broken'} & {e['event'] for e in events})
        timeout = next(e for e in events if e['event'] == 'timeout_interval')
        resumed = next(e for e in events if e['event'] == 'option_1_on' and e['trial_num'] == '2')
        delay_ns = int(resumed['task_time_ns']) - int(timeout['task_time_ns'])
        self.assertGreaterEqual(delay_ns, 400_000_000)
        self.assertLess(delay_ns, 400_000_000 + 1e9 / 60 + 2_000_000)
        reward_onsets = [int(e['task_time_ns']) for e in events if e['event'] == 'pump_on']
        self.assertFalse(any(int(timeout['task_time_ns']) <= t < int(timeout['task_time_ns']) + 400_000_000
                             for t in reward_onsets))
        self.assertTrue(any(int(timeout['task_time_ns']) + 400_000_000 <= t <= int(resumed['task_time_ns'])
                            for t in reward_onsets))

    def test_preview_edits_apply_between_trials_with_matching_circles_and_audit_logs(self):
        edits = dict(pump_pulse_time=0.02, fixation_reward_interval=0.12, fixation_window_radius=60)
        rows, events, starts, _, pump, _ = self.exercise(
            with_preview=True, live_edits=edits, network=True,
            config_updates=dict(center_point=[20, -30], fixation_reward_jitter=0.01),
        )
        self.assertEqual(len(starts), 1, 'Edits must not restart an accepted fixation')
        self.assertEqual([r['pump_pulse_time'] for r in rows], ['0.01', '0.02', '0.02'])
        self.assertEqual([r['fixation_reward_interval'] for r in rows], ['0.3', '0.12', '0.12'])
        self.assertEqual([r['fixation_window_radius'] for r in rows], ['100.0', '60.0', '60.0'])
        applied = [m for m in self.last_messages if m['message'].startswith('live_setting ')
                   and json.loads(m['message'].removeprefix('live_setting '))['phase'] == 'applied']
        self.assertEqual(len(applied), 3)
        off1 = next(e for e in events if e['event'] == 'option_1_off' and e['trial_num'] == '1')
        on2 = next(e for e in events if e['event'] == 'option_1_on' and e['trial_num'] == '2')
        for row in applied:
            self.assertGreaterEqual(int(row['task_time_ns']), int(off1['task_time_ns']))
            self.assertLessEqual(int(row['task_time_ns']), int(on2['task_time_ns']))
        self.assertEqual({call.kwargs['duration_s'] for call in pump.request.call_args_list}, {0.01, 0.02})
        self.assertGreaterEqual(len(pump.request_times), 3)
        self.assertTrue(all(0.11 <= b - a <= 0.14 for a, b in zip(pump.request_times[1:], pump.request_times[2:])))
        scenes = [call.kwargs for call in self.last_preview.show_static_scene.call_args_list]
        self.assertEqual(scenes[0]['circles'], [dict(pos=(20, -30), radius=100, color=(210,210,210), line_width=2)])
        self.assertEqual(scenes[-1]['circles'][0]['radius'], self.last_gate.fixation_window_radius)
        self.assertEqual(scenes[-1]['circles'][0]['radius'], 60)
        self.assertTrue(any(s['images'] and s['circles'] for s in scenes))
        self.assertTrue(any(s['dots'] and s['circles'] for s in scenes))
        self.assertEqual([m['row'] for m in self.last_network if m['type'] == 'behavior_log'], rows)

    def test_preview_can_edit_radius_while_waiting_for_fixation(self):
        rows, events, _, _, _, _ = self.exercise(
            with_preview=True, live_edits=dict(fixation_window_radius=80), edit_phase='cue',
        )
        self.assertTrue(all(row['fixation_window_radius'] == '80.0' for row in rows))
        scenes = [call.kwargs for call in self.last_preview.show_static_scene.call_args_list]
        self.assertTrue(any(s['dots'] and s['circles'][0]['radius'] == 80 for s in scenes))
        self.assertEqual(sum(e['event'] == 'option_1_dot' for e in events), 1)

    def test_disabled_tracking_has_reward_controls_without_an_unused_radius(self):
        rows, _, _, _, _, _ = self.exercise(
            eye_tracking_enabled=False, with_preview=True,
            live_edits=dict(pump_pulse_time=0.02, fixation_reward_interval=0.2),
        )
        self.assertEqual(set(self.last_live_settings.values), {'pump_pulse_time', 'fixation_reward_interval'})
        self.assertEqual(rows[-1]['pump_pulse_time'], '0.02')
        self.assertEqual(rows[-1]['fixation_reward_interval'], '0.2')
        self.assertEqual(rows[-1]['fixation_window_radius'], '')
        self.assertTrue(all(not c.kwargs['circles'] for c in self.last_preview.show_static_scene.call_args_list))

    def test_completed_and_total_counts_and_timeout_reacquisition(self):
        for interruption in (None, 'touch', 'fixation_broken'):
            with self.subTest(interruption=interruption):
                rows, events, starts, generated, pump, win = self.exercise(interruption=interruption)
                self.assertEqual(len(rows), 3 if interruption is None else 4)
                self.assertEqual(sum(int(r['completed']) for r in rows), 3)
                self.assertEqual([int(r['trial_num']) for r in rows], list(range(1,len(rows)+1)))
                self.assertEqual(generated, len(rows))
                if interruption is not None:
                    self.assertEqual(rows[0]['outcome'], interruption)
                    onset = next(e for e in events if e['event'] == 'option_1_on')
                    offset = next(e for e in events if e['event'] == 'option_1_off')
                    self.assertLess(int(offset['task_time_ns']) - int(onset['task_time_ns']), 100_000_000)
                    timeout = next(e for e in events if e['event'] == 'timeout_interval')
                    cue = [e for e in events if e['event'] == 'option_1_dot'][1]
                    self.assertGreaterEqual(int(cue['task_time_ns']) - int(timeout['task_time_ns']),
                                            (0.4 if interruption=='touch' else 0.3) * 1e9)
                    self.assertFalse(any(starts[0] + 0.16 < at < starts[1] + 0.1
                                         for at in pump.request_times))
                self.assertEqual(rows[-1]['completed_trials'], '3')
                pump.stop.assert_called_once()

    def test_log_partition_and_pre_trial_information(self):
        rows, events, _, _, _, _ = self.exercise(interruption='touch')
        settings_row = next(m for m in self.last_messages if m['message'].startswith('rsvp_settings '))
        settings = json.loads(settings_row['message'].removeprefix('rsvp_settings '))
        self.assertEqual(settings['stimuli']['n_lum_levels'], 1)
        self.assertEqual(settings['stimuli']['sampling'], 'uniform_base_pairs_and_luminance_with_replacement')
        self.assertTrue(settings['stimuli']['colors_tsv'].endswith('/colors'))
        self.assertEqual(settings['gate']['fixation_criteria_s'], 0.1)
        self.assertEqual(settings['gate']['fixation_blink_tolerance_s'], 0.3)
        self.assertEqual(settings['gate']['max_sample_age_s'], EyeTrackingSettings().uart.max_sample_age_s)
        self.assertEqual(settings['presentation']['duration_s'], 0.1)
        self.assertEqual(settings['reward']['fixation_reward_jitter'], 0.05)
        self.assertEqual(settings['hardware'], {'enabled': False})
        self.assertNotIn('hold', settings)
        self.assertNotIn('choice_time_s', settings['presentation'])
        self.assertNotIn('reward_space_tsv', settings['stimuli'])
        self.assertEqual(set(rows[0]), set(BEHAVIOR_FIELDS))
        for row in rows:
            self.assertEqual((row['shape_0'], row['color_0'], row['lum_0']), ('2', '4', '7'))
            self.assertEqual((row['shape_id_0'], row['color_id_0']), ('17', '302'))
            for field in ('choice_made_index', 'reward_level', 'actual_duration',
                          'requested_duration', 'stimulus_on_task_time_ns', 'stimulus_off_task_time_ns'):
                self.assertNotIn(field, row)
        loaded = [m for m in self.last_messages if m['message'].startswith('trial_loaded ')]
        positions = [m for m in self.last_messages if m['message'].startswith('position_assigned ')]
        timing = [m for m in self.last_messages if m['message'].startswith('main_display_timing ')]
        onsets = [e for e in events if e['event'] == 'option_1_on']
        self.assertEqual(len(loaded), len(rows))
        self.assertEqual(len(positions), len(rows))
        self.assertEqual(len(timing), len(rows))
        for trial, message, position, onset in zip(range(1, len(rows)+1), loaded, positions, onsets):
            self.assertIn(f'trial_num={trial} trial_option_meta=[(2, 4, 7)]', message['message'])
            self.assertIn('trial_options=[(17, 302)]', message['message'])
            self.assertIn(f'trial_num={trial} option_num=1 screen_px=(0.0, 0.0)', position['message'])
            self.assertLessEqual(int(message['task_time_ns']), int(onset['requested_task_time_ns']))
            self.assertLess(int(settings_row['task_time_ns']), int(onset['task_time_ns']))
        for prefix in ('session_start ', 'resolved_screens ', 'resolved_main_scene_size ',
                       'timing_quantization_global ', 'task_ready ', 'session_end '):
            self.assertTrue(any(m['message'].startswith(prefix) for m in self.last_messages), prefix)

    def test_shared_event_codes_and_actual_timeout_flip(self):
        rows, events, _, _, _, _ = self.exercise(interruption='touch')
        for name, code, kind in (('option_1_dot', '1001', 'frame_flip'), ('option_1_on', '1101', 'frame_flip'),
                                 ('option_1_off', '1201', 'frame_flip'), ('inter_trial_interval', '5', 'lifecycle')):
            matching = [e for e in events if e['event'] == name]
            self.assertTrue(matching)
            self.assertTrue(all(e['event_code'] == code and e['event_type'] == kind for e in matching))
        first_off = next(e for e in events if e['event'] == 'option_1_off')
        timeout = next(e for e in events if e['event'] == 'timeout_interval')
        for field in ('task_time_ns', 'requested_task_time_ns', 'trial_num'):
            self.assertEqual(first_off[field], timeout[field])
        self.assertEqual([e['trial_num'] for e in events if e['event'] == 'inter_trial_interval'], ['2', '3', '4'])
        self.assertFalse({'stimulus_on','stimulus_off','stimulus_dot','gray_inter_stimulus','choice_start','reward_interval'}
                         & {e['event'] for e in events})
        self.assertTrue(all(e['trial_num'] == '' for e in events if e['event'] in ('option_1_dot','fixation_accepted')))
        self.assertEqual({v['event'] for v in self.last_code_library.values()}, {e['event'] for e in events})

    def test_network_stream_has_metadata_and_exact_relevant_tsv_rows(self):
        rows, events, _, _, _, _ = self.exercise(interruption='touch', network=True)
        self.assertEqual(self.last_network[0]['type'], 'block_start')
        metadata = self.last_network[0]['metadata']
        self.assertEqual(metadata['task_name'], 'rsvp')
        self.assertEqual(metadata['subject'], 'Test')
        self.assertEqual(metadata['block_config_name'], 'test')
        self.assertEqual(metadata['config_file_name'], 'ephys_rsvp_fixation.json')
        self.assertEqual([m['row'] for m in self.last_network if m['type'] == 'event_log'], events)
        self.assertEqual([m['row'] for m in self.last_network if m['type'] == 'behavior_log'], rows)
        self.assertEqual({m['type'] for m in self.last_network}, {'block_start','event_log','behavior_log'})
        self.assertTrue(all(m['block_id'] == metadata['block_id'] for m in self.last_network))
        timeout_index = next(i for i, m in enumerate(self.last_network)
                             if m['type'] == 'event_log' and m['row']['event'] == 'timeout_interval')
        first_behavior_index = next(i for i, m in enumerate(self.last_network) if m['type'] == 'behavior_log')
        self.assertLess(timeout_index, first_behavior_index)
        self.assertTrue({'pump_on', 'pump_off'} <= {e['event'] for e in events})
        acquisitions = [e for e in events if e['event'] == 'fixation_accepted']
        onsets = [e for e in events if e['event'] == 'option_1_on']
        for acquisition in acquisitions:
            next_onset = next(e for e in onsets if int(e['task_time_ns']) > int(acquisition['task_time_ns']))
            reward = next(e for e in events if e['event'] == 'pump_on' and
                          int(acquisition['task_time_ns']) <= int(e['task_time_ns']) < int(next_onset['task_time_ns']))
            self.assertEqual(reward['trial_num'], '')

    def test_touches_during_cue_or_iti_do_not_create_phantom_trials(self):
        for interruption in ('touch_waiting', 'touch_iti'):
            with self.subTest(interruption=interruption):
                rows, events, starts, generated, pump, _ = self.exercise(interruption=interruption)
                self.assertEqual(len(rows), 3)
                self.assertEqual([int(r['completed']) for r in rows], [1, 1, 1])
                self.assertEqual(len(starts), 2)
                self.assertEqual(generated, 3)
                self.assertEqual(sum(e['event'] == 'screen_touch' for e in events), 1)
                loaded = [m for m in self.last_messages if m['message'].startswith('trial_loaded ')]
                self.assertEqual(len(loaded), len(rows))
                if interruption == 'touch_waiting':
                    self.assertGreaterEqual(pump.request_times[0], starts[1] + 0.1)

    def test_fixed_positions_false_is_rejected_before_task_setup(self):
        task = load_rsvp()
        with patch.object(task,'validate_config'), self.assertRaisesRegex(ValueError,'fixed_positions'):
            task.run_task({'fixed_positions':False}, screen_config={})
        task.utils.setup_task_window.assert_not_called()
