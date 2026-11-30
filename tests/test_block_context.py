"""The optional context symbol is a single refresh-locked block prelude."""

import sys
import types
import unittest
from unittest.mock import Mock, patch

from bin.block_context import show_block_context
from bin.screen import ExperimenterPreview
from tests.test_active_foraging_fixation import Display, Stimulus
from tests.test_active_foraging_timing import FakeClock


class BlockContextTests(unittest.TestCase):
    def run_symbol(self, symbol, *, abort=False, with_preview=False):
        clock = FakeClock()
        win = Display(clock)
        win.color, win.colorSpace = (0, 0, 0), 'rgb'
        visual = types.SimpleNamespace(Rect=Mock(side_effect=Stimulus), TextStim=Mock(side_effect=Stimulus))
        psychopy = types.SimpleNamespace(visual=visual, event=types.SimpleNamespace(getKeys=lambda *a: []))
        logger = Mock()
        preview = object.__new__(ExperimenterPreview)
        preview.poll = Mock(return_value=False)
        self.preview_frames = []
        preview._send = lambda payload: self.preview_frames.append((clock.ns, payload))
        with patch.dict(sys.modules, {'psychopy':psychopy}), \
             patch('time.perf_counter', side_effect=clock.seconds), \
             patch('time.perf_counter_ns', side_effect=lambda: clock.ns), \
             patch('time.sleep', side_effect=clock.sleep):
            result = show_block_context(win, symbol, frame_duration_s=1/60, logger=logger,
                rotation_degrees=90, poll_callback=lambda: abort,
                preview=preview if with_preview else None)
        return result, win, visual, logger

    def test_symbol_centered_rotated_and_held_for_one_second(self):
        result, win, visual, logger = self.run_symbol('B')
        self.assertTrue(result)
        self.assertEqual(win.flips[1] - win.flips[0], 1_000_000_000)
        self.assertEqual(visual.TextStim.call_args.kwargs['text'], 'B')
        self.assertEqual(visual.TextStim.call_args.kwargs['ori'], 90)
        self.assertEqual(visual.TextStim.call_args.kwargs['pos'], (0,0))
        self.assertEqual([c.kwargs['event'] for c in logger.log_frame_flip.call_args_list],
                         ['block_context_on', 'block_context_off'])
        self.assertEqual(logger.log_frame_flip.call_args_list[0].kwargs['requested_duration'], 1)

    def test_no_symbol_preserves_existing_behavior(self):
        for symbol in (None, ''):
            result, win, visual, logger = self.run_symbol(symbol)
            self.assertTrue(result)
            self.assertFalse(win.flips)
            visual.TextStim.assert_not_called()
            logger.log_frame_flip.assert_not_called()

    def test_operator_abort_clears_symbol_and_does_not_start_trials(self):
        result, win, _, _ = self.run_symbol('A', abort=True)
        self.assertFalse(result)
        self.assertLess(win.flips[-1] - win.flips[0], 1_000_000_000)

    def test_context_and_blank_are_sent_to_preview_at_the_subject_flips(self):
        for abort in (False, True):
            with self.subTest(abort=abort):
                result, win, _, _ = self.run_symbol('A', abort=abort, with_preview=True)
                self.assertEqual(result, not abort)
                self.assertEqual([ns for ns, _ in self.preview_frames], win.flips)
                self.assertEqual([payload['block_context_symbol'] for _, payload in self.preview_frames], ['A', ''])
                for _, payload in self.preview_frames:
                    self.assertEqual(payload['type'], 'block_context')
                    self.assertEqual(payload['bg_rgb_255'], [128] * 3)
                    self.assertEqual(payload['main_size'], [600, 800])
                    self.assertEqual(payload['main_rotation_deg'], 0)

    def test_no_symbol_does_not_replace_the_preview_scene(self):
        for symbol in (None, ''):
            self.run_symbol(symbol, with_preview=True)
            self.assertFalse(self.preview_frames)
