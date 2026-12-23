import csv
import json
from pathlib import Path
import tempfile
import unittest

from reconstruction.timeline import load_block


class TimelineTests(unittest.TestCase):
    def block(self, task='active_foraging', *, events=(), messages=(), behavior=(), updates=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name)
        config = dict(image_size=[20, 30], dot_size=10, dot_color=[50, 50, 50],
                      init_dot_color=[100, 100, 100], center_point=[10, -20])
        config.update(updates or {})
        (path / 'config.json').write_text(json.dumps(config))
        def write(name, rows):
            if not rows:
                return
            fields = list(dict.fromkeys(key for row in rows for key in row))
            with (path / name).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t')
                writer.writeheader()
                writer.writerows(rows)
        write('event_log.tsv', [{**dict(task_time_ns=t, event=e, trial_num=trial, event_type='frame_flip'), **kw}
                                for t, e, trial, kw in events])
        write('message_log.tsv', [dict(task_time_ns=0, message=f'session_start task={task}'),
                                 dict(task_time_ns=1, message='resolved_main_scene_size native_size=800x600 subject_size=800x600'),
                                 *[dict(task_time_ns=t, message=m) for t, m in messages]])
        write('behavior_log.tsv', list(behavior))
        return path

    def metadata(self):
        return [(2, 'trial_loaded trial_num=1 trial_option_meta=[(2, 3, 4), (5, 6, 7)]'),
                (3, 'position_assigned trial_num=1 option_num=1 screen_px=(-100, 0)'),
                (4, 'position_assigned trial_num=1 option_num=2 screen_px=(100, 0)')]

    def test_sequential_memory_uses_actual_atomic_flips_and_retained_dots(self):
        block = self.block(messages=self.metadata(), events=[
            (100, 'option_1_dot', 1, {}), (200, 'option_1_on', 1, {}),
            (300, 'option_1_off', 1, {}), (300, 'inter_stimulus_interval', 1, {}),
            (400, 'option_2_dot', 1, {}), (500, 'option_2_on', 1, {}),
            (600, 'option_2_off', 1, {}), (600, 'choice_start', 1, {}),
            (800, 'grey_inter_trial_interval', 1, {}),
        ])
        timeline = load_block(block)
        self.assertEqual([e.task_time_ns for e in timeline.scenes], [100, 200, 300, 400, 500, 600, 800])
        self.assertEqual(timeline.scenes[1].scene['stimuli'][0]['shape_index'], 2)
        self.assertEqual(timeline.scenes[2].scene['stimuli'], [])
        self.assertEqual(timeline.scenes[2].scene['dots'][0]['color'], [50, 50, 50])
        self.assertEqual(len(timeline.scenes[3].scene['dots']), 2)
        self.assertEqual(timeline.scenes[3].scene['dots'][1]['color'], [100, 100, 100])
        self.assertEqual(timeline.scenes[5].scene['cross']['color'], (0, 0, 0))
        self.assertEqual(timeline.scenes[-1].scene['dots'], [])
        self.assertEqual(timeline.scenes[-1].scene['cross']['color'], (255, 255, 255))

    def test_rsvp_uses_logged_position_and_interrupted_trial_metadata(self):
        block = self.block('rsvp', messages=[(2, 'trial_loaded trial_num=1 trial_option_meta=[(2, 3, 4)]')],
                           events=[(100, 'option_1_dot', '', {}), (200, 'option_1_on', 1, {}),
                                   (250, 'option_1_off', 1, {}), (250, 'timeout_interval', 1, {})])
        timeline = load_block(block)
        self.assertEqual(timeline.task, 'rsvp')
        self.assertEqual(timeline.scenes[0].scene['dots'][0]['position'], (10, -20))
        self.assertEqual(timeline.scenes[1].scene['stimuli'][0]['position'], (10, -20))
        self.assertFalse(timeline.scenes[1].scene['cross_on_top'])
        self.assertEqual(timeline.scenes[2].scene['stimuli'], [])
        self.assertTrue(all(event.scene['cross']['color'] == (0, 0, 0) for event in timeline.scenes))

    def test_simultaneous_gaze_choice_retains_only_revealed_option(self):
        block = self.block(messages=self.metadata(), updates={'sequential': False, 'is_memory': False,
                           'wait_for_saccade_on_dot': True}, events=[
            (100, 'options_dot', 1, {}), (100, 'choice_start', 1, {}),
            (200, 'option_2_on', 1, {}), (300, 'option_2_off', 1, {}),
            (300, 'option_1_on', 1, {})])
        timeline = load_block(block)
        self.assertEqual(timeline.scenes[0].scene['stimuli'], [])
        self.assertEqual(timeline.scenes[1].scene['stimuli'][0]['shape_index'], 5)
        self.assertEqual(len(timeline.scenes[2].scene['stimuli']), 1)
        self.assertEqual(timeline.scenes[2].scene['stimuli'][0]['shape_index'], 2)

    def test_feedback_prefers_actual_flip_logs_and_marks_legacy_estimates(self):
        for exact in (False, True):
            with self.subTest(exact=exact):
                events = [(100, 'onset_cue_on', 1, {}), (150, 'cue_touch', 1, {'event_type': 'interaction'})]
                if exact:
                    events += [(170, 'onset_cue_pressed', 1, {}), (200, 'onset_cue_reset', 1, {})]
                block = self.block(events=events)
                timeline = load_block(block)
                self.assertEqual(timeline.scenes[1].task_time_ns, 170 if exact else 150)
                self.assertEqual(timeline.scenes[1].estimated, not exact)
                self.assertTrue(timeline.scenes[1].scene['initiation']['pressed'])
                if exact:
                    self.assertFalse(timeline.scenes[-1].scene['initiation']['pressed'])

    def test_missing_positions_fail_instead_of_resampling(self):
        block = self.block(messages=self.metadata()[:1], events=[(100, 'option_1_on', 1, {})])
        with self.assertRaisesRegex(ValueError, 'Missing recorded position'):
            load_block(block)

    def test_context_and_footer_mask_keep_sync_overlay(self):
        block = self.block(updates={'block_context_symbol': 'B', 'sync_bar': {'enabled': True, 'height': 25}},
                           events=[(100, 'sync_bar_flip', '', {'sync_phase': 1}),
                                   (200, 'block_context_on', '', {}), (300, 'block_context_off', '', {}),
                                   (400, 'sync_end_begin', '', {'event_type': 'lifecycle'})])
        timeline = load_block(block)
        self.assertEqual(timeline.scenes[1].scene['context']['symbol'], 'B')
        self.assertIsNone(timeline.scenes[-1].scene['cross'])
        self.assertEqual(timeline.scenes[-1].scene['sync'], {'phase': 1, 'height': 25})

    def test_aligned_rsvp_sync_and_stimulus_share_one_scene_per_swap(self):
        block = self.block('rsvp', updates={'sync_bar': {'enabled': True}},
                           messages=[(2, 'trial_loaded trial_num=1 trial_option_meta=[(2, 3, 4)]')],
                           events=[(100, 'sync_bar_flip', '', {'sync_phase': 1}),
                                   (101, 'sync_signal_on', '', {'event_type': 'signal'}),
                                   (100, 'option_1_on', 1, {}),
                                   (200, 'sync_bar_flip', '', {'sync_phase': 0}),
                                   (201, 'sync_signal_off', '', {'event_type': 'signal'}),
                                   (200, 'option_1_off', 1, {})])
        onset, offset = load_block(block).scenes
        self.assertEqual(onset.events, ('sync_bar_flip', 'option_1_on'))
        self.assertEqual(onset.scene['sync']['phase'], 1)
        self.assertEqual(len(onset.scene['stimuli']), 1)
        self.assertEqual(offset.events, ('sync_bar_flip', 'option_1_off'))
        self.assertEqual(offset.scene['sync']['phase'], 0)
        self.assertEqual(offset.scene['stimuli'], [])

    def test_unknown_visual_event_is_an_error(self):
        with self.assertRaisesRegex(ValueError, 'Unsupported visual event'):
            load_block(self.block(events=[(100, 'future_scene', 1, {})]))

    def test_zero_isi_memory_dot_appears_with_following_stimulus(self):
        block = self.block(messages=self.metadata(), updates={'isi': 0}, events=[
            (100, 'option_1_on', 1, {}), (200, 'option_1_off', 1, {}),
            (200, 'option_2_on', 1, {}), (300, 'choice_start', 1, {})])
        timeline = load_block(block)
        self.assertEqual(timeline.scenes[0].scene['dots'], [])
        self.assertEqual(len(timeline.scenes[1].scene['dots']), 1)
        self.assertEqual(timeline.scenes[1].scene['dots'][0]['position'], (-100, 0))

    def test_nonmemory_choice_delay_removes_last_presentation_dot(self):
        block = self.block(messages=self.metadata(), updates={'is_memory': False}, events=[
            (100, 'option_2_dot', 1, {}), (200, 'option_2_on', 1, {}),
            (300, 'choice_delay_start', 1, {})])
        self.assertEqual(load_block(block).scenes[-1].scene['dots'], [])

    def test_list_metadata_before_optional_trial_options_is_supported(self):
        block = self.block('rsvp', messages=[(1, 'trial_loaded trial_num=1 trial_option_meta=[[2, 3, 4]] trial_options=[(17, 32)]')],
                           events=[(100, 'option_1_on', 1, {})])
        self.assertEqual(load_block(block).scenes[0].scene['stimuli'][0]['shape_index'], 2)

    def test_logged_af_cross_removal_overrides_legacy_config(self):
        messages = [(1, 'active_foraging_settings {"presentation":{"fixation_size":0}}'), *self.metadata()]
        block = self.block(updates={'fixation_size': 32}, messages=messages,
                           events=[(100, 'onset_cue_on', 1, {}), (200, 'choice_start', 1, {})])
        self.assertTrue(all(s.scene['cross'] is None for s in load_block(block).scenes))

    def test_explicit_null_disables_rsvp_cross_but_uses_historical_af_default(self):
        rsvp = self.block('rsvp', updates={'fixation_size': None},
                          events=[(100, 'option_1_dot', '', {})])
        self.assertIsNone(load_block(rsvp).scenes[0].scene['cross'])
        af = self.block(updates={'fixation_size': None}, events=[(100, 'onset_cue_on', 1, {})])
        self.assertEqual(load_block(af).scenes[0].scene['cross']['size'], 32)

    def test_skipped_nonmemory_dot_remains_selectable_at_next_option_and_choice(self):
        messages = self.metadata()[1:] + [
            (2, 'trial_loaded trial_num=1 trial_option_meta=[(2, 3, 4), (5, 6, 7), (8, 9, 10)]'),
            (4, 'position_assigned trial_num=1 option_num=3 screen_px=(300, 0)'),
            (350, 'option_skipped trial_num=1 option_index=2 reason=saccade_timeout')]
        block = self.block(messages=messages, updates={'is_memory': False}, events=[
            (100, 'option_1_dot', 1, {}), (200, 'option_1_on', 1, {}),
            (300, 'option_2_dot', 1, {}), (400, 'option_3_dot', 1, {}),
            (500, 'option_3_on', 1, {}), (600, 'choice_delay_start', 1, {}),
            (700, 'choice_start', 1, {})])
        scenes = load_block(block).scenes
        self.assertEqual(scenes[2].scene['dots'][0]['color'], [100, 100, 100])
        self.assertEqual([d['position'] for d in scenes[3].scene['dots']], [(100, 0), (300, 0)])
        self.assertEqual(scenes[3].scene['dots'][0]['color'], [50, 50, 50])
        for event in scenes[5:]:
            self.assertEqual([d['position'] for d in event.scene['dots']], [(100, 0)])
        self.assertEqual([s['shape_index'] for s in scenes[6].scene['stimuli']], [2, 8])

    def test_final_skipped_memory_dot_changes_color_on_choice_delay(self):
        messages = self.metadata() + [(350, 'option_skipped trial_num=1 option_index=2 reason=saccade_timeout')]
        block = self.block(messages=messages, events=[
            (100, 'option_1_dot', 1, {}), (200, 'option_1_on', 1, {}),
            (300, 'option_2_dot', 1, {}), (400, 'choice_delay_start', 1, {})])
        scenes = load_block(block).scenes
        self.assertEqual(scenes[2].scene['dots'][1]['color'], [100, 100, 100])
        self.assertTrue(all(dot['color'] == [50, 50, 50] for dot in scenes[3].scene['dots']))


if __name__ == '__main__':
    unittest.main()
