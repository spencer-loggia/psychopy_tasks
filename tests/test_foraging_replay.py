"""Replay accounting across real block boundaries and simulated RSVP flips."""
import itertools
import json
from pathlib import Path
import pickle
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from bin.foraging_replay import SPACE_KEY, STATE_KEY, RSVPSampler
from interface.experiment_manager import ExperimentManager
from tests import test_rsvp


ROOT = Path(__file__).resolve().parents[1]


class ReplayBlockTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        shutil.copy(ROOT / "event_name_library.json", self.root)
        self.manager = ExperimentManager(
            working_dir=self.root, launch_config_path=self.root / "launch.json",
            launch_config={"initial_state": {}}, subject_name="Yuri", subject_code="Y",
        )
        self.addCleanup(self.manager.finish)

    def prepare(self, task, **settings):
        source = self.root / "source.json"
        source.write_text(json.dumps(settings))
        return self.manager.prepare_block(
            task_name="custom button", launch_value=str(ROOT / "task" / f"{task}.py"),
            config_value=str(source),
        )

    def pool(self):
        return json.loads(self.manager.state_path.read_text())[STATE_KEY]

    def test_invalid_luminance_distribution_fails_before_creating_a_block(self):
        for task in ("active_foraging", "rsvp"):
            for distribution in ([1], [0, 0.5], [True, 0], [float("nan"), 1], [0, 1]):
                with self.subTest(task=task, distribution=distribution), \
                        self.assertRaisesRegex(ValueError, "luminance_level_dist"):
                    self.prepare(task, n_lum_levels=2, luminance_level_dist=distribution,
                                 use_luminance_levels=[0])
        self.assertEqual(list(self.manager.blocks_dir.iterdir()), [])

    def test_add_only_actual_onsets_even_across_abort_and_repeated_items(self):
        block = self.prepare("active_foraging", add_re_present_stimuli=True)
        (block.output_dir / "behavior_log.tsv").write_text(
            "trial_num\tshape_0\tcolor_0\tlum_0\tshape_1\tcolor_1\tlum_1\n"
            "1\t2\t3\t0\t4\t5\t6\n2\t2\t3\t0\t7\t8\t9\n")
        (block.output_dir / "message_log.tsv").write_text(
            "message\ntrial_loaded trial_num=3 trial_option_meta=[(0, 1, 2), (3, 4, 5)]\n"
            "trial_loaded trial_num=4 trial_option_meta=[(0, 1, 2), (3, 4, 5)]\n")
        (block.output_dir / "event_log.tsv").write_text(
            "trial_num\tevent\n1\toption_1_on\n1\toption_1_off\n1\toption_2_dot\n"
            "2\toptions_on\n3\toption_2_on\n3\toption_2_off\n3\toption_2_on\n")
        self.manager.finish_block(block)
        self.manager.finish_block(block)
        expected = [[2, 3, 0], [2, 3, 0], [7, 8, 9], [3, 4, 5], [3, 4, 5]]
        self.assertEqual(self.pool(), expected)
        self.assertEqual(json.loads(block.config_path.read_text())["re_presentation_info"]["num_added"], 5)
        for name in ("active_foraging", "play_video", "rsvp"):
            disabled = self.prepare(name)
            self.assertNotIn(STATE_KEY, json.loads(disabled.config_path.read_text()))
            self.manager.finish_block(disabled)
        self.assertEqual(self.pool(), expected)

    def test_state_override_and_rsvp_consumes_only_valid_completions(self):
        self.manager.state["add_re_present_stimuli"] = True
        af = self.prepare("active_foraging", add_re_present_stimuli=False)
        (af.output_dir / "message_log.tsv").write_text(
            "message\ntrial_loaded trial_num=1 trial_option_meta=[(0, 0, 1), (0, 0, 1), (1, 2, 3)]\n")
        (af.output_dir / "event_log.tsv").write_text("trial_num\tevent\n1\toptions_on\n")
        self.manager.finish_block(af)
        original = self.pool()
        self.assertEqual(original, [[0, 0, 1], [0, 0, 1], [1, 2, 3]])
        self.manager.state["add_re_present_stimuli"] = False
        disabled = self.prepare("active_foraging", add_re_present_stimuli=True)
        self.assertFalse(json.loads(disabled.config_path.read_text())["add_re_present_stimuli"])
        self.manager.finish_block(disabled)
        early = self.prepare("rsvp", re_presentation_prob=1)
        self.manager.finish_block(early)  # process never started
        self.assertEqual(self.pool(), original)
        rsvp = self.prepare("rsvp", re_presentation_prob=0.5)
        self.assertNotIn("add_re_present_stimuli", json.loads(rsvp.config_path.read_text()))
        (rsvp.output_dir / "behavior_log.tsv").write_text(
            "completed\tis_re_presentation\tre_presentation_index\tshape_0\tcolor_0\tlum_0\n"
            "0\t1\t2\t1\t2\t3\n1\t1\t0\t0\t0\t1\n1\t0\t\t0\t0\t1\n")
        self.manager.finish_block(rsvp)
        self.manager.finish_block(rsvp)
        self.assertEqual(self.pool(), original[1:])
        saved = json.loads(rsvp.config_path.read_text())
        self.assertEqual(saved[STATE_KEY], original)
        self.assertEqual(saved["re_presentation_info"], {"num_consumed": 1, "remaining": 2})
        later = self.prepare("rsvp", re_presentation_prob=1)
        self.assertEqual(json.loads(later.config_path.read_text())[STATE_KEY], original[1:])

    def test_replay_matches_the_source_palette_even_when_indices_fit_both(self):
        source = self.root / "source.tsv"
        alternate = self.root / "alternate.tsv"
        source.write_text("id\tr\tg\tb\n0\t128\t128\t128\n1\t8\t8\t8\n2\t16\t16\t16\n")
        alternate.write_text(source.read_text().replace("16", "32"))
        settings = dict(n_shapes=1, n_colors=1, n_lum_levels=2, colors_tsv=source.name)
        af = self.prepare("active_foraging", add_re_present_stimuli=True, **settings)
        (af.output_dir / "message_log.tsv").write_text(
            "message\ntrial_loaded trial_num=1 trial_option_meta=[(0, 0, 1)]\n"
        )
        (af.output_dir / "event_log.tsv").write_text("trial_num\tevent\n1\toption_1_on\n")
        self.manager.finish_block(af)
        self.assertEqual(self.pool(), [[0, 0, 1]])
        with self.assertRaisesRegex(ValueError, "Replay stimulus space"):
            self.prepare("rsvp", re_presentation_prob=1, **dict(settings, colors_tsv=alternate.name))
        self.assertEqual(self.pool(), [[0, 0, 1]])
        rsvp = self.prepare("rsvp", re_presentation_prob=1, **settings)
        config = json.loads(rsvp.config_path.read_text())
        self.assertEqual(config[SPACE_KEY], self.manager.state[SPACE_KEY])
        config["colors_tsv"] = str(alternate)
        with self.assertRaisesRegex(ValueError, "Replay stimulus space"):
            RSVPSampler(config)

    def test_invalid_settings_and_bad_receipts_do_not_consume_entries(self):
        for value in (True, None, -1, 1.1, float("nan"), "0.5"):
            with self.assertRaisesRegex(ValueError, "re_presentation_prob"):
                self.prepare("rsvp", re_presentation_prob=value)
        with self.assertRaisesRegex(ValueError, "add_re_present_stimuli"):
            self.prepare("active_foraging", add_re_present_stimuli=1)
        self.manager.state[STATE_KEY] = [[0, 0, 1]]
        with self.assertRaisesRegex(ValueError, "zero-based"):
            self.prepare("rsvp", re_presentation_prob=1, n_lum_levels=1)
        block = self.prepare("rsvp", re_presentation_prob=1)
        self.assertEqual(block.block_num, 1)
        (block.output_dir / "behavior_log.tsv").write_text(
            "completed\tis_re_presentation\tre_presentation_index\tshape_0\tcolor_0\tlum_0\n"
            "1\t1\t0\t0\t0\t0\n")
        with self.assertRaisesRegex(ValueError, "replay index"):
            self.manager.finish_block(block)
        self.assertEqual(self.manager.state[STATE_KEY], [[0, 0, 1]])


class ReplaySamplerTests(unittest.TestCase):
    def test_worker_reserves_exact_triples_without_replacement_and_keeps_uniform_draws(self):
        pool = [[1, 0, 1], [0, 1, 0], [0, 1, 0]]
        sampler = RSVPSampler(dict(re_presentation_prob=.5, seed=17, **{STATE_KEY: pool}))
        worker = pickle.loads(pickle.dumps(sampler))  # TrialBufferManager uses spawn
        cfg = dict(base_pairs=[(0, 0), (0, 1), (1, 0), (1, 1)], shape_ids=[10, 20],
                   color_id_matrix=[[100, 101], [102, 103]], flat_probs=[.25] * 4,
                   num_afc=1, n_lum_levels=2, n_trials=0, image_size=(2, 2), bg=(0, 0, 0),
                   use_luminance_levels=(0,),
                   total_nonzero=4, shapes={"10": "a.svg", "20": "b.svg"},
                   colors={str(i): (1, 2, 3) for i in range(100, 104)}, seed=7)
        with patch("bin.afc_stimuli.render_afc_stimulus", side_effect=lambda pair, **kw: np.array(pair)):
            rows = [worker(i + 1, cfg) for i in range(30)]
        self.assertEqual(sampler.pool, pool)
        indices = [row["re_presentation_index"] for row in rows]
        self.assertCountEqual([i for i in indices if i is not None], [0, 1, 2])
        self.assertIn(None, indices[:3])
        for row, index in zip(rows, indices):
            if index is not None:
                self.assertEqual(row["trial_option_meta"], [pool[index]])
                pair = [20, 102] if index == 0 else [10, 101]
                self.assertEqual(row["trial_options"], [pair])
                self.assertEqual(next(iter(row["rendered"].values())).tolist(), pair)
            else:
                self.assertEqual(row["trial_option_meta"][0][2], 0)

    def exercise(self, config, **kwargs):
        """Run the real sampler in the simulated RSVP task's worker stub."""
        task = test_rsvp.load_rsvp()
        def buffer(*, trial_generator_func, config, start_idx, **kw):
            ids = itertools.count(start_idx)
            return Mock(get_next_trial=lambda **_: trial_generator_func(next(ids), config))
        task.utils.TrialBufferManager.side_effect = buffer
        runner = test_rsvp.RSVPTaskTests()
        with patch.object(test_rsvp, "load_rsvp", return_value=task), \
                patch("bin.afc_stimuli.render_afc_stimulus", return_value=np.zeros((20, 20, 3))) as render:
            rows, *_ = runner.exercise(config_updates=config, **kwargs)
        warnings = [m["message"] for m in runner.last_messages if m["level"] == "WARN" and STATE_KEY in m["message"]]
        return rows, warnings, render.call_count

    def test_exhausted_missing_and_empty_fall_back_once(self):
        for pool in (None, [], [[0, 0, 0]]):
            cfg = {"re_presentation_prob": 1, "use_luminance_levels": [0]}
            if pool is not None:
                cfg[STATE_KEY] = pool
            rows, warnings, _ = self.exercise(cfg)
            self.assertEqual(len(warnings), 1)
            self.assertIn("exhausted" if pool else "empty", warnings[0])
            self.assertEqual([r["is_re_presentation"] for r in rows], ["1" if pool else "0", "0", "0"])
        rows, warnings, _ = self.exercise({STATE_KEY: [[0, 0, 0]]})
        self.assertEqual(warnings, [])
        self.assertTrue(all(r["re_presentation_index"] == "" for r in rows))

    def test_replay_keeps_recorded_luminance_and_fallback_uses_weights(self):
        rows, warnings, _ = self.exercise({
            "re_presentation_prob": 1, STATE_KEY: [[0, 0, 0]],
            "n_lum_levels": 2, "luminance_level_dist": [0, 1],
        })
        self.assertEqual([row["is_re_presentation"] for row in rows], ["1", "0", "0"])
        self.assertEqual([row["lum_0"] for row in rows], ["0", "1", "1"])
        self.assertEqual(len(warnings), 1)

    def test_interrupted_replay_returns_to_queue_without_rendering_a_replacement(self):
        cfg = {"re_presentation_prob": 1, STATE_KEY: [[0, 0, 0]] * 3}
        for kind in ("touch", "fixation_broken", "blink"):
            kwargs = (dict(gaze_delay_s=.02, gaze_blinks=((.08, .15),))
                      if kind == "blink" else dict(interruption=kind))
            rows, warnings, rendered = self.exercise(cfg, **kwargs)
            self.assertEqual(rendered, 3)
            self.assertEqual(warnings, [])
            self.assertEqual(rows[0]["outcome"], kind)
            self.assertEqual([r["completed"] for r in rows], ["0", "1", "1", "1"])
            self.assertEqual(rows[0]["re_presentation_index"], rows[-1]["re_presentation_index"])
            self.assertCountEqual([r["re_presentation_index"] for r in rows[1:]], ["0", "1", "2"])

    def test_warn_once_for_uniform_fallback_while_pending_replay_awaits_retry(self):
        cfg = {"re_presentation_prob": 1, STATE_KEY: [[0, 0, 0]]}
        rows, warnings, rendered = self.exercise(cfg, interruption="touch")
        self.assertEqual(rendered, 3)
        self.assertEqual(len(warnings), 1)
        self.assertEqual([r["re_presentation_index"] for r in rows], ["0", "", "", "0"])
