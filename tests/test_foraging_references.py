"""Experiment persistence, sampling and reward/log identity for reference options."""
from collections import Counter
import csv
import json
import math
import os
import random
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from bin import foraging_references as refs, stimulus_files
from bin.afc_geometry import prepare_afc_placement
from bin.afc_stimuli import load_afc_stimulus_space
from bin.foraging_replay import STATE_KEY as REPLAY_KEY
from bin.screen import ScreenGeometry
from interface.experiment_manager import ExperimentManager
from tests.test_active_foraging_task import load_task


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config_files/csc2/af_ephys_20261218.json"


def read_table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


class ReferenceTests(unittest.TestCase):
    def test_configured_reference_definitions_match_the_task_grids(self):
        for config_path in (CONFIG, CONFIG.with_name("af_ephys_expanded_20261221.json")):
            config = json.loads(config_path.read_text())
            path = ROOT / config["reference"]["definition"]
            rows = refs._load_rows(
                path.read_bytes(), path, n_shapes=config["n_shapes"], n_colors=config["n_colors"],
            )
            for subject in ("Yuri", "Buzz"):
                with self.subTest(config=config_path.name, subject=subject):
                    plan = refs.plan_references(dict(config, subject=subject), {}, ROOT)
                    self.assertCountEqual(plan["permutation"], rows)
                    correction = plan["frequency_correction"]
                    self.assertEqual(len(correction["corrected_probabilities"]),
                                     config["n_shapes"] * config["n_colors"])
                    self.assertAlmostEqual(sum(correction["corrected_probabilities"]), 1)

    def test_no_reference_blocks_and_invalid_definitions(self):
        for setting in (None, {}, {"ref_prob": .08}, {"enabled": False, "ref_prob": .08},
                        {"enabled": True, "ref_prob": 0}):
            state = {}
            self.assertIsNone(refs.plan_references({"reference": setting}, state, ROOT))
            self.assertEqual(state, {})
        cfg = json.loads(CONFIG.read_text())
        for invalid in (None, False, True, -0.01, 1.01, "0.1", float("nan"), float("inf")):
            cfg["reference"]["ref_prob"] = invalid
            with self.assertRaisesRegex(ValueError, "ref_prob"):
                refs.plan_references(cfg, {}, ROOT)
        cfg["reference"].update(ref_prob=1, definition="rows.csv")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for row in ("", "A,-1,2", "B,35,36", "C,x,9", ",3,7"):
                (root / "rows.csv").write_text(f"set_id,shape_index,color_index\n{row}\n")
                with self.subTest(row=row), self.assertRaises(ValueError):
                    refs.plan_references(cfg, {}, root)

    def test_invalid_luminance_levels_fail_before_updating_reference_state(self):
        config = json.loads(CONFIG.read_text())
        config["subject"] = "Yuri"
        for levels in (None, [], 3, "3", [True], [3.0], [-1, 7], [3, 11]):
            with self.subTest(levels=levels):
                config["reference"]["luminance_levels"] = levels
                state = {}
                with self.assertRaisesRegex(ValueError, r"reference\.luminance_levels"):
                    refs.plan_references(config, state, ROOT)
                self.assertEqual(state, {})

    def test_uniform_luminance_counterbalances_odd_sets_and_repeated_rows(self):
        rows = [dict(set_id="A" if shape < 4 else "B", shape_index=shape, color_index=0)
                for shape in range(7)]
        rows.insert(0, rows[0].copy())
        levels = (3, 7, 10)
        schedule = refs.ReferenceLuminanceSchedule(rows, levels, None, seed=42)
        across_cycles = Counter()
        for cycle in range(1, 4):
            order = random.Random(cycle).sample(rows, len(rows))
            assignments = schedule.for_permutation(order, cycle)
            for set_id in (None, "A", "B"):
                counts = Counter(level for row, level in zip(order, assignments)
                                 if set_id is None or row["set_id"] == set_id)
                values = [counts[level] for level in levels]
                self.assertLessEqual(max(values) - min(values), 1)
            across_cycles.update((row["shape_index"], level) for row, level in zip(order, assignments))
        for shape in range(7):
            self.assertEqual([across_cycles[shape, level] for level in levels], [2 if shape == 0 else 1] * 3)

    def test_weighted_luminance_uses_stratified_counts_and_skips_zero_weight(self):
        rows = [dict(set_id="A", shape_index=shape, color_index=0) for shape in range(7)]
        levels, probabilities = (3, 5, 7, 10), (0.1, 0.2, 0.7, 0)
        schedule = refs.ReferenceLuminanceSchedule(rows, levels, probabilities, seed=42)
        across_cycles = Counter()
        for cycle in range(100):
            assignments = schedule.for_permutation(rows, cycle)
            counts = Counter(assignments)
            for level, weight in zip(levels, probabilities):
                target = len(rows) * weight
                self.assertIn(counts[level], (math.floor(target), math.ceil(target)))
            across_cycles.update(assignments)
        for level, weight in zip(levels, probabilities):
            self.assertAlmostEqual(across_cycles[level] / (100 * len(rows)), weight, delta=0.01)

    def test_independent_decisions_after_unseen_and_unanswered_attempts(self):
        info = dict(start_position=0, start_permutation=0, block_seed=42,
                    permutation=[dict(set_id="A", shape_index=s, color_index=0) for s in (1, 2)])
        schedule = refs.ReferenceSchedule(info, ref_prob=.08,
                                          shape_ids=[10, 20, 30], color_id_matrix=np.array([[1]]))
        schedule.rng = Mock()
        schedule.rng.random.side_effect = [.01, .9, .08, .02, .04]

        def first_option():
            options = [(10, 1)]
            scheduled = schedule.replace_first(options, [(0, 0, 0)], {}, dict.fromkeys(schedule.pairs))
            return scheduled, options[0]

        self.assertEqual(first_option(), (True, (20, 1)))  # no display
        self.assertEqual(first_option(), (False, (10, 1)))
        self.assertEqual(first_option(), (False, (10, 1)))  # draw equals probability
        self.assertEqual(first_option(), (True, (20, 1)))
        schedule.record_reveal(trial_num=4, timestamp_perf_ns=1, reward_level=2, screen_px=(0, 0),
                               position_cycle_reset=False, message_logger=Mock())
        self.assertEqual(first_option(), (True, (30, 1)))  # no choice required
        self.assertEqual(schedule.rng.random.call_count, 5)
        self.assertEqual(schedule.shown, 1)

    def test_position_cycles_use_all_prior_reveals_and_reset_only_the_current_identity(self):
        rows = [dict(set_id="A", shape_index=1, color_index=0),
                dict(set_id="A", shape_index=2, color_index=0),
                dict(set_id="B", shape_index=1, color_index=0)]
        info = dict(start_position=0, start_permutation=0, block_seed=42, permutation=rows,
                    position_history={"1,0": [[0, 0]], "2,0": [[401, 0]]})
        schedule = refs.ReferenceSchedule(info, ref_prob=1, shape_ids=[10, 20, 30],
                                          color_id_matrix=np.array([[1]]))
        schedule.position_rng = Mock()
        schedule.position_rng.choice.side_effect = lambda choices: choices[0]
        grid = [(0, 0), (400, 0), (401, 0)]

        def reveal(position, reset):
            schedule.record_reveal(trial_num=1, timestamp_perf_ns=1, reward_level=2,
                                   screen_px=position, position_cycle_reset=reset, message_logger=Mock())

        self.assertEqual(schedule.choose_position(grid), ((401, 0), False))
        reveal((401, 0), False)
        self.assertEqual(schedule.choose_position(grid), ((0, 0), False))
        reveal((0, 0), False)
        self.assertEqual(schedule.choose_position(grid), ((0, 0), True))
        self.assertEqual(schedule.position_history["1,0"], [[0, 0], (401, 0)])
        reveal((0, 0), True)
        self.assertEqual(schedule.position_history, {"1,0": [(0, 0)], "2,0": [[401, 0], (0, 0)]})
        self.assertEqual(info["position_history"], {"1,0": [[0, 0]], "2,0": [[401, 0]]})

    def test_reference_grid_keeps_other_options_in_their_configured_geometry(self):
        for distribution, fixed in (("uniform", False), ("circle", False), ("circle", True)):
            with self.subTest(distribution=distribution, fixed=fixed):
                placement = prepare_afc_placement(
                    fixed, 2, None, 400, (180, 180), (1600, 2560),
                    display_margin=(200, 200, 600, 400), placement_distribution=distribution,
                    choice_hitbox_scale=1.25, initiation_cue_position_px=(400, -650),
                )
                grid = refs.ReferenceGrid(placement)
                grid.validate_gaze_radius(500)
                self.assertGreater(len(grid.layouts), 1)
                for point in grid.layouts:
                    first, second = grid.sample(point)
                    self.assertEqual(first, point)
                    self.assertGreater(math.dist(first, second), 500)
                    for x, y in (first, second):
                        self.assertTrue(-510 <= x <= 510 and -790 <= y <= 590)
                    if distribution == "uniform":
                        for position in (first, second):
                            self.assertGreaterEqual(math.dist(position, (400, -650)), 400)
                    elif fixed:
                        self.assertEqual(second, placement.fixed_positions_px[1])
                    else:
                        self.assertAlmostEqual(math.hypot(*second), 400)

    def test_decoded_collision_keeps_distinct_options_and_actual_rendered_ids(self):
        info = dict(start_position=0, start_permutation=0, block_seed=7,
                    permutation=[dict(set_id="A", shape_index=1, color_index=0)])
        schedule = refs.ReferenceSchedule(
            info, ref_prob=1, shape_ids=[80, 35],
            color_id_matrix=np.array([[4, 12], [17, 29]]), luminance_levels=(1,),
        )
        options = [(80, 12), (35, 4)]
        metadata = [(0, 1, 0), (1, 0, 0)]
        preloaded = {(80, 12): "old", (35, 4): "duplicate"}
        self.assertTrue(schedule.replace_first(options, metadata, preloaded, {(35, 17): "new"}))
        self.assertEqual(options[0], (35, 17))
        self.assertEqual(metadata[0], (1, 0, 1))
        self.assertEqual(preloaded[options[0]], "new")
        self.assertEqual(options[1], (80, 12))
        self.assertEqual(metadata[1], (0, 1, 0))
        self.assertEqual(schedule.shown, 0)


class ReferenceExperimentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        shutil.copy(ROOT / "event_name_library.json", self.root)
        self.config = json.loads(CONFIG.read_text())
        self.config["reference"]["definition"] = str(ROOT / self.config["reference"]["definition"])
        for field in ("colors_tsv", "shapes_tsv"):
            self.config[field] = str(ROOT / self.config[field])
        self.config["freq_space_tsv"] = {k: str(ROOT / v) for k, v in self.config["freq_space_tsv"].items()}
        self.config.update(seed=1, screens={"main": 0, "experimenter": 1},
                           send_network_events={"enabled": False})
        self.source = self.root / "source.json"
        self.source.write_text(json.dumps(self.config))
        self.start_experiment("Yuri")

    def start_experiment(self, subject):
        self.manager = ExperimentManager(
            working_dir=self.root, launch_config_path=self.root / "launch.json",
            launch_config={"initial_state": {}}, subject_name=subject, subject_code=subject[0],
        )
        self.addCleanup(self.manager.finish)

    def prepare(self, task="active_foraging"):
        return self.manager.prepare_block(task_name="custom menu label",
                                          launch_value=str(ROOT / "task" / f"{task}.py"),
                                          config_value=str(self.source))

    def progress(self):
        return json.loads(self.manager.state_path.read_text())[refs.STATE_KEY]

    def test_early_exit_preserves_unseen_references_through_non_foraging_block(self):
        first = self.prepare()
        original = self.progress()
        info = json.loads(first.config_path.read_text())["reference_info"]
        self.assertEqual((info["start_permutation"], info["start_position"]), (0, 0))
        self.assertEqual(info["ref_set"], [])
        self.assertEqual(info["permutation"], original["permutations"][0])
        self.simulate(first, stop_at=3)
        self.manager.finish_block(first)
        self.assertEqual(self.progress()["current_position"], 3)
        self.assertEqual(json.loads(first.config_path.read_text())["reference_info"]["num_shown"], 3)
        # A visible image on abort counts in both the reference history and behavior log.
        behavior = read_table(first.output_dir / "behavior_log.tsv")
        self.assertEqual(sum(int(row["is_catch_trial"]) for row in behavior), 3)
        self.assertEqual(behavior[-1]["trial_status"], "aborted")
        other = self.prepare("rsvp")
        other_cfg = json.loads(other.config_path.read_text())
        self.assertNotIn(refs.STATE_KEY, other_cfg)
        self.assertNotIn("reference_info", other_cfg)
        self.manager.finish_block(other)
        next_block = self.prepare()
        cfg = json.loads(next_block.config_path.read_text())
        self.assertNotIn(refs.STATE_KEY, cfg)
        self.assertEqual(cfg["reference_info"]["start_position"], 3)
        self.assertEqual(cfg["reference_info"]["permutation"], original["permutations"][0])
        self.manager.finish_block(next_block)  # no task launched
        self.assertEqual(self.progress()["current_position"], 3)
        self.assertEqual(json.loads(self.source.read_text()), self.config)

    def test_reference_validation_failure_does_not_append_replay_receipts_twice(self):
        block = self.prepare()
        original = self.progress()
        first = original["permutations"][0][0]
        option = (first["shape_index"], first["color_index"], 8)
        message_path = block.output_dir / "message_log.tsv"
        loaded = f"message\ntrial_loaded trial_num=1 trial_option_meta={[option]}\n"
        receipt = dict(first, ref_index=1, trial_num=1, lum_index=8)
        message_path.write_text(loaded + "reference_option " + json.dumps(receipt) + "\n")
        (block.output_dir / "event_log.tsv").write_text("trial_num\tevent\n1\toption_1_on\n")
        with self.assertRaisesRegex(ValueError, "Unexpected reference presentation"):
            self.manager.finish_block(block)
        self.assertNotIn(REPLAY_KEY, self.manager.state)
        self.assertEqual(self.progress(), original)
        receipt["ref_index"] = 0
        message_path.write_text(loaded + "reference_option " + json.dumps(receipt) + "\n")
        self.manager.finish_block(block)
        self.manager.finish_block(block)
        self.assertEqual(self.manager.state[REPLAY_KEY], [list(option)])
        self.assertEqual(self.progress()["current_position"], 1)

    def test_full_block_draws_per_attempt_and_counts_unanswered_only_once(self):
        self.config["use_luminance_levels"] = [0, 5, 5]
        self.source.write_text(json.dumps(self.config))
        self.check_full_block()
        self.config["use_luminance_levels"] = [5]
        self.config["reference"].pop("luminance_levels")
        self.source.write_text(json.dumps(self.config))
        self.start_experiment("Buzz")
        self.check_full_block()

    def test_visible_references_can_exceed_the_number_of_completed_choices(self):
        self.config["n"] = 3
        self.config["luminance_level_dist"] = [0] * 5 + [1] + [0] * 5
        self.config["reference"].update(ref_prob=1, luminance_levels=[10])
        self.source.write_text(json.dumps(self.config))
        block = self.prepare()
        self.simulate(block)
        self.manager.finish_block(block)
        info = json.loads(block.config_path.read_text())["reference_info"]
        # One unseen attempt, one unanswered display and three choices.
        behavior = read_table(block.output_dir / "behavior_log.tsv")
        self.assertEqual([row["is_catch_trial"] for row in behavior], ["0", "1", "1", "1", "1"])
        self.assertEqual({row["lum_0"] for row in behavior[1:]}, {"10"})
        self.assertEqual(info["num_shown"], 4)
        self.assertEqual(self.progress()["current_position"], 4)

    def test_reference_luminance_follows_distribution_without_an_explicit_level(self):
        self.config.update(n=3, luminance_level_dist=[0] * 5 + [1] + [0] * 5)
        self.config["reference"].pop("luminance_levels")
        self.config["reference"]["ref_prob"] = 1
        self.source.write_text(json.dumps(self.config))
        block = self.prepare()
        self.simulate(block)
        behavior = read_table(block.output_dir / "behavior_log.tsv")
        self.assertEqual({row["lum_0"] for row in behavior if row["is_catch_trial"] == "1"}, {"5"})

    def test_reference_positions_persist_across_blocks_and_restart_after_grid_exhaustion(self):
        definition = self.root / "single_reference.csv"
        definition.write_text("set_id,shape_index,color_index\nA,4,4\n")
        self.config["reference"].update(ref_prob=1, definition=str(definition))
        self.source.write_text(json.dumps(self.config))
        placement = prepare_afc_placement(
            False, 2, None, 400, (180, 180), (2200, 1400),
            display_margin=(200, 200, 600, 400), placement_distribution="uniform",
            initiation_cue_position_px=(400, -650),
        )
        grid = refs.ReferenceGrid(placement)
        grid.prepare(0)
        history = []
        resets = 0
        for count in (2, 20):
            block = self.prepare()
            info = json.loads(block.config_path.read_text())["reference_info"]
            self.assertEqual(info["position_history"].get("4,4", []), history)
            self.simulate(block, stop_at=count)
            self.manager.finish_block(block)
            self.manager.finish_block(block)
            messages = read_table(block.output_dir / "message_log.tsv")
            shown = [json.loads(row["message"].removeprefix(refs.EXPOSURE_PREFIX)) for row in messages
                     if row["message"].startswith(refs.EXPOSURE_PREFIX)]
            self.assertEqual(len(shown), count)
            self.assertEqual(shown[0]["trial_num"], 2)  # First attempt had no visible option.
            for exposure in shown:
                position = exposure["screen_px"]
                available = {p for p in grid.layouts if all(math.dist(p, q) > 400 for q in history)}
                self.assertEqual(exposure.get("position_cycle_reset", False), not available)
                self.assertIn(tuple(position), available or grid.layouts)
                if not available:
                    resets += 1
                    history.clear()
                history.append(position)
            self.assertEqual(self.progress()["position_history"], {"4,4": history})
        self.assertGreater(resets, 0)

    def test_probability_one_preserves_order_and_balances_luminance_across_wraps(self):
        self.config["reference"].update(ref_prob=1, luminance_levels=[3, 7])
        with Path(self.config["reference"]["definition"]).open(newline="") as stream:
            cycle_size = sum(1 for _ in csv.DictReader(stream))
        counts = (cycle_size - 6, 2, 7, cycle_size - 3, 2 * cycle_size + 8)
        self.config["n"] = max(self.config["n"], max(counts) + 2)
        self.source.write_text(json.dumps(self.config))
        total = 0
        block_seeds, luminance_seeds = set(), set()
        luminance_by_cycle = {}
        for count in counts:
            block = self.prepare()
            self.simulate(block, stop_at=count)
            self.manager.finish_block(block)
            info = json.loads(block.config_path.read_text())["reference_info"]
            self.assertEqual((info["start_permutation"], info["start_position"]), divmod(total, cycle_size))
            progress = self.progress()
            cycles = progress["permutations"]
            self.assertEqual(info["num_shown"], count)
            self.assertEqual(info["ref_set"],
                             [cycles[i // cycle_size][i % cycle_size] for i in range(total, total + count)])
            block_seeds.add(info["block_seed"])
            luminance_seeds.add(info["luminance_seed"])
            receipts = [
                json.loads(row["message"].removeprefix(refs.EXPOSURE_PREFIX))
                for row in read_table(block.output_dir / "message_log.tsv")
                if row["message"].startswith(refs.EXPOSURE_PREFIX)
            ]
            behavior = read_table(block.output_dir / "behavior_log.tsv")
            self.assertEqual(len(receipts), count)
            for index, receipt in enumerate(receipts, total):
                cycle, position = divmod(index, cycle_size)
                self.assertEqual((receipt["permutation_index"], receipt["permutation_position"]), (cycle, position))
                value = receipt["lum_index"]
                luminance_by_cycle.setdefault(cycle, {})[refs._identity(receipt)] = value
                trial_index = receipt["trial_num"] - 1
                if trial_index < len(behavior):
                    self.assertEqual(int(behavior[trial_index]["lum_0"]), value)
            total += count
            self.assertEqual((progress["current_permutation"], progress["current_position"]),
                             divmod(total, cycle_size))
            self.assertEqual(len(cycles), total // cycle_size + 1)
        for prev, current in zip(cycles, cycles[1:]):
            self.assertCountEqual(prev, current)
            self.assertNotEqual(prev, current)
        self.assertEqual(len(block_seeds), len(counts))
        self.assertEqual(len(luminance_seeds), 1)
        for cycle in range(total // cycle_size):
            observed = luminance_by_cycle[cycle]
            luminance_counts = Counter(observed.values())
            self.assertEqual(set(luminance_counts), {3, 7})
            self.assertCountEqual(luminance_counts.values(), [cycle_size // 2, (cycle_size + 1) // 2])
            if cycle:
                for identity, value in observed.items():
                    self.assertNotEqual(luminance_by_cycle[cycle - 1][identity], value)

    def test_zero_reveals_does_not_repeat_a_seeded_block(self):
        self.config["reference"]["ref_prob"] = 1e-12
        self.source.write_text(json.dumps(self.config))
        seeds = []
        for _ in range(2):
            block = self.prepare()
            self.simulate(block)
            self.manager.finish_block(block)
            info = json.loads(block.config_path.read_text())["reference_info"]
            self.assertEqual(info["num_shown"], 0)
            self.assertEqual(info["ref_set"], [])
            self.assertEqual(self.progress()["current_position"], 0)
            seeds.append(info["block_seed"])
        self.assertNotEqual(seeds[0], seeds[1])

    def test_switching_variants_isolates_weights_and_resumes_each_definition(self):
        first = self.prepare()
        info = json.loads(first.config_path.read_text())["reference_info"]
        self.simulate(first, stop_at=3)
        self.manager.finish_block(first)
        original = self.progress()

        # Even a copied block config with old weights must respect disabled mode.
        disabled = dict(self.config, reference_info=info,
                        reference={"enabled": False, "definition": "missing.csv", "ref_prob": .08})
        self.source.write_text(json.dumps(disabled))
        block = self.prepare()
        self.assertNotIn("reference_info", json.loads(block.config_path.read_text()))
        self.simulate(block)
        self.manager.finish_block(block)
        self.assertEqual(self.progress(), original)
        self.assertNotIn("is_catch_trial", read_table(block.output_dir / "behavior_log.tsv")[0])

        # Replace the contents at one path, then switch back to the original CSV.
        path = self.root / "variant.csv"
        definition = Path(self.config["reference"]["definition"]).read_bytes()
        self.config["reference"]["definition"] = str(path)
        self.source.write_text(json.dumps(self.config))
        path.write_text("set_id,shape_index,color_index\nA,4,4\nA,5,4\nA,6,4\n")
        second = self.prepare()
        second_info = json.loads(second.config_path.read_text())["reference_info"]
        self.assertEqual(second_info["start_position"], 0)
        self.assertNotEqual(second_info["frequency_correction"]["corrected_probabilities"],
                            info["frequency_correction"]["corrected_probabilities"])
        self.simulate(second, stop_at=2)
        self.manager.finish_block(second)
        other = self.progress()
        self.assertEqual(other["current_position"], 2)

        path.write_bytes(definition)
        resumed = self.prepare()
        resumed_info = json.loads(resumed.config_path.read_text())["reference_info"]
        self.assertEqual(resumed_info["start_position"], 3)
        self.assertEqual(resumed_info["permutation"], original["permutations"][0])
        self.assertEqual(resumed_info["frequency_correction"], info["frequency_correction"])
        self.assertEqual(self.progress()["other_definitions"][other["definition_id"]]["current_position"], 2)
        self.manager.finish_block(resumed)

    def check_full_block(self):
        block = self.prepare()
        outcomes = self.simulate(block)
        self.manager.finish_block(block)
        cfg = json.loads(block.config_path.read_text())
        info = cfg["reference_info"]
        behavior = read_table(block.output_dir / "behavior_log.tsv")
        self.assertEqual(len(behavior), cfg["n"] + 2)
        draws = random.Random(f"reference-decisions:{info['block_seed']}")
        selected = [i for i in range(1, len(behavior) + 1) if draws.random() < cfg["reference"]["ref_prob"]]
        # The first selected attempt had no image. The following attempt
        # drew an ordinary option, even though the preceding one failed.
        expected = selected[1:]
        self.assertGreater(expected[0], selected[0] + 1)
        self.assertEqual(self.progress()["current_position"], len(expected))
        self.assertEqual(info["num_shown"], len(expected))
        self.assertEqual(info["ref_set"], info["permutation"][:len(expected)])
        messages = read_table(block.output_dir / "message_log.tsv")
        shown = [json.loads(r["message"].removeprefix("reference_option ")) for r in messages
                 if r["message"].startswith("reference_option ")]
        self.assertEqual([event["trial_num"] for event in shown], expected)
        self.assertEqual({event["option_num"] for event in shown}, {1})
        levels = cfg["reference"].get("luminance_levels", cfg["use_luminance_levels"])
        self.assertEqual({event["lum_index"] for event in shown}, set(levels))
        self.assertGreater(len({event["reward_level"] for event in shown[1:]}), 1)
        self.assertEqual(sum(int(row["is_catch_trial"]) for row in behavior), len(expected))
        for index, event in enumerate(shown):
            ref = info["ref_set"][index]
            self.assertEqual({key: event[key] for key in ref}, ref)
            trial = event["trial_num"]
            row = behavior[trial - 1]
            self.assertEqual(row["reference_set_id"], ref["set_id"])
            for name in ("shape", "color", "lum"):
                self.assertEqual(int(row[f"{name}_0"]), event[name + "_index"])
            for axis, value in zip("xy", event["screen_px"]):
                self.assertAlmostEqual(float(row[f"option_0_{axis}"]), value)
            identity = tuple(event[name + "_index"] for name in ("shape", "color", "lum"))
            self.assertTrue(any(r["message"].startswith(
                f"trial_loaded trial_num={trial} trial_option_meta=[{identity},") for r in messages))
            if index == 0:
                self.assertEqual(row["choice_made_index"], "")
                self.assertEqual(behavior[selected[0] - 1]["is_catch_trial"], "0")
                continue
            self.assertEqual(row["choice_made_index"], "0")
            for name in ("shape", "color", "lum"):
                self.assertEqual(row[f"choice_made_{name}"], row[f"{name}_0"])
            level = str(event["reward_level"])
            self.assertEqual(row["reward_level"], level)
            outcome = outcomes.call_args_list[trial - 1].kwargs
            self.assertEqual(outcome["num_pulses"], cfg["reward_to_pulse_map"][level])
            self.assertEqual(outcome["apply_timeout"], bool(cfg["reward_to_timeout_map"][level]))

    def simulate(self, block, *, stop_at=None):
        """Use real CLI, TSV mappings, trial loop and logs with a simulated display."""
        cfg = json.loads(block.config_path.read_text())
        task = load_task()
        utils = task.utils
        for name in ("load_color_palette", "load_shape_definitions", "split_background_from_palette"):
            setattr(utils, name, getattr(stimulus_files, name))
        space = load_afc_stimulus_space(**{k: cfg[k] for k in
            ("colors_tsv", "shapes_tsv", "n_colors", "n_shapes", "n_lum_levels")})
        rewards = np.loadtxt(cfg["reward_space_tsv"][cfg["subject"]], skiprows=1).reshape(36, 36)
        utils.setup_task_window.return_value = (Mock(size=(1400, 2200)), ScreenGeometry(0, 0, 0, 1400, 2200), None)
        utils.resolve_frame_rate.return_value = 60.0, 1 / 60.0
        utils.make_fixation_cross.return_value = None
        utils.make_initiation_cue_stims.return_value = Mock(), Mock()
        utils.TrialBufferManager.return_value.get_next_trial.side_effect = [
            dict(type="trial", trial_idx=i, trial_options=[[1, 1], [2, 1]],
                 trial_option_meta=[[0, 0, 0], [1, 0, 0]],
                 rendered={"1_1": np.array([1, 1]), "2_1": np.array([2, 1])})
            for i in range(1, cfg["n"] + 3)
        ]
        attempts = []

        def present(**kw):
            kw["trial_meta"]["gray_flip_perf_ns"] = time.perf_counter_ns()
            pair, other = kw["trial_options"]
            self.assertEqual(other, (2, 1))
            if pair == (1, 1):
                kw["trial_meta"]["option_1_on_perf_ns"] = time.perf_counter_ns()
                return False, {"chosen_index": 1}
            s, c, _ = space.metadata[pair]
            self.assertEqual(kw["reward_levels"][0], rewards[s, c])
            self.assertEqual(tuple(kw["preloaded"][pair]), pair)
            attempts.append(pair)
            if len(attempts) == 1:
                return False, None  # no image before fixation timeout
            kw["trial_meta"]["option_1_on_perf_ns"] = time.perf_counter_ns()
            if len(attempts) == 2:
                self.assertEqual(attempts[0], attempts[1])
                return False, None  # image shown but no choice
            if len(attempts) - 1 == stop_at:
                return True, None
            return False, {"chosen_index": 1}

        utils.present_trial_with_persistent_dots.side_effect = present
        # Preserve the generated reference plan and subject maps. Disable rig services.
        cfg.update(raspi=False, touchscreen=False, wait_for_saccade_on_dot=False, automatic_recalibration=False,
                   eye_tracking={"enabled": False}, choice_period_idicator_tone=False, iti=0)
        with patch.dict(os.environ, self.manager.subprocess_environment(block)), \
                patch.object(sys, "argv", ["active_foraging", "--config", str(block.config_path)]), \
                patch.object(task, "load_config", return_value=cfg), \
                patch.object(task, "build_main_and_worker_affinity_plan", return_value={"supported": False}), \
                patch("bin.afc_stimuli.render_afc_stimulus", side_effect=lambda pair, **kw: np.array(pair)), \
                patch.object(task, "run_outcome_interval", side_effect=lambda **kw: time.perf_counter_ns()) as outcomes:
            if stop_at:
                with self.assertRaises(SystemExit) as exc:
                    task.main()
                self.assertEqual(exc.exception.code, task.USER_EXIT_CODE)
            else:
                task.main()
        worker = utils.TrialBufferManager.call_args.kwargs["config"]
        self.assertEqual(worker["luminance_level_dist"], cfg.get("luminance_level_dist"))
        if "use_luminance_levels" in cfg:
            self.assertEqual(worker["use_luminance_levels"], tuple(dict.fromkeys(cfg["use_luminance_levels"])))
            with patch("bin.afc_stimuli.render_afc_stimulus", return_value=np.zeros((2, 2, 3))):
                sampled = {
                    option[2] for i in range(1, 30)
                    for option in task._generate_active_foraging_trial(i, worker)["trial_option_meta"]
                }
            self.assertEqual(sampled, set(cfg["use_luminance_levels"]))
        if "reference_info" in cfg:
            expected = cfg["reference_info"]["frequency_correction"]["corrected_probabilities"]
        else:
            raw = np.loadtxt(cfg["freq_space_tsv"][cfg["subject"]], skiprows=1)
            expected = raw / raw.sum()
        np.testing.assert_allclose(worker["flat_probs"], expected, rtol=1e-11, atol=1e-15)
        self.assertEqual(worker["total_nonzero"], np.count_nonzero(expected))
        return outcomes
