"""Check the exposure calculation independently of the weight solver."""
import csv
from itertools import permutations, product
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from bin import foraging_frequency as freq
from bin.foraging_references import plan_references, STATE_KEY

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config_files/csc2/af_ephys_20261218.json"


def enumerate_displays(w, r, fraction, num_afc):
    """Directly enumerate ordered draws, then actually swap colliding options."""
    counts = np.zeros_like(w)
    support = np.flatnonzero(w)
    replace = len(support) < num_afc
    draws = product(support, repeat=num_afc) if replace else permutations(support, num_afc)
    for options in draws:
        mass = remaining = 1.0
        for index in options:
            mass *= w[index] / remaining
            if not replace:
                remaining -= w[index]
        for i in options:
            counts[i] += mass * (1 - fraction)
        for reference in np.flatnonzero(r):
            shown = list(options)
            if reference in shown[1:]:
                shown[shown.index(reference, 1)] = shown[0]
            shown[0] = reference
            for i in shown:
                counts[i] += mass * fraction * r[reference]
    return counts / num_afc


class ForagingFrequencyTests(unittest.TestCase):
    def test_prediction_matches_exhaustive_draws_and_swaps(self):
        r = np.array([.4, 0, .1, .3, .2, 0])
        for w in (np.array([.07, .23, .19, .16, .20, .15]), np.array([.62, 0, .38, 0, 0, 0]),
                  np.array([.4, .1, 0, .25, .25, 0])):
            for n in (1, 2, 3, 4):
                with self.subTest(weights=w, options=n):
                    predicted = freq.expected_frequencies(w, r, .45, n)
                    exact = enumerate_displays(w, r, .45, n)
                    np.testing.assert_allclose(predicted, exact, atol=1e-11, rtol=0)

    def test_recover_feasible_target_for_different_numbers_of_options(self):
        p = np.array([.13, .21, .18, .14, .15, .19])
        r = np.array([.5, 0, 0, .5, 0, 0])
        for n in (1, 2, 3):
            with self.subTest(num_afc=n):
                w, predicted = freq.correct_frequencies(p, r, .15, n)
                np.testing.assert_allclose(predicted, p, rtol=0, atol=1e-10)
                np.testing.assert_allclose(enumerate_displays(w, r, .15, n), p, rtol=0, atol=1e-10)

    def test_when_every_pair_is_displayed_weights_cannot_change_frequencies(self):
        p = np.array([.15, .35, .50])
        r = np.array([1., 0, 0])
        with self.assertWarnsRegex(RuntimeWarning, "target was not reached"):
            w, predicted = freq.correct_frequencies(p, r, .25, 3)
        np.testing.assert_allclose(predicted, np.full(3, 1 / 3))
        np.testing.assert_allclose(enumerate_displays(w, r, .25, 3), predicted)

    def test_current_maps_match_optimal_forced_floors_and_use_entire_panel(self):
        config = json.loads(CONFIG.read_text())
        with (ROOT / config["reference"]["definition"]).open() as f:
            rows = list(csv.DictReader(f))
        indices = [int(row["shape_index"]) * 36 + int(row["color_index"]) for row in rows]
        r = np.bincount(indices, minlength=1296) / len(rows)
        ref_prob = config["reference"]["ref_prob"]
        floor = r * ref_prob / config["num_afc"]
        for subject in ("Yuri", "Buzz"):
            with self.subTest(subject=subject):
                config["subject"] = subject
                state = {}
                info = plan_references(config, state, ROOT)
                result = state[STATE_KEY]["frequency_correction"]
                p = np.loadtxt(ROOT / config["freq_space_tsv"][subject], skiprows=1)
                p /= p.sum()
                w = np.array(result["corrected_probabilities"])
                self.assertEqual(w.tolist(), info["frequency_correction"]["corrected_probabilities"])
                self.assertTrue(np.all(w >= 0))
                self.assertAlmostEqual(w.sum(), 1)
                self.assertTrue(np.all(w[p < floor] == 0))
                expected = np.array(result["expected_probabilities"])
                self.assertAlmostEqual(expected.sum(), 1)
                self.assertTrue(np.all(expected >= floor - 1e-14))
                free = expected > floor + 1e-12
                self.assertLess(np.ptp(expected[free] / p[free]), 1e-9)
                tv = np.abs(expected - p).sum() / 2
                self.assertAlmostEqual(tv, result["total_variation_distance"])
                self.assertAlmostEqual(tv, np.maximum(floor - p, 0).sum())
                uncorrected = freq.expected_frequencies(p, r, ref_prob, config["num_afc"])
                self.assertLess(tv, np.abs(uncorrected - p).sum() / 2)

    def test_cache_depends_on_probability_and_option_count_but_not_length_or_luminance(self):
        cfg = json.loads(CONFIG.read_text())
        cfg["subject"] = "Yuri"
        state = {}
        with patch.object(freq, "correct_frequencies", wraps=freq.correct_frequencies) as solve:
            def prepare(expected_calls):
                plan_references(cfg, state, ROOT)
                self.assertEqual(solve.call_count, expected_calls)
            prepare(1)
            state[STATE_KEY]["current_position"] = 4
            prepare(1)
            cfg["n"] = 100
            prepare(1)
            cfg["n"] = 0  # indefinite
            prepare(1)
            cfg["reference"]["luminance_levels"] = [0, 10]
            prepare(1)
            cfg["num_afc"] = 3
            prepare(2)
            cfg["reference"]["ref_prob"] = .2
            prepare(3)
            cfg["subject"] = "Buzz"
            prepare(4)
            prepare(4)
            self.assertEqual(state[STATE_KEY]["current_position"], 4)
            self.assertEqual(len(state[STATE_KEY]["permutations"]), 1)

    def test_cache_checks_file_changes_in_place_and_grid_dimensions(self):
        config = json.loads(CONFIG.read_text())
        rows = [dict(set_id="A", shape_index=1, color_index=1)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "map.csv"
            path.write_bytes((ROOT / config["freq_space_tsv"]["Yuri"]).read_bytes())

            def solve(cached=None, shape=(36, 36)):
                return freq.frequency_correction(
                    path, rows, definition_id="A", n_shapes=shape[0], n_colors=shape[1],
                    ref_prob=.08, num_afc=2, cached=cached,
                )

            original = solve()
            path.write_bytes((ROOT / config["freq_space_tsv"]["Buzz"]).read_bytes())
            changed = solve(original)
            self.assertNotEqual(original["corrected_probabilities"], changed["corrected_probabilities"])
            reshaped = solve(changed, shape=(27, 48))
            self.assertNotEqual(changed["corrected_probabilities"], reshaped["corrected_probabilities"])
            self.assertEqual(reshaped["corrected_probabilities"][49], 0.)

    def test_standalone_snapshot_rechecks_overrides_and_definition(self):
        cfg = json.loads(CONFIG.read_text())
        cfg["subject"] = "Yuri"
        saved = plan_references(cfg, {}, ROOT)
        cfg["reference_info"] = saved
        with patch.object(freq, "correct_frequencies", wraps=freq.correct_frequencies) as solve:
            self.assertEqual(plan_references(cfg, None, ROOT), saved)
            solve.assert_not_called()
            cfg.update(subject="Buzz", n=100)
            changed = plan_references(cfg, None, ROOT)
            solve.assert_called_once()
            self.assertEqual(changed["permutation"], saved["permutation"])
            self.assertNotEqual(changed["frequency_correction"]["corrected_probabilities"],
                                saved["frequency_correction"]["corrected_probabilities"])
            self.assertNotIn("n_trials", changed["frequency_correction"]["inputs"])
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "alternate.csv"
                path.write_text("set_id,shape_index,color_index\nvariant,5,5\n")
                cfg["reference"]["definition"] = str(path)
                alternate = plan_references(cfg, None, ROOT)
                self.assertEqual({row["set_id"] for row in alternate["permutation"]}, {"variant"})
                cfg["reference"]["enabled"] = False
                self.assertIsNone(plan_references(cfg, None, ROOT))
                self.assertEqual(solve.call_count, 2)
