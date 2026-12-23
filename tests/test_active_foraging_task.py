"""Run the real trial loop and logs with a simulated clock and display."""

import csv
import ast
import importlib.util
import io
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

# Preserve the package's affinity module across the temporary sys.modules
# patches below. Python 3.10 otherwise retains a stale bin.affinity attribute.
import bin.affinity
import numpy as np
from bin.config import validate_config
from bin.config_snapshot import build_task_config_snapshot
from bin.screen import ScreenGeometry, oriented_size, rotate_centered_point, software_stimulus_rotation
from bin.pump_control import PumpPulseControl
from bin.eye_tracking import EyeCalibration, EyeTrackerState
from bin.eye_tracking_config import EyeTrackingSettings
from tests.test_active_foraging_timing import FakeClock


def load_task():
    psychopy = types.ModuleType("psychopy")
    psychopy.core = types.SimpleNamespace(wait=Mock())
    psychopy.event = types.SimpleNamespace(getKeys=lambda **kwargs: [])
    psychopy.logging = types.SimpleNamespace(console=Mock(), CRITICAL=50)
    utils = types.ModuleType("bin.utils")
    for name in ("set_debug", "load_color_palette", "load_shape_definitions",
                 "split_background_from_palette", "setup_task_window", "close_task_window",
                 "verify_task_window_vblank",
                 "resolve_frame_rate", "make_fixation_cross", "make_bg_rect",
                 "configure_sync_bar", "service_sync_bar", "finish_block_sync",
                 "make_initiation_cue_stims", "TrialBufferManager",
                 "present_trial_with_persistent_dots"):
        setattr(utils, name, Mock())
    path = Path(__file__).resolve().parents[1] / "task/active_foraging.py"
    spec = importlib.util.spec_from_file_location("_active_foraging_under_test", path)
    task = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"psychopy": psychopy, "bin.utils": utils}), patch.object(
        bin, "utils", utils, create=True,
    ):
        spec.loader.exec_module(task)
    return task


class ActiveForagingTaskTests(unittest.TestCase):
    def test_main_reports_full_traceback_and_failure_exit_status(self):
        task = load_task()
        path = Path(__file__).resolve().parents[1] / "config_files/csc2/af_classic_eyetrack_20261106.json"
        cfg = json.loads(path.read_text())
        cfg["screens"] = {"main": 0, "experimenter": 1}
        stderr = io.StringIO()
        with patch.object(sys, "argv", ["active_foraging", "--config", str(path)]), \
                patch.object(task, "load_config", return_value=cfg), \
                patch.object(task, "load_eye_tracking_settings", return_value=None), \
                patch.object(task, "run_task", side_effect=RuntimeError("display exhausted")), \
                patch.object(sys, "stderr", stderr), self.assertRaises(SystemExit) as error:
            task.main()
        self.assertEqual(error.exception.code, 1)
        self.assertIn("Traceback (most recent call last)", stderr.getvalue())
        self.assertIn("RuntimeError: display exhausted", stderr.getvalue())

    def test_network_metadata_uses_the_effective_cli_subject(self):
        task = load_task()
        path = Path(__file__).resolve().parents[1] / "config_files/csc2/af_classic_eyetrack_20261106.json"
        cfg = json.loads(path.read_text())
        cfg.update(subject="config subject", send_network_events=True,
                   screens={"main": 0, "experimenter": 1})
        with patch.object(sys, "argv", ["active_foraging", "--config", str(path), "--subject", " CLI subject "]), \
                patch.object(task, "load_config", return_value=cfg), \
                patch.object(task, "load_eye_tracking_settings", return_value=None), \
                patch.object(task, "run_task", return_value="done") as run:
            task.main()
        settings = run.call_args.kwargs["network_events_config"]
        self.assertEqual(settings.subject, "CLI subject")
        self.assertEqual(settings.config_file_name, path.name)
        self.assertEqual(cfg["subject"], "config subject")

    def test_choice_tone_config_defaults_to_false_and_reaches_task(self):
        path = Path(__file__).resolve().parents[1] / "config_files/csc2/af_classic_eyetrack_20261106.json"
        for configured in (None, False, True):
            with self.subTest(configured=configured):
                task = load_task()
                cfg = json.loads(path.read_text())
                cfg["screens"] = {"main": 0, "experimenter": 1}
                if configured is not None:
                    cfg["choice_period_idicator_tone"] = configured
                with patch.object(sys, "argv", ["active_foraging", "--config", str(path)]), patch.object(
                    task, "load_config", return_value=cfg,
                ), patch.object(task, "load_eye_tracking_settings", return_value=None), patch.object(
                    task, "run_task", return_value="done",
                ) as run:
                    task.main()
                self.assertIs(run.call_args.kwargs["choice_period_idicator_tone"], configured is True)

    def test_choice_tone_callback_and_timeout_handoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._exercise_task(Path(tmp), True, True, tone_enabled=True)

    def test_choice_delay_config_and_cli_reach_task(self):
        path = Path(__file__).resolve().parents[1] / "config_files/csc2/af_classic_eyetrack_20261106.json"
        for configured, cli, expected in (
            ({}, [], None), ({"choice_delay": None}, [], None),
            ({"choice_delay": 0}, [], 0), ({"choice_delay": 0.066}, [], 0.066),
            ({"choice_delay": 0.066}, ["--choice_delay", "0.15"], 0.15),
            ({"choice_delay": [0.15, 0.3, 0.45]}, [], [0.15, 0.3, 0.45]),
            ({}, ["--choice_delay", "0", "0.15"], [0, 0.15]),
        ):
            with self.subTest(configured=configured, cli=cli):
                task = load_task()
                cfg = json.loads(path.read_text())
                cfg.update(configured, screens={"main": 0, "experimenter": 1})
                with patch.object(sys, "argv", ["active_foraging", "--config", str(path), *cli]), patch.object(
                    task, "load_config", return_value=cfg,
                ), patch.object(task, "load_eye_tracking_settings", return_value=None), patch.object(
                    task, "run_task", return_value="done",
                ) as run:
                    task.main()
                self.assertEqual(run.call_args.kwargs["choice_delay"], expected)
                snapshot = build_task_config_snapshot(cfg, launch_path="task/active_foraging.py")
                self.assertEqual(snapshot.get("choice_delay"), configured.get("choice_delay"))

    def test_choice_delay_rejects_invalid_config(self):
        for value in (-0.01, float("nan"), float("inf"), True, "0.066", [], {},
                      [None], [0, False], [0, -1], [float("nan")], [[0.1]]):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "choice_delay"):
                validate_config({"choice_delay": value})

    def test_sync_override_requires_boolean_config(self):
        for value in (0, 1, None, "true"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "sync_override"):
                validate_config({"sync_override": value})

    def test_choice_delay_reaches_presenter(self):
        for delay in (None, 0.0, 0.066, [0.15, 0.3, 0.45]):
            with self.subTest(delay=delay), tempfile.TemporaryDirectory() as tmp:
                self._exercise_task(Path(tmp), True, True, placement_options={"choice_delay": delay})

    def test_isi_config_and_command_line_accept_scalar_and_uniform_slots(self):
        for value, cli, expected in ((.15, [], .15), ([.1, .15, .2], [], [.1, .15, .2]),
                                     (.1, ["--isi", ".2", ".3"], [.2, .3]),
                                     (.1, ["--isi", ".2"], .2)):
            with self.subTest(value=value, cli=cli):
                task = load_task()
                path = Path("config_files/csc2/af_ephys_20261218.json")
                config = json.loads(path.read_text())
                config["isi"] = value
                config["screens"] = {"main": 0, "experimenter": 1}
                with patch.object(sys, "argv", ["active_foraging", "--config", str(path), *cli]), \
                        patch.object(task, "load_config", return_value=config), \
                        patch.object(task, "load_eye_tracking_settings", return_value=None), \
                        patch.object(task, "run_task", return_value="done") as run:
                    task.main()
                self.assertEqual(run.call_args.kwargs["isi"], expected)

    def test_sampled_isi_is_logged_once_for_completed_failed_and_stopped_trials(self):
        for dot_interval in ("isi", [.053, .111, .172]):
            for stop in (None, "trial", "outcome"):
                with self.subTest(dot_interval=dot_interval, stop=stop), tempfile.TemporaryDirectory() as tmp:
                    self._exercise_task(Path(tmp), True, True, placement_options={
                        "isi": [.103, .157, .211, .211], "dot_interval": dot_interval,
                    }, hold_failure=True, stop=stop)

    def test_dot_interval_config_and_cli_accept_link_scalar_and_list(self):
        for configured, cli, expected in ((None, [], "isi"), ("isi", [], "isi"), (.25, [], .25),
                                          ([.1, .2], [], [.1, .2]), (.25, ["--dot_interval", "isi"], "isi"),
                                          (.25, ["--dot_interval", ".1", ".3"], [.1, .3])):
            with self.subTest(configured=configured, cli=cli):
                task = load_task()
                path = Path("config_files/csc2/af_ephys_20261218.json")
                config = json.loads(path.read_text())
                config.pop("dot_interval", None)
                if configured is not None:
                    config["dot_interval"] = configured
                config["screens"] = {"main": 0, "experimenter": 1}
                with patch.object(sys, "argv", ["active_foraging", "--config", str(path), *cli]), \
                        patch.object(task, "load_config", return_value=config), \
                        patch.object(task, "load_eye_tracking_settings", return_value=None), \
                        patch.object(task, "run_task", return_value="done") as run:
                    task.main()
                self.assertEqual(run.call_args.kwargs["dot_interval"], expected)

    def test_daq_startup_failure_stops_before_opening_an_ephys_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = load_task()
            task.utils.split_background_from_palette.return_value = (128, 128, 128), {1: (255, 0, 0)}
            task.utils.load_shape_definitions.return_value = {1: Path("shape.svg")}
            task.DAQC2DigitalOutputs = Mock()
            task.DAQC2DigitalOutputs.return_value.open.side_effect = OSError("DAQC2 unavailable")
            frequency, rewards = Path(tmp) / "frequency.csv", Path(tmp) / "rewards.csv"
            frequency.write_text("frequency\n1\n")
            rewards.write_text("reward\n1\n")
            with self.assertRaisesRegex(OSError, "DAQC2 unavailable"):
                task.run_task(
                    colors_tsv="colors.tsv", shapes_tsv="shapes.tsv", n_trials=1, num_afc=1,
                    duration=.25, choice_time=1.5, iti=.75, isi=.15,
                    init_dot_color=None, dot_size=40, dot_color=(50, 50, 50),
                    output_dir=str(Path(tmp) / "logs"), subject="Test", image_size=(180, 180),
                    freq_space_tsv={"Test": str(frequency)}, reward_space_tsv={"Test": str(rewards)},
                    raspi=True,
                )
            task.utils.setup_task_window.assert_not_called()
            messages = next((Path(tmp) / "logs").rglob("message_log.tsv")).read_text()
            self.assertIn("DAQC2 DOUT initialization failed: DAQC2 unavailable", messages)

    def test_placement_distribution_defaults_and_cli_override_reach_task(self):
        path = Path(__file__).resolve().parents[1] / "config_files/csc2/af_classic_eyetrack_20261106.json"
        for configured, cli, expected in (
            (None, [], "circle"), ("uniform", [], "uniform"),
            ("uniform", ["--placement_distribution", "circle"], "circle"),
        ):
            with self.subTest(configured=configured, cli=cli):
                task = load_task()
                cfg = json.loads(path.read_text())
                cfg["screens"] = {"main": 0, "experimenter": 1}
                cfg.pop("placement_distribution", None)
                if configured is not None:
                    cfg["placement_distribution"] = configured
                with patch.object(sys, "argv", ["active_foraging", "--config", str(path), *cli]), patch.object(
                    task, "load_config", return_value=cfg,
                ), patch.object(task, "load_eye_tracking_settings", return_value=None), patch.object(
                    task, "run_task", return_value="done",
                ) as run:
                    task.main()
                self.assertEqual(run.call_args.kwargs["placement_distribution"], expected)

    def test_pruned_classic_config_runs_without_inactive_duration_or_initiation(self):
        task = load_task()
        path = Path(__file__).resolve().parents[1] / "config_files/csc2/af_classic_eyetrack_20261106.json"
        cfg = json.loads(path.read_text())
        cfg["screens"] = {"main": 0, "experimenter": 1}
        cfg.update(self_initiation=False, placement_distribution="uniform",
                   center_point="inactive", stim_range_radius=100, subject="Yuri",
                   eye_tracking={"enabled": False}, daq_address=2, daq={"address": 0})
        snapshot = build_task_config_snapshot(cfg, launch_path="task/active_foraging.py")
        for key in (*task.INITIATION_CONFIG_KEYS, "duration", "center_point"):
            self.assertNotIn(key, snapshot)
        with tempfile.TemporaryDirectory() as temporary:
            saved_path = Path(temporary) / "config.json"
            saved_path.write_text(json.dumps(snapshot), encoding="utf-8")
            with patch.object(sys, "argv", ["active_foraging", "--config", str(saved_path)]), patch.object(
                task, "run_task", return_value="done",
            ) as run:
                task.main()
        self.assertEqual(run.call_args.kwargs["duration"], 0)
        self.assertFalse(run.call_args.kwargs["self_initiation"])
        self.assertIsNone(run.call_args.kwargs["initiation_cue_center_position"])
        self.assertIsNone(run.call_args.kwargs["center_point"])
        self.assertEqual(run.call_args.kwargs["stim_range_radius"], 100)
        self.assertEqual(run.call_args.kwargs["daq_address"], 2)
        self.assertEqual(set(run.call_args.kwargs["freq_space_tsv"]), {"Yuri"})
        self.assertEqual(run.call_args.kwargs["saccade_wait_timeout_s"], 4.0)

    def test_active_duration_remains_required_in_memory_and_sequential_modes(self):
        path = Path(__file__).resolve().parents[1] / "config_files/csc2/af_classic_eyetrack_20261106.json"
        for sequential, memory in ((False, True), (True, False), (True, True)):
            with self.subTest(sequential=sequential, memory=memory):
                task = load_task()
                cfg = json.loads(path.read_text())
                cfg["screens"] = {"main": 0, "experimenter": 1}
                cfg.update(sequential=sequential, is_memory=memory)
                cfg.pop("duration")
                with patch.object(sys, "argv", ["active_foraging", "--config", str(path)]), patch.object(
                    task, "load_config", return_value=cfg,
                ), patch.object(sys, "stderr"), self.assertRaises(SystemExit) as error:
                    task.main()
                self.assertEqual(error.exception.code, 2)

    def test_display_margin_config_and_cli_reach_task(self):
        config_path = Path(__file__).resolve().parents[1] / "config_files/csc2/yuri_headfix_train_noseq_nomem_20260930.json"
        cfg = json.loads(config_path.read_text())
        for configured, cli, expected in (
            (None, [], 0), (200, [], 200), (200, ["--display_margin", "75.5"], 75.5),
            ([10, 20, 30, 40], [], [10, 20, 30, 40]),
            (200, ["--display_margin", "10", "20", "30", "40"], [10, 20, 30, 40]),
            ([10, 20, 30, 40], ["--display_margin", "75.5"], 75.5),
        ):
            with self.subTest(configured=configured, cli=cli):
                task = load_task()
                config = dict(cfg)
                config["screens"] = {"main": 0, "experimenter": 1}
                config["eye_tracking"] = {"enabled": False}
                config["wait_for_saccade_on_dot"] = False
                config.pop("display_margin", None)
                if configured is not None:
                    config["display_margin"] = configured
                with patch.object(sys, "argv", ["active_foraging", "--config", str(config_path), *cli]), patch.object(
                    task, "load_config", return_value=config,
                ), patch.object(task, "run_task", return_value="done") as run:
                    task.main()
                self.assertEqual(run.call_args.kwargs["display_margin"], expected)

    def test_cli_rejects_wrong_number_of_edge_margins(self):
        task = load_task()
        for values in ((10, 20), (10, 20, 30), (0, 0, 0, 0, 0)):
            with self.subTest(values=values), patch.object(sys, "argv", [
                "active_foraging", "--display_margin", *map(str, values),
            ]), patch.object(sys, "stderr"), self.assertRaises(SystemExit) as error:
                task.parse_args()
            self.assertEqual(error.exception.code, 2)

    def test_sync_config_and_pin_cli_override_reach_task(self):
        config_path = Path(__file__).resolve().parents[1] / "config_files/csc2/yuri_headfix_train_noseq_nomem_20260930.json"
        config = json.loads(config_path.read_text())
        config["screens"] = {"main": 0, "experimenter": 1}
        config["eye_tracking"] = {"enabled": False}
        config["wait_for_saccade_on_dot"] = False
        config["sync_pin"] = 18
        config["sync_bar"] = {"enabled": True, "height": 24}
        for configured_pin, extra_args, expected_pin in ((18, [], 18), (18, ["--sync_pin", "23"], 23), (None, [], None)):
            config["sync_pin"] = configured_pin
            task = load_task()
            with patch.object(sys, "argv", ["active_foraging", "--config", str(config_path), *extra_args]), patch.object(
                task, "load_config", return_value=config,
            ), patch.object(task, "run_task", return_value="done") as run:
                task.main()
            self.assertEqual(run.call_args.kwargs["sync_pin"], expected_pin)
            expected_sync = {**config["sync_bar"], **({"sync_pin": expected_pin} if extra_args else {})}
            self.assertEqual(run.call_args.kwargs["sync_bar"], expected_sync)
            self.assertIs(run.call_args.kwargs["sync_override"], False)

        config["sync_override"] = True
        for nested_pin in (24, None):
            config["sync_bar"]["sync_pin"] = nested_pin
            for extra_args in ([], ["--sync_pin", "23"]):
                task = load_task()
                with patch.object(sys, "argv", ["active_foraging", "--config", str(config_path), *extra_args]), patch.object(
                    task, "load_config", return_value=config,
                ), patch.object(task, "run_task", return_value="done") as run:
                    task.main()
                self.assertEqual(run.call_args.kwargs["sync_bar"]["sync_pin"], 23 if extra_args else nested_pin)
                self.assertIs(run.call_args.kwargs["sync_override"], True)
                self.assertEqual(config["sync_bar"]["sync_pin"], nested_pin)

    def test_dot_fixation_config_reaches_task(self):
        task = load_task()
        config_path = Path(__file__).resolve().parents[1] / "config_files/csc2/yuri_headfix_train_noseq_nomem_20260930.json"
        config = json.loads(config_path.read_text())
        config["screens"] = {"main": 0, "experimenter": 1}
        config.update(wait_for_saccade_on_dot=True, saccade_wait_timeout_s=2.5,
                      fixation_criteria_s=0.15, fixation_window_radius=75)
        settings = object()
        for timeout, require_all in ((2.5, True), (2.5, False), (None, True)):
            config["saccade_wait_timeout_s"] = timeout
            config["require_saccade_to_all_options"] = require_all
            with self.subTest(timeout=timeout):
                with patch.object(sys, "argv", ["active_foraging", "--config", str(config_path)]), patch.object(
                    task, "load_config", return_value=config,
                ), patch.object(task, "load_eye_tracking_settings", return_value=settings), patch.object(
                    task, "run_task", return_value="done",
                ) as run:
                    task.main()
                for key in ("wait_for_saccade_on_dot", "saccade_wait_timeout_s", "fixation_criteria_s",
                            "fixation_window_radius", "require_saccade_to_all_options"):
                    self.assertEqual(run.call_args.kwargs[key], config[key])
                self.assertIs(run.call_args.kwargs["eye_tracking_config"], settings)

    def test_invalid_dot_fixation_dependencies_fail_before_starting_resources(self):
        from bin.eye_tracking_config import EyeTrackingSettings
        for isi, dot_interval, settings, message in (
            (0.0, "isi", EyeTrackingSettings(), "isi"), ([.1, 0], "isi", EyeTrackingSettings(), "isi"),
            (.1, [0, .2], EyeTrackingSettings(), "dot_interval"), (0.1, "isi", None, "eye_tracking"),
        ):
            with self.subTest(isi=isi, dot_interval=dot_interval, enabled=settings is not None):
                task = load_task()
                with patch.object(task, "SessionLogBundle") as logs, self.assertRaisesRegex(ValueError, message):
                    task.run_task(
                        colors_tsv="unused", shapes_tsv="unused", n_trials=1, num_afc=1,
                        duration=0.1, choice_time=1, iti=0.2, isi=isi,
                        init_dot_color=None, dot_size=10, dot_color=(128, 128, 128),
                        output_dir="unused", subject="Test", freq_space_tsv={"Test": "unused"},
                        reward_space_tsv={"Test": "unused"},
                        wait_for_saccade_on_dot=True, eye_tracking_config=settings, dot_interval=dot_interval,
                    )
                logs.assert_not_called()
                task.utils.setup_task_window.assert_not_called()

    def test_gaze_gating_accepts_zero_gap_and_explicit_positive_dot_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._exercise_task(Path(tmp), True, True, change_fixation=True,
                                placement_options={"isi": 0, "dot_interval": .15})

    def test_all_modes_keep_full_iti_after_fixed_reward_or_replacement_timeout(self):
        for sequential, memory in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(sequential=sequential, memory=memory), tempfile.TemporaryDirectory() as tmp:
                self._exercise_task(Path(tmp), sequential, memory)

    def test_sync_override_pauses_periodic_flips_in_trial_and_restores_them_after_clear(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as tmp:
                self._exercise_task(Path(tmp), True, True, sync_override=True, sync_enabled=enabled)

    def test_omitted_inter_pump_interval_defaults_to_pulse_width(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._exercise_task(Path(tmp), False, False, gap=None)

    def test_live_edit_keeps_current_trial_width_and_updates_next_trial_timing_and_log(self):
        for gap in (None, 0.1):
            with self.subTest(gap=gap), tempfile.TemporaryDirectory() as tmp:
                self._exercise_task(Path(tmp), False, False, gap=gap, change_pulse=True)

    def test_fixation_timeout_runs_unrewarded_outcome_then_full_iti(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._exercise_task(Path(tmp), True, True, saccade_timeout=True)

    def test_hold_failure_runs_unrewarded_outcome_and_records_release_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._exercise_task(Path(tmp), True, True, hold_failure=True,
                                placement_options={"hold_before_choice": True, "hold_cue_to_init_time_s": 0.15})

    def test_optional_saccade_policy_reaches_presenter(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._exercise_task(Path(tmp), True, True, change_fixation=True,
                                placement_options={"require_saccade_to_all_options": False})

    def test_all_preview_modes_preserve_events_without_synthetic_postchoice_images(self):
        for sequential, memory in ((False, False), (False, True), (True, False), (True, True)):
            for gaze_gated in (False, True):
                with self.subTest(sequential=sequential, memory=memory, gaze_gated=gaze_gated), tempfile.TemporaryDirectory() as tmp:
                    self._exercise_task(
                        Path(tmp), sequential, memory, image_size=(80, 20), output_rotation="right",
                        with_preview=True, change_fixation=gaze_gated,
                        placement_options=dict(fixed_positions=True, stim_range_radius=200),
                    )

    def test_live_fixation_radius_applies_next_trial_and_is_logged_in_pixels(self):
        for sequential, memory in ((True, True), (False, False)):
            with self.subTest(sequential=sequential), tempfile.TemporaryDirectory() as tmp:
                self._exercise_task(Path(tmp), sequential, memory, change_fixation=True)

    def test_trials_reuse_safe_arcs_with_rotated_rectangular_images(self):
        for rotation in ("normal", "right", "inverted", "left"):
            with self.subTest(rotation=rotation), tempfile.TemporaryDirectory() as tmp:
                self._exercise_task(
                    Path(tmp), True, True, image_size=(80, 20), output_rotation=rotation,
                    placement_options=dict(center_point=(-235, 0), stim_range_radius=200, display_margin=(30, 70, 90, 50),
                                           initiation_cue_center_position=(-120, -75)),
                )

    def test_uniform_trials_ignore_circle_fields_and_keep_rotated_images_inside_margin(self):
        for rotation in ("normal", "right", "inverted", "left"):
            with self.subTest(rotation=rotation), tempfile.TemporaryDirectory() as tmp:
                self._exercise_task(
                    Path(tmp), False, False, image_size=(80, 20), output_rotation=rotation,
                    placement_options=dict(placement_distribution="uniform", fixed_positions=True,
                                           center_point="unused", stim_range_radius=150, display_margin=(30, 70, 90, 50),
                                           initiation_cue_center_position=(-120, -75)),
                )

    def _exercise_task(self, root, sequential, memory, *, gap=0.1,
                       image_size=(10, 10), output_rotation="normal", placement_options=None,
                       change_pulse=False, saccade_timeout=False, change_fixation=False, hold_failure=False,
                       with_preview=False, tone_enabled=False, sync_override=False, sync_enabled=True,
                       stop=None):
        task = load_task()
        tone_factory = task.ChoicePeriodTone = Mock()
        control = PumpPulseControl(0.25, fixation_window_radius=150 if change_fixation else None)
        task.PumpPulseControl = Mock(return_value=control)
        widths = [0.25] * 6
        if change_pulse:
            widths[2:] = [0.4] * 4
        reward_durations = [0.2 + 2 * width + (width if gap is None else gap) for width in widths]
        placement_options = placement_options or {}
        isi = placement_options.get("isi", .1)
        isi_rng = random.Random("isi:4")
        intervals = [isi_rng.choice(isi) if isinstance(isi, list) else isi for _ in widths]
        dot_interval = placement_options.get("dot_interval", "isi")
        dot_rng = random.Random("dot-interval:4")
        dot_intervals = intervals if dot_interval == "isi" else [
            dot_rng.choice(dot_interval) if isinstance(dot_interval, list) else dot_interval for _ in widths
        ]
        if change_fixation:
            placement_options.setdefault("stim_range_radius", 200)
        delay = placement_options.get("choice_delay") or 0.0
        rng = random.Random("choice-delay:4")
        delays = [rng.choice(delay) if isinstance(delay, list) else delay for _ in widths]
        clock = FakeClock()
        utils = task.utils
        if not sync_enabled:
            utils.configure_sync_bar.return_value = None
        trial_sync_active = sync_override and sync_enabled
        utils.split_background_from_palette.return_value = (128, 128, 128), {1: (255, 0, 0)}
        utils.load_shape_definitions.return_value = {i: Path("shape.svg") for i in range(4)}
        preview = Mock()
        reward_count_updates = []
        preview.set_reward_counts.side_effect = lambda counts: reward_count_updates.append(dict(counts))
        preview.poll.return_value = False
        preview.consume_manual_reward_request.return_value = False
        preview.consume_manual_recalibration_request.return_value = None
        task.ExperimenterPreview = Mock(return_value=preview)
        utils.setup_task_window.return_value = (
            Mock(size=(800, 600)), ScreenGeometry(0, 0, 0, 800, 600, rotation=output_rotation),
            ScreenGeometry(1, 800, 0, 800, 600) if with_preview or stop == "outcome" else None,
        )
        utils.make_fixation_cross.return_value = None
        utils.resolve_frame_rate.return_value = 60.0, 1 / 60.0
        utils.make_initiation_cue_stims.return_value = Mock(), Mock()
        image = np.zeros((image_size[1], image_size[0], 3), dtype=np.uint8)
        choices = [2, 3, 4, 1, None, 2]  # levels 1, 2, 3, timeout, no response, next trial
        payloads = [dict(
            type="trial", trial_idx=i, trial_options=[(sid, 1) for sid in range(4)],
            trial_option_meta=[(sid, 0, 0) for sid in range(4)],
            rendered={f"{sid}_1": image for sid in range(4)},
        ) for i in range(1, len(choices) + 1)]
        queue_results = iter([None, *payloads] if trial_sync_active else payloads)

        def get_next_trial(*, timeout=30.0):
            if trial_sync_active and 0 < timeout < 30:
                utils.service_sync_bar.assert_called_with(utils.setup_task_window.return_value[0])
            return next(queue_results)

        utils.TrialBufferManager.return_value.get_next_trial.side_effect = get_next_trial
        cue_times, gray_times, position_trials = [], [], []

        def present(**kwargs):
            self.assertIs(kwargs["sync_override"], trial_sync_active)
            if trial_sync_active:
                utils.configure_sync_bar.return_value.set_intertrial_idle.assert_called_with(False)
            position_trials.append(kwargs["positions"])
            self.assertEqual(kwargs["choice_delay"], delays[kwargs["trial_num"] - 1])
            self.assertEqual(kwargs["isi"], intervals[kwargs["trial_num"] - 1])
            self.assertEqual(kwargs["dot_interval"],
                             None if dot_interval == "isi" else dot_intervals[kwargs["trial_num"] - 1])
            self.assertIsNone(kwargs["fix"])
            self.assertIs(kwargs["require_saccade_to_all_options"],
                          placement_options.get("require_saccade_to_all_options", True))
            if tone_enabled:
                kwargs["on_choice_start"]()
                tone_factory.return_value.start.assert_called_with(kwargs["trial_num"])
            else:
                self.assertIsNone(kwargs["on_choice_start"])
            sync_calls = utils.service_sync_bar.call_count
            self.assertFalse(kwargs["external_abort_checker"]())
            self.assertEqual(utils.service_sync_bar.call_count, sync_calls)
            if change_pulse and kwargs["trial_num"] == 2:
                control.request(0.4)
            if change_fixation:
                gate = kwargs["dot_fixation_gate"]
                if kwargs["trial_num"] == 2:
                    with self.assertRaisesRegex(ValueError, "Cannot fit options"):
                        control.settings.request("fixation_window_radius", 1000)
                    control.settings.request("fixation_window_radius", 225)
                radius = 150 if kwargs["trial_num"] <= 2 else 225
                self.assertEqual(gate.fixation_window_radius, radius)
                # A gaze 200 pixels from the target changes from outside to
                # inside only on the trial after the edit is confirmed.
                onset = clock.seconds()
                gate.start([(0, 0)], screen_size=(800, 600), onset_perf_s=onset)
                for index in range(12):
                    gate.observe(EyeTrackerState(
                        timestamp_perf_s=onset + index * 0.01, frame_sequence=index,
                        valid=True, x_smooth_px=0.25, y_smooth_px=0,
                    ))
                self.assertEqual(gate.status(now_s=onset + 0.11), None if radius == 150 else 1)
                gate.stop()
            self.assertEqual(kwargs["sequential"], sequential)
            self.assertEqual(kwargs["is_memory"], memory)
            margin = placement_options.get("display_margin", 0)
            left, right, top, bottom = margin if isinstance(margin, (list, tuple)) else (margin,) * 4
            stim_w, stim_h = image_size
            screen_w, screen_h = oriented_size((800, 600), software_stimulus_rotation(output_rotation))
            for x, y in kwargs["positions"]:
                self.assertGreaterEqual(x - stim_w / 2, -screen_w / 2 + left - 1e-9)
                self.assertLessEqual(x + stim_w / 2, screen_w / 2 - right + 1e-9)
                self.assertLessEqual(y + stim_h / 2, screen_h / 2 - top + 1e-9)
                self.assertGreaterEqual(y - stim_h / 2, -screen_h / 2 + bottom - 1e-9)
                if "center_point" in placement_options and placement_options.get("placement_distribution", "circle") == "circle":
                    sx, sy = x, y
                    cx, cy = placement_options["center_point"]
                    self.assertAlmostEqual(np.hypot(sx - cx, sy - cy), placement_options["stim_range_radius"])
                if placement_options.get("placement_distribution") == "uniform" and placement_options.get("stim_range_radius"):
                    sx, sy = x, y
                    cx, cy = placement_options.get("initiation_cue_center_position", (0, 0))
                    self.assertGreaterEqual(np.hypot(sx - cx, sy - cy), placement_options["stim_range_radius"])
            cue_times.append(clock.ns)
            kwargs["logger"].log_frame_flip(trial_num=kwargs["trial_num"], event="onset_cue_on",
                                            timestamp_perf_ns=clock.ns)
            clock.sleep(0.05)
            gray_times.append(clock.ns)
            kwargs["trial_meta"].update(gray_flip_perf_ns=clock.ns,
                                        gray_flip_requested_perf_ns=clock.ns - 100)
            if kwargs["trial_num"] == 6:
                if stop == "trial":
                    return True, None
                if stop == "outcome":
                    preview.poll.return_value = True
            if saccade_timeout and kwargs["trial_num"] == 5:
                kwargs["trial_meta"]["saccade_timeout"] = True
            if hold_failure and kwargs["trial_num"] == 5:
                kwargs["trial_meta"]["initiation_cue_released"] = True
                kwargs["trial_meta"]["initiation_cue_release_task_time_ns"] = 123_456_789
            index = choices[kwargs["trial_num"] - 1]
            return False, None if index is None else {"chosen_index": index}

        utils.present_trial_with_persistent_dots.side_effect = present
        frequency, rewards = root / "frequency.csv", root / "rewards.csv"
        frequency.write_text("frequency\n1\n1\n1\n1\n")
        rewards.write_text("reward\n0\n1\n2\n3\n")
        with patch.object(task, "build_main_and_worker_affinity_plan", return_value={"supported": False}), patch(
            "time.perf_counter", side_effect=clock.seconds,
        ), patch("time.perf_counter_ns", side_effect=lambda: clock.ns), patch(
            "time.sleep", side_effect=clock.sleep,
        ), patch.object(task, "prepare_afc_placement", wraps=task.prepare_afc_placement) as prepare, patch(
            "bin.task_eye_tracking.TaskEyeTrackingSession",
        ):
            result = task.run_task(
                colors_tsv="colors.tsv", shapes_tsv="shapes.tsv", n_trials=sum(c is not None for c in choices), num_afc=4,
                duration=0.1 if sequential or memory else 0, choice_time=1, iti=0.2,
                init_dot_color=None, dot_size=10, dot_color=(128, 128, 128),
                output_dir=str(root / "logs"), subject="Test", image_size=image_size, seed=4,
                freq_space_tsv={"Test": str(frequency)}, reward_space_tsv={"Test": str(rewards)},
                sequential=sequential, is_memory=memory, self_initiation=True, fixation_size=32,
                pump_delay_time=0.2, pump_pulse_time_seconds=0.25, inter_pump_interval=gap,
                timeout_duration_seconds=1.5,
                choice_period_idicator_tone=tone_enabled,
                reward_to_pulse_map={"0": 0, "1": 0, "2": 1, "3": 2},
                reward_to_timeout_map={"0": 1, "1": 0, "2": 0, "3": 0},
                wait_for_saccade_on_dot=change_fixation,
                eye_tracking_config=(
                    EyeTrackingSettings(calibration=EyeCalibration(x_scale=1, y_scale=1))
                    if change_fixation else None
                ),
                sync_override=sync_override,
                **{"isi": isi, **placement_options},
            )
        if stop is not None:
            self.assertEqual(result, "aborted" if stop == "trial" else "experimenter_exit")
            behavior_path = next((root / "logs").rglob("behavior_log.tsv"))
            with behavior_path.open() as handle:
                behavior = list(csv.DictReader(handle, delimiter="\t"))
            self.assertEqual(len(behavior), len(choices))
            self.assertEqual([float(row["isi_s"]) for row in behavior], intervals)
            self.assertEqual([float(row["dot_interval_s"]) for row in behavior], dot_intervals)
            self.assertEqual(behavior[4]["trial_status"], "initiation_cue_released")
            self.assertEqual(behavior[-1]["trial_status"], "aborted" if stop == "trial" else "choice")
            self.assertEqual(behavior[-1]["outcome_status"], "" if stop == "trial" else "interrupted")
            return
        task.PumpPulseControl.assert_called_once_with(
            0.25, fixation_window_radius=150 if change_fixation else None,
        )
        prepare.assert_called_once()
        utils.make_fixation_cross.assert_not_called()
        self.assertEqual(prepare.call_args.kwargs["placement_distribution"],
                         placement_options.get("placement_distribution", "circle"))
        self.assertEqual(utils.make_initiation_cue_stims.call_args.kwargs["size_px"], 300)
        cue_pos = utils.make_initiation_cue_stims.call_args.kwargs["position"]
        self.assertEqual(
            cue_pos,
            placement_options.get("initiation_cue_center_position", (0, 0)),
        )
        self.assertEqual(result, "done")
        self.assertEqual(len(cue_times), 6)  # Five registered choices plus one incomplete attempt.
        self.assertIs(utils.configure_sync_bar.call_args.kwargs["event_driven"], sync_override)
        self.assertIs(utils.configure_sync_bar.call_args.kwargs["reset_random_on_task_flip"], False)
        if sync_enabled:
            self.assertEqual(
                [call.args[0] for call in utils.configure_sync_bar.return_value.set_intertrial_idle.call_args_list],
                [True] + [False, True] * len(choices) if trial_sync_active else [],
            )
        self.assertEqual(utils.TrialBufferManager.call_args.kwargs["config"]["n_trials"], 0)
        if tone_enabled:
            tone_factory.assert_called_once()
            self.assertEqual(tone_factory.return_value.start.call_count, len(choices))
            self.assertEqual(tone_factory.return_value.stop.call_count, 2)  # Timeout handoff and cleanup.
        else:
            tone_factory.assert_not_called()
        if with_preview:
            progress = preview.set_trial_progress.call_args_list
            self.assertEqual(progress[-1].args, (6, 5))
            self.assertEqual(progress[-1].kwargs, {"completed_trials": 5})
            self.assertEqual([call.kwargs["completed_trials"] for call in progress],
                             [0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 4, 5])
            task.ExperimenterPreview.assert_called_once()
            self.assertTrue(task.ExperimenterPreview.call_args.kwargs["preserve_scene_transitions"])
            # Presentation owns every image and status event. The task loop
            # must not fabricate a post-choice array that the subject never saw.
            self.assertTrue(all(not call.kwargs["images"]
                                for call in preview.show_static_scene.call_args_list))
            self.assertEqual(reward_count_updates, [
                {0: 0, 1: 1, 2: 0, 3: 0},
                {0: 0, 1: 1, 2: 1, 3: 0},
                {0: 0, 1: 1, 2: 1, 3: 1},
                {0: 1, 1: 1, 2: 1, 3: 1},
                {0: 1, 1: 2, 2: 1, 3: 1},
            ])
            preview.close.assert_called_once()
        for trial, duration_ns in enumerate(
            round(((1.5 if i == 3 else reward_durations[i]) + 0.2) * 1e9) for i in range(5)
        ):
            self.assertEqual(cue_times[trial + 1] - gray_times[trial], duration_ns)

        event_path = next((root / "logs").rglob("event_log.tsv"))
        with (event_path.parent / "message_log.tsv").open() as handle:
            positions_logged = [row["message"] for row in csv.DictReader(handle, delimiter="\t")
                                if row["message"].startswith("position_assigned ")]
        self.assertEqual(len(positions_logged), 24)
        for message, position in zip(positions_logged, (p for trial in position_trials for p in trial)):
            self.assertNotIn("psychopy_pos", message)
            self.assertEqual(ast.literal_eval(message.split("screen_px=", 1)[1]),
                             tuple(position))
        with (event_path.parent / "message_log.tsv").open() as handle:
            block_settings = [json.loads(row["message"].removeprefix("active_foraging_settings "))
                              for row in csv.DictReader(handle, delimiter="\t")
                              if row["message"].startswith("active_foraging_settings ")]
        self.assertEqual(len(block_settings), 1)
        block_settings = block_settings[0]
        self.assertEqual(block_settings["presentation"]["fixation_size"], 0)
        self.assertEqual(block_settings["presentation"]["choice_delay_s"], delay)
        self.assertEqual(block_settings["presentation"]["isi_s"], isi)
        self.assertEqual(block_settings["presentation"]["dot_interval_s"], dot_interval)
        self.assertEqual(block_settings["gate"]["wait_for_saccade_on_dot"], change_fixation)
        self.assertEqual(block_settings["gate"]["initial_fixation_window_radius_px"],
                         150 if change_fixation else None)
        self.assertEqual(block_settings["gate"]["fixation_criteria_s"], 0.1 if change_fixation else None)
        self.assertEqual(block_settings["gate"]["require_saccade_to_all_options"],
                         placement_options.get("require_saccade_to_all_options", True)
                         if change_fixation and sequential else None)
        self.assertEqual(block_settings["hold"], dict(
            self_initiation=True, hold_before_choice=placement_options.get("hold_before_choice", False),
            hold_cue_to_init_time_s=placement_options.get("hold_cue_to_init_time_s", 0.0),
        ))
        self.assertEqual(block_settings["implementation"]["hold_max_break_s"], 0.200)
        self.assertEqual(block_settings["implementation"]["hold_confirmation_window_s"], 0.100)
        self.assertEqual(block_settings["implementation"]["hold_hitbox_scale"], 350 / 300)
        self.assertEqual(block_settings["implementation"]["initiation_cue_size_px"], 300)
        self.assertEqual(block_settings["implementation"]["initiation_hitbox_size_px"], 350)
        self.assertEqual(block_settings["implementation"]["input_poll_interval_s"], 0.002)
        self.assertEqual(block_settings["implementation"]["touch_acquire_window_s"], 0.050)
        if change_fixation:
            with (event_path.parent / "message_log.tsv").open() as handle:
                edits = [dict(json.loads(row["message"].removeprefix("live_setting ")),
                              task_time_ns=int(row["task_time_ns"]))
                         for row in csv.DictReader(handle, delimiter="\t")
                         if row["message"].startswith("live_setting ")]
            radius_edits = [item for item in edits if item["name"] == "fixation_window_radius"]
            self.assertCountEqual([item["phase"] for item in radius_edits], ["initial", "confirmed", "applied"])
            by_phase = {item["phase"]: item for item in radius_edits}
            self.assertEqual([by_phase[phase]["new_value"] for phase in ("initial", "confirmed", "applied")],
                             [150, 225, 225])
            self.assertLess(by_phase["confirmed"]["task_time_ns"], by_phase["applied"]["task_time_ns"])
            self.assertTrue(all(item["units"] == "px" for item in radius_edits))
        with event_path.open() as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        with (event_path.parent / "behavior_log.tsv").open() as handle:
            behavior = list(csv.DictReader(handle, delimiter="\t"))
        for row, positions in zip(behavior, position_trials):
            minimum = max(2 * max(image_size), float(row["fixation_window_radius"])) if change_fixation else 0
            self.assertEqual(float(row["min_center_distance_px"]), minimum)
            for index, (x, y) in enumerate(positions):
                for other in positions[:index]:
                    self.assertGreater(math.dist((x, y), other), minimum)
                self.assertAlmostEqual(float(row[f"option_{index}_x"]), x, places=8)
                self.assertAlmostEqual(float(row[f"option_{index}_y"]), y, places=8)
        self.assertEqual([float(row["pump_pulse_time"]) for row in behavior], widths)
        self.assertEqual([float(row["choice_delay_s"]) for row in behavior], delays)
        self.assertEqual([float(row["isi_s"]) for row in behavior], intervals)
        self.assertEqual([int(row["isi_frames"]) for row in behavior], [round(value * 60) for value in intervals])
        self.assertEqual([float(row["scheduled_isi_s"]) for row in behavior],
                         [round(value * 60) / 60 for value in intervals])
        self.assertEqual([float(row["dot_interval_s"]) for row in behavior], dot_intervals)
        self.assertEqual([int(row["dot_interval_frames"]) for row in behavior],
                         [round(value * 60) for value in dot_intervals])
        self.assertEqual([float(row["scheduled_dot_interval_s"]) for row in behavior],
                         [round(value * 60) / 60 for value in dot_intervals])
        self.assertEqual([row["fixation_window_radius"] for row in behavior],
                         ["150.0"] * 2 + ["225.0"] * 4 if change_fixation else [""] * 6)
        self.assertEqual([row["initiation_cue_release_task_time_ns"] for row in behavior],
                         [""] * 4 + ["123456789", ""] if hold_failure else [""] * 6)
        self.assertNotIn("grey_inter_trial_interval", [row["event"] for row in rows])
        self.assertNotIn("109", [row["event_code"] for row in rows])
        for trial in range(1, len(choices) + 1):
            reward_s = reward_durations[trial - 1]
            events = [row for row in rows if row["trial_num"] == str(trial)]
            for row in events:
                if row["event"] == "pump_on":
                    self.assertEqual(float(row["requested_duration"]), widths[trial - 1])
            timeout = trial == 4
            phases = [row for row in events if row["event"] in (
                "reward_interval", "timeout_interval", "inter_trial_interval")]
            if (saccade_timeout or hold_failure) and trial == 5:
                self.assertFalse(any(row["event"] in ("pump_on", "buzzer_on") for row in events))
            self.assertEqual([row["event"] for row in phases],
                             ["timeout_interval" if timeout else "reward_interval", "inter_trial_interval"])
            self.assertEqual([row["event_code"] for row in phases], ["4" if timeout else "3", "5"])
            self.assertEqual([row["event_type"] for row in phases], ["frame_flip", "lifecycle"])
            self.assertEqual(int(phases[0]["task_time_ns"]) - int(phases[0]["requested_task_time_ns"]), 100)
            cue_event = next(row for row in events if row["event"] == "onset_cue_on")
            self.assertEqual(int(phases[0]["task_time_ns"]) - int(cue_event["task_time_ns"]), 50_000_000)
            self.assertEqual(phases[1]["requested_task_time_ns"], "")
            self.assertAlmostEqual(float(phases[0]["requested_duration"]), 1.5 if timeout else reward_s)
            self.assertEqual(float(phases[1]["requested_duration"]), 0.2)
            self.assertEqual(int(phases[1]["task_time_ns"]) - int(phases[0]["task_time_ns"]),
                             1_500_000_000 if timeout else round(reward_s * 1_000_000_000))
            self.assertEqual(len([row for row in events if row["event"] == "pump_on"]),
                             {2: 1, 3: 2, 6: 0}.get(trial, 0))
        library = json.loads((event_path.parent / "event_code_library.json").read_text())
        self.assertNotIn("109", library)
        for code, name in (("3", "reward_interval"), ("4", "timeout_interval"), ("5", "inter_trial_interval")):
            self.assertEqual(library[code]["event"], name)
            self.assertEqual(library[code]["event_type"], "lifecycle" if code == "5" else "frame_flip")
