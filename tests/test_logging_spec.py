import csv
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from bin.logger import EventCodeLibrary, MessageLogger, SessionClock, SessionLogBundle, load_task_event_definitions
from bin.task_lifecycle import (
    TASK_WINDOW_READY_ENV,
    TASK_WINDOW_RELEASE_ENV,
    signal_task_window_ready,
)
from bin.task_clock import EXPERIMENT_ORIGIN_ENV


class LoggingSpecTests(unittest.TestCase):
    def test_integer_nanoseconds_and_exact_idempotent_block_boundaries(self):
        origin = 2**60 + 123
        with tempfile.TemporaryDirectory() as tmpdir, patch.dict(
            os.environ, {EXPERIMENT_ORIGIN_ENV: str(origin)}
        ), patch("bin.logger.time.perf_counter_ns", return_value=origin + 100):
            bundle = SessionLogBundle(
                output_root=tmpdir, task_name="active_foraging", config_name="ns",
                auto_flush=False,
            )
            with bundle.event_logger.path.open() as handle:
                self.assertEqual(list(csv.DictReader(handle, delimiter="\t"))[0]["task_time_ns"], "100")
            bundle.event_logger.log_frame_flip(
                trial_num=1, event="options_on",
                timestamp_perf_ns=origin + 1_000_000_001,
                requested_timestamp_perf_ns=origin + 1_000_000_000,
            )
            bundle.message_logger.log("INFO", "native ns", timestamp_perf_ns=origin + 12345)
            with patch("bin.logger.time.perf_counter_ns", return_value=origin + 2_000_000_003):
                bundle.close()
            bundle.close()
            with bundle.event_logger.path.open() as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))
            self.assertEqual([row["event"] for row in rows], ["block_start", "options_on", "block_end"])
            self.assertEqual([row["task_time_ns"] for row in rows], ["100", "1000000001", "2000000003"])
            self.assertEqual(rows[1]["requested_task_time_ns"], "1000000000")
            for row in (rows[0], rows[-1]):
                self.assertEqual(row["trial_num"], "")
                self.assertEqual(row["requested_task_time_ns"], "")
            with bundle.message_logger.path.open() as handle:
                self.assertEqual(list(csv.DictReader(handle, delimiter="\t"))[0]["task_time_ns"], "12345")
            with self.assertRaisesRegex(ValueError, "closed"):
                bundle.event_logger.log_signal(trial_num=None, event="pump_off")

    def test_task_window_ready_signal_is_manager_opt_in(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(signal_task_window_ready())

        with tempfile.TemporaryDirectory() as tmpdir:
            ready_path = Path(tmpdir) / "task-ready"
            with patch.dict(os.environ, {TASK_WINDOW_READY_ENV: str(ready_path)}):
                self.assertTrue(signal_task_window_ready())
            self.assertEqual(ready_path.read_text(encoding="utf-8"), "ready\n")

    def test_task_window_signal_waits_for_a_fresh_launcher_release(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ready_path = Path(tmpdir) / "task-ready"
            release_path = Path(tmpdir) / "task-released"
            release_path.write_text("stale\n", encoding="utf-8")
            finished = threading.Event()

            def signal() -> None:
                signal_task_window_ready()
                finished.set()

            with patch.dict(
                os.environ,
                {
                    TASK_WINDOW_READY_ENV: str(ready_path),
                    TASK_WINDOW_RELEASE_ENV: str(release_path),
                },
            ):
                thread = threading.Thread(target=signal)
                thread.start()
                deadline = time.monotonic() + 1.0
                while not ready_path.is_file() and time.monotonic() < deadline:
                    time.sleep(0.001)
                self.assertTrue(ready_path.is_file())
                self.assertFalse(finished.is_set())
                release_path.write_text("released\n", encoding="utf-8")
                thread.join(timeout=1.0)

            self.assertTrue(finished.is_set())

    def test_repeated_task_window_signal_keeps_the_valid_launcher_release(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ready_path = Path(tmpdir) / "task-ready"
            release_path = Path(tmpdir) / "task-released"
            finished = threading.Event()

            def signal() -> None:
                signal_task_window_ready()
                finished.set()

            with patch.dict(
                os.environ,
                {
                    TASK_WINDOW_READY_ENV: str(ready_path),
                    TASK_WINDOW_RELEASE_ENV: str(release_path),
                },
            ):
                thread = threading.Thread(target=signal)
                thread.start()
                deadline = time.monotonic() + 1.0
                while not ready_path.is_file() and time.monotonic() < deadline:
                    time.sleep(0.001)
                self.assertTrue(ready_path.is_file())
                release_path.write_text("released\n", encoding="utf-8")
                thread.join(timeout=1.0)
                self.assertTrue(finished.is_set())

                ready_path.write_text("first-window-ready\n", encoding="utf-8")
                with (
                    patch(
                        "bin.task_lifecycle.time.monotonic",
                        side_effect=AssertionError("repeated signal must not wait"),
                    ),
                    patch(
                        "bin.task_lifecycle.time.sleep",
                        side_effect=AssertionError("repeated signal must not sleep"),
                    ),
                ):
                    self.assertTrue(signal_task_window_ready())

            self.assertEqual(
                ready_path.read_text(encoding="utf-8"),
                "first-window-ready\n",
            )
            self.assertEqual(
                release_path.read_text(encoding="utf-8"),
                "released\n",
            )

    def test_task_window_signal_times_out_without_launcher_release(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ready_path = Path(tmpdir) / "task-ready"
            release_path = Path(tmpdir) / "task-released"
            with (
                patch.dict(
                    os.environ,
                    {
                        TASK_WINDOW_READY_ENV: str(ready_path),
                        TASK_WINDOW_RELEASE_ENV: str(release_path),
                    },
                ),
                patch("bin.task_lifecycle.time.monotonic", side_effect=[0.0, 11.0]),
            ):
                with self.assertRaisesRegex(RuntimeError, "launcher to uncover"):
                    signal_task_window_ready()

            self.assertEqual(ready_path.read_text(encoding="utf-8"), "ready\n")

    def test_session_bundle_exposes_optional_calibration_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bundle = SessionLogBundle(
                output_root=tmpdir,
                task_name="active_foraging",
                config_name="test",
            )
            try:
                self.assertEqual(bundle.calibration_path, bundle.session_dir / "calibration.json")
                self.assertFalse(bundle.calibration_path.exists())
            finally:
                bundle.close()

    def test_session_bundle_writes_additional_buffered_table(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bundle = SessionLogBundle(
                output_root=tmpdir,
                task_name="play_video",
                config_name="test",
                additional_table_fieldnames={
                    "video_frame_timing": ["frame", "error_s"],
                },
                auto_flush=False,
            )
            table_path = bundle.session_dir / "video_frame_timing.tsv"
            try:
                bundle.table_loggers["video_frame_timing"].writerow(
                    {"frame": 2, "error_s": "0.001"}
                )
                bundle.flush()
            finally:
                bundle.close()

            with table_path.open(encoding="utf-8") as table_file:
                rows = list(csv.DictReader(
                    table_file,
                    delimiter="\t",
                ))
            self.assertEqual(
                rows,
                [{"frame": "2", "error_s": "0.001"}],
            )

    def test_message_logger_rejects_unknown_levels(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = MessageLogger(tmpdir, session_clock=SessionClock())
            try:
                with self.assertRaises(ValueError):
                    logger.log("DEBUG", "not allowed")
            finally:
                logger.close()

    def test_task_backed_event_logger_rejects_unknown_events(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bundle = SessionLogBundle(
                output_root=tmpdir,
                task_name="active_foraging",
                config_name="test",
            )
            try:
                with self.assertRaises(KeyError):
                    bundle.event_logger.log_frame_flip(
                        trial_num=1,
                        event="options_onn",
                        timestamp_perf_s=bundle.session_clock.start_perf_s,
                    )
            finally:
                bundle.close()

    def test_event_code_library_exports_only_used_events(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bundle = SessionLogBundle(
                output_root=tmpdir,
                task_name="active_foraging",
                config_name="test",
            )
            try:
                bundle.event_logger.log_frame_flip(
                    trial_num=1,
                    event="options_on",
                    timestamp_perf_s=bundle.session_clock.start_perf_s,
                    requested_duration=0.5,
                )
                bundle.message_logger.log("INFO", "session test")
            finally:
                bundle.close()

            payload = json.loads((bundle.session_dir / "event_code_library.json").read_text(encoding="utf-8"))
            self.assertEqual(
                payload,
                {
                    "1": {"event": "block_start", "event_type": "lifecycle", "description": "Task block logging began."},
                    "2": {"event": "block_end", "event_type": "lifecycle", "description": "Task block ended and log finalization began."},
                    "111": {
                        "description": "Stimuli for all options became visible simultaneously.",
                        "event": "options_on",
                        "event_type": "frame_flip",
                    }
                },
            )

    def test_shared_library_expands_active_foraging_option_templates(self):
        definitions, event_patterns = load_task_event_definitions("active_foraging")
        self.assertIn("inter_stimulus_interval", definitions)
        self.assertEqual(definitions["initiation_cue_release"].code, 203)
        library = EventCodeLibrary(definitions, event_patterns=event_patterns)

        option_dot = library.ensure("option_2_dot", "frame_flip")
        option_on = library.ensure("option_2_on", "frame_flip")

        self.assertEqual(option_dot.code, 1002)
        self.assertEqual(option_dot.description, "Dot cue for option 2 became visible.")
        self.assertEqual(option_on.code, 1102)
        self.assertEqual(option_on.description, "Stimulus for option 2 became visible.")

    def test_active_foraging_reserves_legacy_gray_code_without_emitting_it(self):
        definitions, _ = load_task_event_definitions("active_foraging")
        self.assertNotIn("grey_inter_trial_interval", definitions)
        path = Path(__file__).resolve().parents[1] / "event_name_library.json"
        payload = json.loads(path.read_text())
        reserved = [name for name, entry in payload["events"].items() if entry["code"] == 109]
        self.assertEqual(reserved, ["grey_inter_trial_interval"])

    def test_event_log_uses_trial_num_without_stimulus_counter(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bundle = SessionLogBundle(
                output_root=tmpdir,
                task_name="random_image_sequence",
                config_name="test",
            )
            try:
                bundle.event_logger.log_frame_flip(
                    trial_num=1,
                    event="stimulus_on",
                    timestamp_perf_s=bundle.session_clock.start_perf_s,
                    requested_timestamp_perf_s=bundle.session_clock.start_perf_s - 0.001,
                    requested_duration=0.5,
                )
            finally:
                bundle.close()

            with (bundle.session_dir / "event_log.tsv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))

            self.assertEqual([row["event"] for row in rows], ["block_start", "stimulus_on", "block_end"])
            rows = rows[1:2]
            self.assertEqual(
                list(rows[0]),
                [
                    "trial_num",
                    "requested_task_time_ns",
                    "task_time_ns",
                    "event",
                    "event_code",
                    "event_type",
                    "requested_duration",
                    "sync_transition_num",
                    "sync_phase",
                ],
            )
            self.assertEqual(rows[0]["trial_num"], "1")
            self.assertAlmostEqual(int(rows[0]["requested_task_time_ns"]), -1_000_000, delta=1)

    def test_event_log_rejects_nonfinite_requested_duration(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bundle = SessionLogBundle(
                output_root=tmpdir,
                task_name="random_image_sequence",
                config_name="test",
            )
            try:
                with self.assertRaises(ValueError):
                    bundle.event_logger.log_frame_flip(
                        trial_num=1,
                        event="stimulus_on",
                        timestamp_perf_s=bundle.session_clock.start_perf_s,
                        requested_duration=float("nan"),
                    )
            finally:
                bundle.close()

    def test_task_flip_rows_inherit_only_their_exact_visual_sync_transition(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bundle = SessionLogBundle(output_root=tmpdir, task_name="active_foraging", config_name="sync")
            try:
                event_log = bundle.event_logger
                timestamp = bundle.session_clock.origin_perf_ns + 1_000_000
                event_log.log_event(trial_num=None, event="sync_bar_flip", event_type="frame_flip",
                                    timestamp_perf_ns=timestamp, sync_transition_num=12, sync_phase=1)
                event_log.log_event(trial_num=None, event="sync_signal_on", event_type="signal",
                                    timestamp_perf_ns=timestamp + 20_000, sync_transition_num=12, sync_phase=1)
                for event, actual in (("option_1_off", timestamp), ("option_2_dot", timestamp),
                                      ("option_2_on", timestamp + 1)):
                    event_log.log_frame_flip(trial_num=1, event=event, timestamp_perf_ns=actual)
            finally:
                bundle.close()
            with event_log.path.open() as handle:
                rows = {row["event"]: row for row in csv.DictReader(handle, delimiter="\t")}
            for event in ("option_1_off", "option_2_dot"):
                self.assertEqual((rows[event]["sync_transition_num"], rows[event]["sync_phase"]), ("12", "1"))
            self.assertEqual(rows["option_2_on"]["sync_transition_num"], "")
            self.assertEqual(int(rows["sync_signal_on"]["task_time_ns"]) - int(rows["option_1_off"]["task_time_ns"]), 20_000)

    def test_trial_sequence_uses_trial_cue_event(self):
        definitions, _ = load_task_event_definitions("afc_trial_sequence")

        self.assertIn("trial_cue", definitions)
        self.assertIn("inter_stimulus_interval", definitions)
        self.assertEqual(definitions["trial_cue"].code, 104)

    def test_play_video_registers_frame_locked_sync_edges(self):
        definitions, _ = load_task_event_definitions("play_video")

        self.assertEqual(definitions["video_sync_signal_on"].code, 302)
        self.assertEqual(definitions["video_sync_signal_off"].code, 303)
        self.assertEqual(definitions["video_sync_signal_on"].default_type, "signal")
        self.assertEqual(definitions["pump_on"].code, 310)
        self.assertEqual(definitions["pump_off"].code, 311)


if __name__ == "__main__":
    unittest.main()
