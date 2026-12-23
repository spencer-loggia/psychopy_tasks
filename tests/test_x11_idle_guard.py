import subprocess
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from bin.screen import ScreenGeometry
from interface.experiment_manager import PreparedBlock
from interface.touch_interface import TouchInterfaceApp, load_launcher_config
from interface.x11_idle_guard import (
    ExperimentIdleGuard,
    MainScreenCurtain,
    XInputControlError,
    XInputTouchscreen,
    configured_main_touchscreen,
    create_experiment_idle_guard,
    mask_main_inputs_enabled,
    wait_for_task_process,
)
from video.recorder import RecordingError


class X11IdleGuardTests(unittest.TestCase):
    def setUp(self):
        self.main_screen = ScreenGeometry(
            index=0,
            x=0,
            y=0,
            width=2560,
            height=1600,
            name="HDMI-1",
        )
        self.experimenter_screen = ScreenGeometry(
            index=1,
            x=2560,
            y=0,
            width=800,
            height=480,
            name="DSI-1",
        )

    def test_mask_flag_defaults_false_and_requires_boolean(self):
        self.assertFalse(mask_main_inputs_enabled({}))
        self.assertTrue(mask_main_inputs_enabled({"mask_main_inputs": True}))
        with self.assertRaisesRegex(ValueError, "must be true or false"):
            mask_main_inputs_enabled({"mask_main_inputs": "true"})

    def test_touchscreen_name_is_required_only_when_requested(self):
        self.assertIsNone(configured_main_touchscreen({}, required=False))
        with self.assertRaisesRegex(ValueError, "main_touchscreen_xinput"):
            configured_main_touchscreen({}, required=True)
        with self.assertRaisesRegex(ValueError, "stable device name"):
            configured_main_touchscreen(
                {"main_touchscreen_xinput": "12"},
                required=True,
            )

    def test_same_screen_debug_mode_ignores_missing_touchscreen_name(self):
        with patch("interface.x11_idle_guard.sys.platform", "darwin"):
            guard = create_experiment_idle_guard(
                Mock(),
                {"mask_main_inputs": True},
                self.main_screen,
                None,
                tk_module=Mock(),
            )
        self.assertIsNone(guard)

    def test_distinct_screens_require_touchscreen_name(self):
        with patch("interface.x11_idle_guard.sys.platform", "linux"):
            with patch.dict("interface.x11_idle_guard.os.environ", {"DISPLAY": ":0"}):
                with self.assertRaisesRegex(ValueError, "main_touchscreen_xinput"):
                    create_experiment_idle_guard(
                        Mock(),
                        {"mask_main_inputs": True},
                        self.main_screen,
                        self.experimenter_screen,
                        tk_module=Mock(),
                    )

    def test_xinput_resolves_name_each_time_and_maps_before_enabling(self):
        calls = []

        def runner(args, **_kwargs):
            calls.append(args)
            stdout = "27\n" if args[:3] == ["xinput", "list", "--id-only"] else ""
            return subprocess.CompletedProcess(args, 0, stdout=stdout, stderr="")

        touchscreen = XInputTouchscreen(
            "Main Touchscreen",
            "HDMI-1",
            runner=runner,
        )
        touchscreen.disable()
        touchscreen.enable_for_task()
        touchscreen.enable_for_desktop()

        self.assertEqual(
            calls,
            [
                ["xinput", "list", "--id-only", "Main Touchscreen"],
                ["xinput", "disable", "27"],
                ["xinput", "list", "--id-only", "Main Touchscreen"],
                ["xinput", "map-to-output", "27", "HDMI-1"],
                ["xinput", "enable", "27"],
                ["xinput", "list", "--id-only", "Main Touchscreen"],
                ["xinput", "enable", "27"],
            ],
        )

    def test_xinput_rejects_ambiguous_device_name(self):
        def runner(args, **_kwargs):
            return subprocess.CompletedProcess(args, 0, stdout="12\n15\n", stderr="")

        touchscreen = XInputTouchscreen("Duplicate Touch", "HDMI-1", runner=runner)
        with self.assertRaisesRegex(XInputControlError, "exactly one"):
            touchscreen.validate()

    def test_guard_transitions_disable_cover_enable_and_restore(self):
        events = []
        root = Mock()
        touchscreen = Mock()
        touchscreen.disable.side_effect = lambda: events.append("disable")
        touchscreen.enable_for_task.side_effect = lambda: events.append("enable_task")
        touchscreen.enable_for_desktop.side_effect = lambda: events.append("enable_desktop")
        curtain = Mock()
        curtain.show.side_effect = lambda: events.append("show")
        curtain.hide.side_effect = lambda: events.append("hide")
        curtain.close.side_effect = lambda: events.append("close")
        guard = ExperimentIdleGuard(root, touchscreen, curtain)

        guard.enter_idle()
        guard.task_window_ready()
        guard.enter_idle()
        guard.release_for_desktop()

        self.assertEqual(
            events,
            [
                "disable",
                "show",
                "hide",
                "enable_task",
                "disable",
                "show",
                "enable_desktop",
                "close",
            ],
        )
        self.assertGreaterEqual(root.focus_force.call_count, 2)

    def test_curtain_focus_barrier_processes_and_verifies_focus(self):
        root = Mock()
        window = Mock()
        window.focus_displayof.return_value = window
        tk_module = Mock()
        tk_module.Toplevel.return_value = window

        curtain = MainScreenCurtain(root, self.main_screen, tk_module=tk_module)
        curtain.focus_for_task_launch()

        window.deiconify.assert_called_once_with()
        window.lift.assert_called_once_with()
        window.focus_force.assert_called_once_with()
        window.update.assert_called_once_with()
        window.focus_displayof.assert_called_once_with()

    def test_static_sync_bar_matches_subject_top_for_every_rotation(self):
        expected = {
            "right": lambda i: (200 * i, 0, 200 * (i + 1), 20),
            "normal": lambda i: (983, 120 * i, 1003, 120 * (i + 1)),
            "left": lambda i: (1003 - 200 * (i + 1), 582, 1003 - 200 * i, 602),
            "inverted": lambda i: (0, 602 - 120 * (i + 1), 20, 602 - 120 * i),
        }
        for rotation, bounds in expected.items():
            with self.subTest(rotation=rotation):
                tk_module = Mock()
                screen = ScreenGeometry(0, 1920, 100, 1003, 602, rotation=rotation)
                curtain = MainScreenCurtain(
                    Mock(), screen, tk_module=tk_module, screen_mask_rgb=(174, 165, 163),
                    sync_bar={"enabled": True, "height": 20},
                )
                canvas = tk_module.Canvas.return_value
                for index, call in enumerate(canvas.create_rectangle.call_args_list):
                    self.assertEqual(call.args, bounds(index))
                    self.assertEqual(call.kwargs["fill"], "#ffffff" if index % 2 else "#000000")
                    self.assertEqual(call.kwargs["outline"], "")
                self.assertEqual(tk_module.Canvas.call_args.kwargs["bg"], "#aea5a3")
                for _ in range(3):
                    curtain.show()
                    curtain.hide()
                self.assertEqual(canvas.create_rectangle.call_count, 5)
                canvas.itemconfigure.assert_not_called()
                canvas.after.assert_not_called()
                curtain.window.after.assert_not_called()

    def test_idle_mask_has_no_bar_when_sync_is_absent_or_disabled(self):
        for config in (None, {"enabled": False}):
            tk_module = Mock()
            curtain = MainScreenCurtain(Mock(), self.main_screen, tk_module=tk_module, sync_bar=config)
            curtain.show()
            tk_module.Canvas.assert_not_called()

    def test_oversized_bar_is_rejected_before_creating_the_mask_window(self):
        tk_module = Mock()
        with self.assertRaisesRegex(ValueError, "fit the oriented display"):
            MainScreenCurtain(Mock(), self.main_screen, tk_module=tk_module,
                              sync_bar={"enabled": True, "height": 3000})
        tk_module.Toplevel.assert_not_called()

    def test_idle_guard_uses_top_level_sync_settings(self):
        config = {"enabled": True, "height": 27}
        with patch("interface.x11_idle_guard.sys.platform", "linux"), patch.dict(
            "os.environ", {"DISPLAY": ":0", "XDG_SESSION_TYPE": "x11"},
        ), patch("interface.x11_idle_guard.XInputTouchscreen"), patch(
            "interface.x11_idle_guard.MainScreenCurtain",
        ) as curtain:
            create_experiment_idle_guard(
                Mock(), {"mask_main_inputs": True, "main_touchscreen_xinput": "Main Touch",
                         "sync_bar": config}, self.main_screen, self.experimenter_screen,
                tk_module=Mock(),
            )
        self.assertEqual(curtain.call_args.kwargs["sync_bar"], config)

    def test_launcher_rejects_invalid_sync_even_when_masking_is_off(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "launch.json"
            for options in (False, {"height": 0}, {"interval_mean_seconds": 0.1}, {"sync_pin": -1}):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    path.write_text(json.dumps({"sync_bar": options, "mask_main_inputs": False}))
                    load_launcher_config(path)

    def test_curtain_focus_barrier_rejects_ambiguous_active_display(self):
        root = Mock()
        window = Mock()
        window.focus_displayof.return_value = None
        tk_module = Mock()
        tk_module.Toplevel.return_value = window

        curtain = MainScreenCurtain(root, self.main_screen, tk_module=tk_module)
        with self.assertRaisesRegex(RuntimeError, "ambiguous placement"):
            curtain.focus_for_task_launch(timeout_s=0.0)

    def test_guard_prepares_subject_focus_only_from_covered_idle_state(self):
        curtain = Mock()
        guard = ExperimentIdleGuard(Mock(), Mock(), curtain)

        with self.assertRaisesRegex(RuntimeError, "covered idle state"):
            guard.prepare_task_launch()

        guard.idle = True
        guard.prepare_task_launch()
        curtain.focus_for_task_launch.assert_called_once_with()

    def test_process_wait_releases_input_when_ready_marker_appears(self):
        class FakeProcess:
            def __init__(self, ready_path):
                self.wait_calls = 0
                self.ready_path = ready_path

            def wait(self, timeout=None):
                self.wait_calls += 1
                if self.wait_calls == 1:
                    self.ready_path.write_text("ready\n")
                    raise subprocess.TimeoutExpired("task", timeout)
                return 0

        with tempfile.TemporaryDirectory() as tmpdir:
            ready_path = Path(tmpdir) / "ready"
            release_path = Path(tmpdir) / "released"
            callback = Mock(
                side_effect=lambda: self.assertFalse(release_path.exists())
            )
            returncode = wait_for_task_process(
                FakeProcess(ready_path),
                ready_path=ready_path,
                release_path=release_path,
                on_window_ready=callback,
                poll_interval_s=0.01,
            )
            release_text = release_path.read_text(encoding="utf-8")

        self.assertEqual(returncode, 0)
        callback.assert_called_once_with()
        self.assertEqual(release_text, "released\n")

    def test_process_wait_does_not_acknowledge_failed_window_release(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ready_path = Path(tmpdir) / "ready"
            release_path = Path(tmpdir) / "released"
            ready_path.write_text("ready\n", encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "curtain failure"):
                wait_for_task_process(
                    Mock(),
                    ready_path=ready_path,
                    release_path=release_path,
                    on_window_ready=Mock(
                        side_effect=RuntimeError("curtain failure")
                    ),
                )

            self.assertFalse(release_path.exists())

    def test_interface_block_passes_ready_marker_and_restores_idle_guard(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            block_dir = Path(tmpdir) / "1_demo"
            block_dir.mkdir()
            (block_dir / "config.json").write_text("{}\n", encoding="utf-8")
            block = PreparedBlock(
                block_num=1,
                block_name="demo",
                launch_path=Path(tmpdir) / "demo.py",
                config_path=block_dir / "config.json",
                output_dir=block_dir,
                block_id="b0000000-0000-4000-8000-000000000001",
            )
            app = object.__new__(TouchInterfaceApp)
            app.python_cmd = "python"
            app.working_dir = Path(tmpdir)
            app.root = Mock()
            app.status_var = Mock()
            app.idle_guard = Mock()
            app.experiment = Mock()
            app.experiment.subprocess_environment.return_value = {"BASE": "1"}
            process = Mock()

            def complete_task(_process, **kwargs):
                kwargs["ready_path"].write_text("ready\n")
                return 0

            with patch(
                "interface.touch_interface.subprocess.Popen",
                return_value=process,
            ) as popen:
                with patch(
                    "interface.touch_interface.wait_for_task_process",
                    side_effect=complete_task,
                ) as wait_for_process:
                    result = app._run_block(block)

        self.assertEqual(result.returncode, 0)
        app.idle_guard.prepare_task_launch.assert_called_once_with()
        child_env = popen.call_args.kwargs["env"]
        self.assertEqual(child_env["BASE"], "1")
        self.assertEqual(
            child_env["NEURO_TASK_WINDOW_READY_PATH"],
            str(block.output_dir / ".task_window_ready"),
        )
        self.assertEqual(
            child_env["NEURO_TASK_WINDOW_RELEASE_PATH"],
            str(block.output_dir / ".task_window_released"),
        )
        self.assertEqual(
            wait_for_process.call_args.kwargs["ready_path"],
            block.output_dir / ".task_window_ready",
        )
        self.assertIs(
            wait_for_process.call_args.kwargs["on_window_ready"],
            app.idle_guard.task_window_ready,
        )
        self.assertEqual(
            wait_for_process.call_args.kwargs["release_path"],
            block.output_dir / ".task_window_released",
        )
        app.idle_guard.enter_idle.assert_called_once_with()
        app.experiment.finish_block.assert_called_once_with(block, task_status="completed", task_exit_code=0)
        self.assertFalse((block.output_dir / ".task_window_ready").exists())

    def test_interface_records_video_for_exact_block_lifetime(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            block_dir = root / "1_demo"
            block_dir.mkdir()
            (block_dir / "config.json").write_text("{}\n", encoding="utf-8")
            video_config = root / "video.json"
            video_config.write_text("{}\n", encoding="utf-8")
            block = PreparedBlock(
                block_num=1,
                block_name="demo",
                launch_path=root / "demo.py",
                config_path=block_dir / "config.json",
                output_dir=block_dir,
                block_id="b0000000-0000-4000-8000-000000000001",
            )
            app = object.__new__(TouchInterfaceApp)
            app.cfg = {
                "record_experiment_video": True,
                "video_config": "video.json",
            }
            app.config_dir = root
            app.python_cmd = "python"
            app.working_dir = root
            app.root = Mock()
            app.status_var = Mock()
            app.idle_guard = None
            app.experiment = Mock()
            app.experiment.subprocess_environment.return_value = {}
            recording = Mock()
            events = []
            recording.stop.side_effect = lambda: events.append("video stopped")

            with patch(
                "interface.touch_interface.record_video",
                side_effect=lambda *args, **kwargs: (
                    events.append("video started") or recording
                ),
            ) as start_video, patch(
                "interface.touch_interface.subprocess.Popen",
                side_effect=lambda *args, **kwargs: (
                    events.append("task started") or Mock()
                ),
            ), patch(
                "interface.touch_interface.wait_for_task_process",
                side_effect=lambda *args, **kwargs: (
                    events.append("task stopped") or 0
                ),
            ):
                result = app._run_block(block)

        self.assertEqual(result.returncode, 0)
        self.assertEqual(
            events,
            ["video started", "task started", "task stopped", "video stopped"],
        )
        start_video.assert_called_once_with(
            block.output_dir / "camera.h264",
            config_path=video_config.resolve(),
        )
        recording.stop.assert_called_once_with()
        app.experiment.finish_block.assert_called_once_with(block, task_status="completed", task_exit_code=0)

    def test_interface_continues_block_when_video_is_unavailable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            block_dir = root / "1_demo"
            block_dir.mkdir()
            (block_dir / "config.json").write_text("{}\n", encoding="utf-8")
            block = PreparedBlock(
                block_num=1,
                block_name="demo",
                launch_path=root / "demo.py",
                config_path=block_dir / "config.json",
                output_dir=block_dir,
                block_id="b0000000-0000-4000-8000-000000000001",
            )
            app = object.__new__(TouchInterfaceApp)
            app.cfg = {
                "record_experiment_video": True,
                "video_config": "video.json",
            }
            app.config_dir = root
            app.python_cmd = "python"
            app.working_dir = root
            app.root = Mock()
            app.status_var = Mock()
            app.idle_guard = None
            app.experiment = Mock()
            app.experiment.subprocess_environment.return_value = {}
            process = Mock()

            with patch(
                "interface.touch_interface.record_video",
                side_effect=RecordingError("camera unavailable"),
            ), patch(
                "interface.touch_interface.subprocess.Popen",
                return_value=process,
            ) as popen, patch(
                "interface.touch_interface.wait_for_task_process",
                return_value=0,
            ) as wait_for_process, patch("builtins.print") as print_mock:
                result = app._run_block(block)

        self.assertEqual(result.returncode, 0)
        popen.assert_called_once()
        wait_for_process.assert_called_once()
        print_mock.assert_called_once_with(
            "Video recording warning for block 1: camera unavailable",
            file=sys.stderr,
        )
        app.experiment.finish_block.assert_called_once_with(block, task_status="completed", task_exit_code=0)

    def test_desktop_exit_restores_touchscreen_before_destroying_interface(self):
        app = object.__new__(TouchInterfaceApp)
        app.task_active = False
        app.idle_guard = Mock()
        app.root = Mock()
        app.status_var = Mock()

        app._exit_to_desktop()

        app.idle_guard.release_for_desktop.assert_called_once_with()
        app.root.destroy.assert_called_once_with()

    def test_desktop_exit_stays_open_if_touchscreen_restore_fails(self):
        app = object.__new__(TouchInterfaceApp)
        app.task_active = False
        app.idle_guard = Mock()
        app.idle_guard.release_for_desktop.side_effect = XInputControlError("failed")
        app.root = Mock()
        app.status_var = Mock()

        with patch("interface.touch_interface.messagebox.showerror") as showerror:
            app._exit_to_desktop()

        app.root.destroy.assert_not_called()
        showerror.assert_called_once()


if __name__ == "__main__":
    unittest.main()
