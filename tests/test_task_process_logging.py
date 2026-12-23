"""A failed task leaves its output on disk and stops the launcher loop."""

import os
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from bin.task_lifecycle import TASK_PROCESS_LOG_FILENAME
from interface.experiment_manager import PreparedBlock
from interface.touch_interface import TouchInterfaceApp, _print_failed_task_output


class TaskProcessLoggingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        config = self.directory / "config.json"
        config.write_text("{}")
        self.script = self.directory / "task.py"
        self.block = PreparedBlock(1, "test", self.script, config, self.directory,
                                   "b0000000-0000-4000-8000-000000000001")
        self.app = object.__new__(TouchInterfaceApp)
        self.app.python_cmd = sys.executable
        self.app.working_dir = self.directory
        self.app.cfg = {}
        self.app.status_var = Mock()
        self.app.idle_guard = None
        self.app.experiment = Mock()
        self.app.experiment.subprocess_environment.return_value = os.environ.copy()
        self.app._hide_interface_for_process = Mock()
        self.app._restore_interface_after_process = Mock()
        self.app._confirm_external_recording_start = Mock(return_value=True)
        self.app.task_active = self.app.cleanup_active = False
        self.log_path = self.directory / TASK_PROCESS_LOG_FILENAME

    def test_real_child_output_is_saved_without_a_pipe_and_preserves_exit_status(self):
        for exit_code in (0, 1, 130):
            with self.subTest(exit_code=exit_code):
                self.log_path.unlink(missing_ok=True)
                self.script.write_text(
                    "import sys\n"
                    "print('task output')\n"
                    # Larger than a pipe buffer; a regression must fail boundedly.
                    "sys.stderr.write('x' * 1_000_000 + '\\n')\n"
                    + ("raise RuntimeError('task failure')\n" if exit_code == 1
                       else f"sys.exit({exit_code})\n")
                )
                shell = io.StringIO()
                with patch("interface.touch_interface.wait_for_task_process",
                           side_effect=lambda process, **kw: process.wait(timeout=5)), \
                     patch("interface.touch_interface.sys.stderr", shell):
                    result = self.app._run_block(self.block)
                self.assertEqual(result.returncode, exit_code)
                status = {0: "completed", 1: "failed", 130: "stopped"}[exit_code]
                self.app.experiment.finish_block.assert_called_with(
                    self.block, task_status=status, task_exit_code=exit_code,
                )
                output = self.log_path.read_text()
                self.assertTrue(output.startswith("task output\n"))
                self.assertIn("x" * 1_000_000, output)
                if exit_code == 1:
                    self.assertIn("Traceback (most recent call last)", output)
                    self.assertIn("RuntimeError: task failure", output)
                    self.assertIn(output, shell.getvalue())
                    self.assertIn(str(self.log_path), shell.getvalue())
                else:
                    self.assertEqual(shell.getvalue(), "")
        self.assertEqual(self.app.experiment.finish_block.call_count, 3)
        self.assertEqual(self.app._restore_interface_after_process.call_count, 3)

    def test_native_failure_prints_entire_thread_dump_without_truncation(self):
        output = ("mmap of bo 63871 failed\nFatal Python error: Aborted\n"
                  + "Thread stack frame\n" * 10_000
                  + "Current thread: TextStim.draw\n")
        self.log_path.write_text(output)
        shell = io.StringIO()
        with patch("interface.touch_interface.sys.stderr", shell):
            _print_failed_task_output(self.log_path, -6)
        self.assertIn(output, shell.getvalue())
        self.assertIn("status -6", shell.getvalue())

    def test_crash_output_prints_before_incomplete_sync_footer_error(self):
        self.script.write_text("raise RuntimeError('original preview crash')\n")
        (self.directory / "sync_protocol.json").write_text('{"end_complete": false}')
        shell = io.StringIO()
        with patch("interface.touch_interface.sys.stderr", shell), \
             patch("interface.touch_interface.wait_for_task_process",
                   side_effect=lambda process, **kw: process.wait(timeout=5)):
            with self.assertRaisesRegex(RuntimeError, "footer did not complete"):
                self.app._run_block(self.block)
        self.assertIn("RuntimeError: original preview crash", shell.getvalue())

    def test_partial_sync_header_marks_even_zero_exit_as_failed(self):
        self.script.write_text("pass\n")
        (self.directory / "sync_protocol.json").write_text('{"start_complete": false, "end_complete": false}')
        with self.assertRaisesRegex(RuntimeError, "header did not complete"):
            self.app._run_block(self.block)
        self.app.experiment.finish_block.assert_called_once_with(
            self.block, task_status="failed", task_exit_code=0,
        )

    def test_failed_loop_shows_saved_diagnostics_and_does_not_start_another_block(self):
        self.script.write_text("raise ValueError('display failure')\n")
        self.app.experiment.prepare_block.return_value = self.block
        with patch("interface.touch_interface.messagebox.showwarning") as warning:
            self.app._run_task("test", {
                "launch": [str(self.script)], "config": [str(self.block.config_path)],
                "order_mode": "sequential", "n_iters": 2,
            })
        self.app.experiment.prepare_block.assert_called_once()
        self.assertIn(str(self.log_path), warning.call_args.args[1])
        self.assertIn("ValueError: display failure", self.log_path.read_text())
        self.assertFalse(self.app.task_active)
