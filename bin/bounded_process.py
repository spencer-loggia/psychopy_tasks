"""Run or stop subprocesses with bounded waits, including on remote filesystems."""
from __future__ import annotations

import os
import signal
import subprocess
import threading
from pathlib import Path
from typing import Optional, Sequence


PROCESS_KILL_SIGNAL = getattr(signal, "SIGKILL", signal.SIGTERM)


def run_command_bounded(
    command: Sequence[str],
    *,
    timeout_s: float,
    cwd: Optional[Path] = None,
    check: bool = False,
) -> subprocess.CompletedProcess:
    """Run a captured text command without an unbounded post-timeout wait.

    Unlike ``subprocess.run(timeout=...)`` on POSIX, this function does not
    wait forever after sending SIGKILL if the child is stuck in an
    uninterruptible filesystem syscall.  Such a child is handed to a daemon
    reaper and ``TimeoutExpired`` is raised promptly.
    """
    args = list(command)
    timeout_s = max(0.0, float(timeout_s))
    process = subprocess.Popen(
        args,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=os.name == "posix",
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        terminate_process(process, process_group=os.name == "posix")
        _close_process_pipes(process)
        raise subprocess.TimeoutExpired(
            args,
            timeout_s,
            output=exc.output,
            stderr=exc.stderr,
        ) from None

    completed = subprocess.CompletedProcess(args, process.returncode, stdout, stderr)
    if check and completed.returncode != 0:
        raise subprocess.CalledProcessError(
            completed.returncode,
            completed.args,
            output=completed.stdout,
            stderr=completed.stderr,
        )
    return completed


def _reap_process_in_background(process: subprocess.Popen) -> None:
    """Eventually reap an uninterruptible child without blocking its caller."""

    def reap() -> None:
        try:
            process.wait()
        except (OSError, subprocess.SubprocessError):
            pass

    threading.Thread(
        target=reap,
        name="remote-filesystem-process-reaper",
        daemon=True,
    ).start()


def _close_process_pipes(process: subprocess.Popen) -> None:
    for stream_name in ("stdin", "stdout", "stderr"):
        stream = getattr(process, stream_name, None)
        if stream is None:
            continue
        try:
            stream.close()
        except OSError:
            pass


def _signal_process(
    process: subprocess.Popen,
    signal_number: int,
    *,
    process_group: bool,
) -> None:
    if process_group and hasattr(os, "killpg"):
        try:
            os.killpg(process.pid, signal_number)
            return
        except OSError:
            pass
    if signal_number == signal.SIGTERM:
        process.terminate()
    else:
        process.kill()


def _kill_remaining_process_group(process: subprocess.Popen) -> None:
    """Best-effort cleanup for descendants left after the group leader exits."""
    if not hasattr(os, "killpg"):
        return
    try:
        os.killpg(process.pid, PROCESS_KILL_SIGNAL)
    except OSError:
        pass


def terminate_process(
    process: subprocess.Popen,
    *,
    timeout_s: float = 0.25,
    process_group: bool = False,
) -> bool:
    """Stop a process with bounded waits; return whether it was reaped."""
    if process.poll() is not None:
        if process_group:
            _signal_process(
                process,
                signal.SIGTERM,
                process_group=True,
            )
            _kill_remaining_process_group(process)
        return True
    timeout_s = max(0.0, float(timeout_s))
    try:
        _signal_process(
            process,
            signal.SIGTERM,
            process_group=process_group,
        )
        process.wait(timeout=timeout_s)
        if process_group:
            _kill_remaining_process_group(process)
        return True
    except OSError:
        if process.poll() is not None:
            if process_group:
                _kill_remaining_process_group(process)
            return True
    except subprocess.TimeoutExpired:
        pass

    try:
        _signal_process(
            process,
            PROCESS_KILL_SIGNAL,
            process_group=process_group,
        )
        process.wait(timeout=timeout_s)
        return True
    except OSError:
        if process.poll() is not None:
            if process_group:
                _kill_remaining_process_group(process)
            return True
    except subprocess.TimeoutExpired:
        pass

    _reap_process_in_background(process)
    return False
