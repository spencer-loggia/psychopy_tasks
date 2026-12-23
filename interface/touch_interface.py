#!/usr/bin/env python3
"""
Touch-friendly Tk launcher for experiment tasks and simple utilities.
"""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional
import tkinter as tk
import urllib.request
from email.utils import parsedate_to_datetime

_project_root = Path(__file__).resolve().parents[1]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from bin import tk_dialogs as messagebox
from bin.sync_bar import SyncBarConfig
from bin.screen import (
    MAIN_SCREEN_ENV,
    SCREEN_ENV_OVERRIDE_ENV,
    SECONDARY_SCREEN_ENV,
    ScreenGeometry,
    get_tk_screens,
    load_screen_config,
    parse_screen_selector,
    resolve_task_screens,
    select_screen,
    set_tk_window_fullscreen,
)
from interface.rig_mode import (
    IS_RIG_ENV_VAR,
    PORTABLE_MODE_VALUE,
    SWITCH_TO_PORTABLE_SCRIPT,
    mode_button_label,
    mode_command_for_target_mode,
    mode_script_for_target_mode,
    normalize_is_rig,
    target_mode_for_current_mode,
)
from interface.data_sync import (
    ExperimentDataSync,
    SyncPlan,
    run_command_bounded,
    terminate_process,
)
from bin.tk_dialogs import bind_dialog_keys, choose_dialog
from interface.experiment_manager import (
    ExperimentManager,
    PreparedBlock,
    incomplete_sync_packet,
    task_run_sequence,
)
from interface.experiment_quiet_mode import create_experiment_quiet_mode
from interface.experiment_eye_tracker import request_eye_tracker_shutdown
from interface.hardware_debug import HardwareDebugPanel
from bin.eye_tracker_warnings import show_eye_tracker_warning
from bin.task_lifecycle import (
    TASK_PROCESS_LOG_FILENAME,
    TASK_WINDOW_READY_ENV,
    TASK_WINDOW_RELEASE_ENV,
    USER_EXIT_CODE,
)
from interface.x11_idle_guard import (
    ExperimentIdleGuard,
    create_experiment_idle_guard,
    stop_task_process,
    wait_for_task_process,
)
from video import record as record_video
from video.recorder import RecordingError


def _print_failed_task_output(path, returncode):
    """Echo existing crash output to the shell without buffering a long run."""
    if returncode in (0, USER_EXIT_CODE):
        return
    print(f"\nTask exited with status {returncode}. Full process output from {path}:",
          file=sys.stderr, flush=True)
    try:
        with path.open("r", encoding="utf-8", errors="replace") as output:
            shutil.copyfileobj(output, sys.stderr, length=64 * 1024)
    except OSError as exc:
        print(f"Could not read task output: {exc}", file=sys.stderr)
    print(file=sys.stderr, flush=True)


BUTTON_BG = "#f7f7f7"
BUTTON_ACTIVE_BG = "#d9d9d9"
BUTTON_SELECTION_COLOR = "#2563eb"
MENU_KEYS = ("<Up>", "<Down>", "<Return>", "<KP_Enter>")
SHUTDOWN_BUTTON_BG = "#b91c1c"
SHUTDOWN_BUTTON_ACTIVE_BG = "#7f1d1d"
TOUCH_SCROLL_THRESHOLD_PX = 12
WHEEL_SCROLL_UNITS = 3
REMOTE_GIT_TIMEOUT_SECONDS = 10
DATA_SYNC_STALL_TIMEOUT_SECONDS = 60


class CleanupResult(Enum):
    SUCCESS = "success"
    UNAVAILABLE = "unavailable"
    CANCELLED = "cancelled"

    def __bool__(self) -> bool:
        return self is CleanupResult.SUCCESS


class SyncDialogResult(Enum):
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


@dataclass(frozen=True)
class CleanupReport:
    code_ok: bool
    data_result: CleanupResult
    code_detail: str
    data_detail: str

    @property
    def summary(self) -> str:
        data = {
            CleanupResult.SUCCESS: "Data sync completed",
            CleanupResult.UNAVAILABLE: "Data sync failed; local data retained",
            CleanupResult.CANCELLED: "Data sync cancelled; local data retained",
        }[self.data_result]
        return f"{data}. Code update {'completed' if self.code_ok else 'failed'}."

    @property
    def details(self) -> str:
        return f"{self.summary}\n\nData sync: {self.data_detail}\n\nCode update: {self.code_detail}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Touch launcher for neuro_tasks")
    parser.add_argument(
        "--config", help="Path to launcher config JSON; omit for the recovery/debug menu",
    )
    parser.add_argument("--main_screen", default=None, help="Main task screen index or output name")
    parser.add_argument("--experimenter_screen", default=None, help="Experimenter screen index or output name")
    parser.add_argument("--debug-mode", action="store_true", help="Open hardware Debug Mode directly")
    return parser.parse_args()


def _expect_dict(value: Any, name: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Config field '{name}' must be a JSON object")
    return value


def load_launcher_config(path: Path, *, validate_experiment: bool = True) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Config path must be a regular JSON file: {path}")

    with path.open("r", encoding="utf-8") as config_fh:
        cfg = json.load(config_fh)

    if not isinstance(cfg, dict):
        raise ValueError("Launcher config must contain a top-level JSON object")
    if validate_experiment:
        SyncBarConfig.from_mapping(cfg.get("sync_bar"))
    return cfg


def resolve_launcher_screen(root, cfg, *, experimenter_selector=None):
    """Resolve only the operator display; stale task selectors cannot gate the menu."""
    screens = cfg.get("screens")
    screens = screens if isinstance(screens, dict) else {}
    configured_experimenter = screens.get(
        "experimenter",
        screens.get("secondary", cfg.get("experimenter_screen", cfg.get("secondary_screen"))),
    )
    interface_cfg = {"screens": {"experimenter": configured_experimenter}}
    candidates = []
    try:
        # Preserve normal CLI/config/environment precedence when it is valid.
        candidates.append(load_screen_config(
            interface_cfg, cli_main=0, cli_experimenter=experimenter_selector,
        )["experimenter"])
    except Exception as exc:
        print(f"Launcher display fallback: {exc}", file=sys.stderr)
    # A malformed selector must not hide a valid selector from another source.
    candidates.extend((experimenter_selector, configured_experimenter, os.environ.get(SECONDARY_SCREEN_ENV)))
    try:
        attached_screens = [
            screen for screen in get_tk_screens(root)
            if screen.width > 1 and screen.height > 1
        ]
        for candidate in candidates:
            try:
                selector = parse_screen_selector(candidate, "experimenter")
                if selector is not None:
                    screen = select_screen(attached_screens, selector, role="experimenter")
                    if screen is not None:
                        return screen
            except Exception as exc:
                print(f"Ignoring unavailable launcher display selector: {exc}", file=sys.stderr)
        if attached_screens:
            return attached_screens[1 if len(attached_screens) > 1 else 0]
    except Exception as exc:
        print(f"Using default Tk display: {exc}", file=sys.stderr)
    return ScreenGeometry(
        0, 0, 0, max(1, root.winfo_screenwidth()),
        max(1, root.winfo_screenheight()), "primary",
    )


def format_diagnostic_report(result: Mapping[str, Any]) -> str:
    """Format a complete, touch-dialog-friendly system diagnostic report."""
    success = bool(result.get("success", False))
    refresh_rate = result.get("refresh_rate_hz")
    try:
        refresh_text = f"{float(refresh_rate):.3f} Hz" if refresh_rate is not None else "unavailable"
    except (TypeError, ValueError):
        refresh_text = "unavailable"

    lines = [
        "SYSTEM DIAGNOSTIC PASSED" if success else "SYSTEM DIAGNOSTIC FOUND ERRORS",
        f"Main monitor refresh rate: {refresh_text}",
        "",
        "Checks:",
    ]
    checks = result.get("checks", [])
    if not isinstance(checks, list):
        checks = []
    failures = []
    for check in checks:
        if not isinstance(check, dict):
            continue
        status = str(check.get("status", "fail")).strip().lower()
        label = {"pass": "PASS", "fail": "FAIL", "skip": "SKIP"}.get(
            status,
            status.upper() or "FAIL",
        )
        name = str(check.get("name", "Unnamed check"))
        detail = str(check.get("detail", "")).strip()
        lines.append(f"[{label}] {name}: {detail}" if detail else f"[{label}] {name}")
        if status == "fail":
            error = str(check.get("error", "")).strip() or detail or "Unknown error"
            failures.append(f"- {name}: {error}")

    if not checks:
        failures.append("- Diagnostic runner: no check results were produced")
    if failures:
        lines.extend(("", "Errors:", *failures))
    return "\n".join(lines)


def _resolve_candidate(path_value: str, search_roots: Iterable[Path]) -> Path:
    raw_path = Path(path_value).expanduser()
    if raw_path.is_absolute():
        return raw_path

    for root in search_roots:
        candidate = (root / raw_path).resolve()
        if candidate.exists():
            return candidate

    first_root = next(iter(search_roots), Path.cwd())
    return (first_root / raw_path).resolve()


def _get_working_directory(environment_cfg: Dict[str, Any], config_dir: Path) -> Path:
    working_dir_value = environment_cfg.get("working_directory", environment_cfg.get("working_dir"))
    if not working_dir_value:
        raise KeyError("Config must define environment.working_directory or environment.working_dir")
    working_dir = _resolve_candidate(str(working_dir_value), (config_dir, Path.cwd()))
    if not working_dir.exists() or not working_dir.is_dir():
        raise ValueError(f"Working directory does not exist or is not a directory: {working_dir}")
    return working_dir


def wheel_scroll_units(*, delta: int = 0, button_num: Optional[int] = None) -> int:
    """Normalize Windows/macOS wheel deltas and X11 Button-4/5 events."""
    if button_num == 4:
        return -WHEEL_SCROLL_UNITS
    if button_num == 5:
        return WHEEL_SCROLL_UNITS
    delta = int(delta)
    if delta == 0:
        return 0
    notches = max(1, int(round(abs(delta) / 120.0)))
    direction = -1 if delta > 0 else 1
    return direction * notches * WHEEL_SCROLL_UNITS


def touch_drag_exceeds_threshold(start_y: float, current_y: float) -> bool:
    return abs(float(current_y) - float(start_y)) >= TOUCH_SCROLL_THRESHOLD_PX


def touch_drag_scroll_fraction(
    *,
    initial_first: float,
    start_y: float,
    current_y: float,
    content_height: float,
    visible_fraction: float,
) -> float:
    """Translate a direct-manipulation vertical drag into a canvas yview value."""
    if content_height <= 0.0 or visible_fraction >= 1.0:
        return 0.0
    max_first = max(0.0, 1.0 - float(visible_fraction))
    requested = float(initial_first) + (
        (float(start_y) - float(current_y)) / float(content_height)
    )
    return min(max(requested, 0.0), max_first)


class ScrollableButtonFrame(tk.Frame):
    def __init__(self, master: tk.Misc, **kwargs: Any):
        super().__init__(master, **kwargs)
        self.canvas = tk.Canvas(self, highlightthickness=0, yscrollincrement=20)
        self.scrollbar = tk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = tk.Frame(self.canvas)
        self._touch_start_y: Optional[float] = None
        self._touch_initial_first = 0.0
        self._touch_moved = False
        self._pressed_button: Optional[tk.Button] = None
        self._pressed_button_relief: Optional[str] = None
        self._buttons: list[tk.Button] = []
        self._selected_button: Optional[tk.Button] = None

        self.inner.bind("<Configure>", self._on_inner_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas_window = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")

        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")
        self._bind_scroll_surface(self.canvas)
        self._bind_scroll_surface(self.inner)

    def _on_inner_configure(self, _event: tk.Event) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event: tk.Event) -> None:
        self.canvas.itemconfigure(self.canvas_window, width=event.width)

    def _bind_wheel(self, widget: tk.Misc) -> None:
        widget.bind("<MouseWheel>", self._on_mousewheel, add="+")
        widget.bind("<Button-4>", self._on_mousewheel, add="+")
        widget.bind("<Button-5>", self._on_mousewheel, add="+")

    def _bind_scroll_surface(self, widget: tk.Misc) -> None:
        self._bind_wheel(widget)
        widget.bind("<ButtonPress-1>", self._on_touch_press, add="+")
        widget.bind("<B1-Motion>", self._on_touch_motion, add="+")
        widget.bind("<ButtonRelease-1>", self._on_touch_release, add="+")

    def register_button(self, button: tk.Button) -> None:
        """Register a menu button for keyboard, tap, and drag navigation."""
        self._buttons.append(button)
        button.configure(
            takefocus=True,
            highlightthickness=3,
            highlightbackground=self.inner.cget("bg"),
            highlightcolor=BUTTON_SELECTION_COLOR,
        )
        button.bind("<FocusIn>", lambda event: self._on_button_focus(button), add="+")
        if self._selected_button is None and str(button.cget("state")) != "disabled":
            self._select_button(button)
        self._bind_wheel(button)
        button.bind(
            "<ButtonPress-1>",
            lambda event, target=button: self._on_touch_press(event, target),
            add="+",
        )
        button.bind("<B1-Motion>", self._on_touch_motion, add="+")
        button.bind("<ButtonRelease-1>", self._on_touch_release, add="+")

    def reset_scroll(self) -> None:
        self._reset_touch_gesture()
        self._buttons.clear()
        self._selected_button = None
        self.after_idle(lambda: self.canvas.yview_moveto(0.0))

    def _select_button(self, button: tk.Button) -> None:
        if self._selected_button is not None:
            self._selected_button.configure(
                highlightbackground=self.inner.cget("bg"),
                highlightcolor=self.inner.cget("bg"),
            )
        self._selected_button = button
        button.configure(
            highlightbackground=BUTTON_SELECTION_COLOR,
            highlightcolor=BUTTON_SELECTION_COLOR,
        )

    def _on_button_focus(self, button: tk.Button) -> None:
        if button in self._buttons and str(button.cget("state")) != "disabled":
            self._select_button(button)
            self._ensure_button_visible(button)

    def move_selection(self, direction: int) -> None:
        buttons = [button for button in self._buttons if str(button.cget("state")) != "disabled"]
        if not buttons:
            return
        if self._selected_button in buttons:
            index = (buttons.index(self._selected_button) + direction) % len(buttons)
        else:
            index = 0 if direction > 0 else len(buttons) - 1
        button = buttons[index]
        self._select_button(button)
        button.focus_set()
        self._ensure_button_visible(button)

    def invoke_selection(self) -> None:
        button = self._selected_button
        if button is not None and str(button.cget("state")) != "disabled":
            button.invoke()

    def _ensure_button_visible(self, button: tk.Button) -> None:
        bbox = self.canvas.bbox("all")
        if bbox is None or bbox[3] <= bbox[1]:
            return
        height = float(bbox[3] - bbox[1])
        first, last = self.canvas.yview()
        top = float(button.winfo_y() - bbox[1])
        bottom = top + button.winfo_height()
        # Leave room for the canvas to round to its wheel scroll increment.
        margin = float(self.canvas.cget("yscrollincrement"))
        if top < first * height:
            self.canvas.yview_moveto(max(0.0, (top - margin) / height))
        elif bottom > last * height:
            self.canvas.yview_moveto((bottom + margin) / height - (last - first))

    def _on_mousewheel(self, event: tk.Event) -> str:
        units = wheel_scroll_units(
            delta=getattr(event, "delta", 0),
            button_num=getattr(event, "num", None),
        )
        if units:
            self.canvas.yview_scroll(units, "units")
        return "break"

    def _on_touch_press(
        self,
        event: tk.Event,
        button: Optional[tk.Button] = None,
    ) -> str:
        self._reset_touch_gesture()
        self._touch_start_y = float(event.y_root)
        self._touch_initial_first = float(self.canvas.yview()[0])
        self._pressed_button = button
        if button is not None and str(button.cget("state")) != "disabled":
            self._select_button(button)
            self._pressed_button_relief = str(button.cget("relief"))
            button.configure(relief="sunken")
        return "break"

    def _on_touch_motion(self, event: tk.Event) -> str:
        if self._touch_start_y is None:
            return "break"
        current_y = float(event.y_root)
        if not self._touch_moved:
            self._touch_moved = touch_drag_exceeds_threshold(
                self._touch_start_y,
                current_y,
            )
            if self._touch_moved:
                self._restore_pressed_button_relief()
        if not self._touch_moved:
            return "break"

        bbox = self.canvas.bbox("all")
        content_height = float(bbox[3] - bbox[1]) if bbox is not None else 0.0
        first, last = self.canvas.yview()
        visible_fraction = float(last) - float(first)
        self.canvas.yview_moveto(
            touch_drag_scroll_fraction(
                initial_first=self._touch_initial_first,
                start_y=self._touch_start_y,
                current_y=current_y,
                content_height=content_height,
                visible_fraction=visible_fraction,
            )
        )
        return "break"

    def _on_touch_release(self, event: tk.Event) -> str:
        button = self._pressed_button
        should_invoke = bool(
            button is not None
            and not self._touch_moved
            and str(button.cget("state")) != "disabled"
            and self._event_is_inside_button(event, button)
        )
        self._reset_touch_gesture()
        if should_invoke and button is not None:
            button.invoke()
        return "break"

    @staticmethod
    def _event_is_inside_button(event: tk.Event, button: tk.Button) -> bool:
        x = float(event.x_root) - float(button.winfo_rootx())
        y = float(event.y_root) - float(button.winfo_rooty())
        return 0.0 <= x < float(button.winfo_width()) and 0.0 <= y < float(
            button.winfo_height()
        )

    def _restore_pressed_button_relief(self) -> None:
        if self._pressed_button is None or self._pressed_button_relief is None:
            return
        try:
            self._pressed_button.configure(relief=self._pressed_button_relief)
        except tk.TclError:
            pass
        self._pressed_button_relief = None

    def _reset_touch_gesture(self) -> None:
        self._restore_pressed_button_relief()
        self._touch_start_y = None
        self._touch_initial_first = 0.0
        self._touch_moved = False
        self._pressed_button = None


class TouchInterfaceApp:
    def __init__(
        self,
        root: tk.Tk,
        config_path: Optional[Path],
        cfg: Dict[str, Any],
        *,
        screen_info,
        idle_guard: Optional[ExperimentIdleGuard] = None,
        main_selector=None,
        experimenter_selector=None,
        config_error: str = "",
    ):
        self.root = root
        # main() handles path resolution inside its recovery boundary. Do not
        # resolve a broken path a second time while building the recovery menu.
        self.config_path = config_path
        self.config_dir = config_path.parent if config_path is not None else _project_root
        self.cfg = cfg
        self.screen_info = screen_info
        self.idle_guard = idle_guard
        self.main_selector = main_selector
        self.experimenter_selector = experimenter_selector
        self.config_error = config_error
        self.environment_cfg = cfg.get("environment") if isinstance(cfg.get("environment"), dict) else {}
        self.tasks_cfg = cfg.get("tasks") if isinstance(cfg.get("tasks"), dict) else {}
        self.subjects_cfg = cfg.get("subjects") if isinstance(cfg.get("subjects"), dict) else {}
        # Do not probe configured directories/mounts just to show Debug Mode.
        self.working_dir = _project_root
        self.python_cmd = str(self.environment_cfg.get("python") or sys.executable).strip()

        self.task_active = False
        self.cleanup_active = False
        self.status_var = tk.StringVar(value="Ready")
        self.page_title_var = tk.StringVar(value="Task Launcher")
        self.page_stack: list[tuple[str, Dict[str, Any]]] = []
        self.experiment: Optional[ExperimentManager] = None
        self.quiet_mode = None
        self.debug_panel = None
        self._startup_done = False
        self.is_rig = normalize_is_rig(os.environ.get(IS_RIG_ENV_VAR)) or PORTABLE_MODE_VALUE

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._exit_to_desktop)
        self._initialize_startup_mask()

    def _initialize_startup_mask(self) -> None:
        """Cover a configured subject display without gating the recovery menu."""
        if self.config_error:
            return
        try:
            if self.idle_guard is None:
                if self.cfg.get("mask_main_inputs") is not True:
                    return
                screen_cfg = load_screen_config(
                    self.cfg, cli_main=self.main_selector,
                    cli_experimenter=self.experimenter_selector,
                )
                main_screen, experimenter_screen = resolve_task_screens(
                    screen_cfg, allow_same_screen=True,
                )
                if experimenter_screen is None:
                    return
                # The launcher may have fallen back to the only attached
                # display. Never cover or disable that recovery interface,
                # even if a stale selector invents a second screen index.
                operator = self.screen_info
                if (
                    min(main_screen.x + main_screen.width, operator.x + operator.width)
                    > max(main_screen.x, operator.x)
                    and min(main_screen.y + main_screen.height, operator.y + operator.height)
                    > max(main_screen.y, operator.y)
                ):
                    return
                self.idle_guard = create_experiment_idle_guard(
                    self.root, self.cfg, main_screen, experimenter_screen, tk_module=tk,
                )
            if self.idle_guard is not None:
                self.idle_guard.enter_idle()
        except Exception as exc:
            # No modal warning or experiment initialization here. Explicit
            # experiment/diagnostic actions still retry and enforce setup.
            print(f"Startup main-screen mask unavailable; Debug Mode remains available: {exc}", file=sys.stderr)

    def _prepare_experiment_environment(self) -> bool:
        """Keep strict experiment checks behind experiment/diagnostic actions."""
        try:
            if self.config_error:
                raise ValueError(self.config_error)
            if self.config_path is None:
                raise ValueError("Supply --config with a valid launcher configuration to run experiments")
            self.environment_cfg = _expect_dict(self.cfg.get("environment"), "environment")
            self.tasks_cfg = _expect_dict(self.cfg.get("tasks"), "tasks")
            self.subjects_cfg = _expect_dict(self.cfg.get("subjects"), "subjects")
            if not self.subjects_cfg or any(
                not str(name).strip() or not str(code).strip()
                for name, code in self.subjects_cfg.items()
            ):
                raise ValueError("Config must include non-empty subject names and codes")
            self.working_dir = _get_working_directory(self.environment_cfg, self.config_dir)
            self.python_cmd = str(self.environment_cfg.get("python", "")).strip()
            if not self.python_cmd:
                raise KeyError("Config must define environment.python")
            SyncBarConfig.from_mapping(self.cfg.get("sync_bar"))
            screen_cfg = load_screen_config(
                self.cfg, cli_main=self.main_selector,
                cli_experimenter=self.experimenter_selector,
            )
            main_screen, experimenter_screen = resolve_task_screens(
                screen_cfg, allow_same_screen=True,
            )
            if self.idle_guard is None:
                self.idle_guard = create_experiment_idle_guard(
                    self.root, self.cfg, main_screen, experimenter_screen, tk_module=tk,
                )
            if self.idle_guard is not None:
                self.idle_guard.enter_idle()
            # Child tasks retain the strict, canonical physical-output policy.
            os.environ[MAIN_SCREEN_ENV] = str(main_screen.name or main_screen.index)
            os.environ[SECONDARY_SCREEN_ENV] = (
                "" if experimenter_screen is None
                else str(experimenter_screen.name or experimenter_screen.index)
            )
            os.environ[SCREEN_ENV_OVERRIDE_ENV] = "1"
            if self.quiet_mode is None:
                self.quiet_mode = create_experiment_quiet_mode(self.cfg)
            if not self._startup_done:
                self.is_rig = self._initialize_is_rig_mode()
                self.startup()
                self._startup_done = True
            return True
        except Exception as exc:
            self.status_var.set(f"Experiment setup unavailable: {exc}. Debug Mode is available.")
            print(f"Experiment setup unavailable: {exc}", file=sys.stderr)
            return False

    def _open_debug_mode(self) -> None:
        if self.task_active or self.experiment is not None or getattr(self, "cleanup_active", False):
            return
        if self.debug_panel is not None:
            self.debug_panel.tkraise()
            return
        # Do not touch an existing main-screen guard here: even its cleanup may
        # depend on an unplugged display/touchscreen. It owns no output pins.
        self.debug_panel = HardwareDebugPanel(
            self.root, self.cfg, scroll_frame_class=ScrollableButtonFrame,
            on_close=self._debug_closed, config_dir=self.config_dir,
        )

    def _debug_closed(self) -> None:
        self.debug_panel = None
        self._render_root_menu()

    def _is_launchable_task(self, task_cfg: Dict[str, Any]) -> bool:
        return "launch" in task_cfg

    def _enter_page(self, page_name: str, page_cfg: Dict[str, Any]) -> None:
        self.page_stack.append((page_name, page_cfg))
        self._render_current_page()

    def _go_back(self) -> None:
        if len(self.page_stack) <= 1:
            return
        self.page_stack.pop()
        self._render_current_page()

    def _current_page(self) -> tuple[str, Dict[str, Any]]:
        return self.page_stack[-1]

    def _current_page_label(self) -> str:
        labels = [label for label, _page in self.page_stack]
        return " / ".join(labels)
    
    def attempt_rectify_timezone(self) -> None:
        try:
            with urllib.request.urlopen("https://www.google.com", timeout=5) as r:
                dt = parsedate_to_datetime(r.headers["Date"])  # UTC from HTTP Date header

            # Force system clock to that UTC time
            subprocess.run(
                ["sudo", "date", "-u", "-s", dt.strftime("%Y-%m-%d %H:%M:%S")],
                check=True,
            )

        except Exception as e:
            print(f"Could not sync time: {e}")

    def pull_latest_code(self) -> bool:
        """Pull from the mirror, recording operation errors separately from data sync."""
        remote_git_url = str(self.cfg.get("remote_git_url", "")).strip()
        if not remote_git_url:
            self._code_update_detail = "remote_git_url is not configured"
            print(f"Code update error: {self._code_update_detail}", file=sys.stderr)
            return False
        try:
            for command in (
                ["git", "reset", "--hard"],
                ["git", "pull", remote_git_url],
            ):
                run_command_bounded(
                    command,
                    cwd=self.working_dir,
                    check=True,
                    timeout_s=REMOTE_GIT_TIMEOUT_SECONDS,
                )
        except subprocess.TimeoutExpired as exc:
            self._code_update_detail = (
                f"Command timed out after {exc.timeout} seconds: {' '.join(exc.cmd)}"
            )
            if exc.stderr:
                detail = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr
                self._code_update_detail += f"\n{detail.strip()}"
            print(f"Code update error: {self._code_update_detail}", file=sys.stderr)
            return False
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or str(exc)).strip()
            self._code_update_detail = f"{' '.join(exc.cmd)} (exit {exc.returncode}):\n{detail}"
            print(f"Code update error: {self._code_update_detail}", file=sys.stderr)
            return False
        except Exception as exc:
            self._code_update_detail = f"{remote_git_url}: {exc}"
            print(f"Code update error: {self._code_update_detail}", file=sys.stderr)
            return False
        self._code_update_detail = f"Updated from {remote_git_url}"
        return True

    def _write_sync_log(self, message: str) -> bool:
        """Keep diagnostics locally even when the remote drive cannot be used."""
        try:
            path = self.working_dir / "logs" / "interface_sync.log"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(f"{datetime.now(timezone.utc).isoformat()}\n{message}\n\n")
            return True
        except OSError as exc:
            print(f"Could not save sync diagnostics: {exc}", file=sys.stderr)
            return False

    def _data_sync_failed(self, detail: str) -> CleanupResult:
        self._data_sync_detail = detail
        print(f"Data sync error: {detail}", file=sys.stderr)
        self.status_var.set("Data sync failed; local data retained")
        return CleanupResult.UNAVAILABLE

    def startup(self) -> None:
        os.chdir(self.working_dir)
        if not self.pull_latest_code():
            self.status_var.set("Code update failed; using local code. See logs/interface_sync.log")
            self._write_sync_log(f"Startup code update failed:\n{getattr(self, '_code_update_detail', 'No details available')}")

    def cleanup(self) -> CleanupResult:
        """Attempt both remotes and distinguish success, failure, and cancel."""
        if getattr(self, "cleanup_active", False):
            return CleanupResult.UNAVAILABLE
        self.cleanup_active = True
        try:
            if not getattr(self, "_startup_done", True):
                try:
                    self.working_dir = _get_working_directory(self.environment_cfg, self.config_dir)
                except Exception as exc:
                    # Recovery defaults must never become a target for Git
                    # reset/data cleanup when the configured checkout is bad.
                    self.cleanup_report = CleanupReport(
                        False, CleanupResult.UNAVAILABLE,
                        f"Cleanup unavailable: {exc}", "No configured working directory",
                    )
                    self.status_var.set(self.cleanup_report.summary)
                    return CleanupResult.UNAVAILABLE
            self._code_update_detail = "No code-update details available"
            self._data_sync_detail = "No data-sync details available"
            code_available = self.pull_latest_code()
            try:
                data_result = self.sync_data()
            except Exception as exc:
                data_result = self._data_sync_failed(str(exc))
            self.cleanup_report = CleanupReport(
                code_available, data_result, self._code_update_detail, self._data_sync_detail,
            )
            self._sync_log_saved = self._write_sync_log(self.cleanup_report.details)
            self.status_var.set(self.cleanup_report.summary)
            if data_result is CleanupResult.CANCELLED:
                return CleanupResult.CANCELLED
            if code_available and data_result is CleanupResult.SUCCESS:
                return CleanupResult.SUCCESS
            return CleanupResult.UNAVAILABLE
        finally:
            self.cleanup_active = False

    def sync_data(self) -> CleanupResult:
        """Sync data, preserving cancellation separately from network failure."""
        remote_value = str(self.cfg.get("remote_data_url", "")).strip()
        data_sync = ExperimentDataSync(
            self.working_dir / "logs",
            Path(remote_value) if remote_value else None,
        )
        try:
            preparation = data_sync.prepare()
        except Exception as exc:
            return self._data_sync_failed(f"Could not prepare sync to {remote_value}: {exc}")
        if preparation.warning:
            return self._data_sync_failed(preparation.warning)
        if preparation.plan is None:
            self._data_sync_detail = "No local experiments to copy"
            return CleanupResult.SUCCESS

        plan = preparation.plan
        self.status_var.set(f"Syncing {len(plan.experiments)} experiment(s)...")
        self.root.update_idletasks()
        try:
            data_sync.clear_upload_markers(plan)
        except OSError as exc:
            return self._data_sync_failed(
                f"Could not clear upload markers at {plan.destination}; local data was retained: {exc}"
            )
        with tempfile.TemporaryFile(
            mode="w+t", encoding="utf-8"
        ) as error_file, tempfile.TemporaryFile(
            mode="w+t", encoding="utf-8"
        ) as progress_file:
            try:
                process = subprocess.Popen(
                    plan.command,
                    cwd=self.working_dir,
                    stdout=progress_file,
                    stderr=error_file,
                    text=True,
                    start_new_session=os.name == "posix",
                )
            except OSError as exc:
                return self._data_sync_failed(f"Could not start rsync to {plan.destination}: {exc}")

            dialog_result = self._show_sync_dialog(process, plan, progress_file)
            # Read stderr before every exit path, including a stalled transfer.
            error_file.seek(0)
            error_detail = error_file.read().strip()
            if dialog_result is SyncDialogResult.CANCELLED:
                self._data_sync_detail = f"Copy to {plan.destination} cancelled; no local data was removed"
                if error_detail:
                    self._data_sync_detail += f"\n{error_detail}"
                print("Data sync cancelled; no local data was removed")
                self.status_var.set("Data sync cancelled")
                return CleanupResult.CANCELLED
            if dialog_result is SyncDialogResult.TIMED_OUT:
                return self._data_sync_failed(
                    f"rsync to {plan.destination} produced no progress output for "
                    f"{DATA_SYNC_STALL_TIMEOUT_SECONDS} seconds and was stopped."
                    + (f"\n{error_detail}" if error_detail else "")
                )

            returncode = process.poll()
            if returncode is None:
                terminate_process(process, process_group=os.name == "posix")
                return self._data_sync_failed(
                    f"rsync to {plan.destination} did not exit after its dialog closed"
                    + (f"\n{error_detail}" if error_detail else "")
                )

        if returncode != 0:
            return self._data_sync_failed(
                f"rsync to {plan.destination} exited with status {returncode}. "
                "The copy was not confirmed complete; local data was retained."
                + (f"\n{error_detail}" if error_detail else "")
            )

        try:
            data_sync.mark_upload_complete(plan)
        except OSError as exc:
            return self._data_sync_failed(
                f"Copied data to {plan.destination}, but could not mark uploads complete; "
                f"local data was retained: {exc}"
            )

        self._data_sync_detail = (
            f"Copied {plan.source} to {plan.destination} successfully; upload completion markers written"
        )
        try:
            removed = data_sync.prune(plan)
        except OSError as exc:
            self._data_sync_detail += f"\nSome old local data could not be removed: {exc}"
            print(f"Data prune warning: {exc}")
            self.status_var.set("Data synced; some old local data could not be removed")
            return CleanupResult.SUCCESS

        self._data_sync_detail += (
            f"\nRetained {plan.retained_experiment.name} locally; removed {len(removed)} older experiments"
        )
        self.status_var.set(
            f"Data synced; retained {plan.retained_experiment.name} locally "
            f"and removed {len(removed)} older experiment(s)"
        )
        return CleanupResult.SUCCESS

    def _show_sync_dialog(
        self,
        process: subprocess.Popen,
        plan: SyncPlan,
        progress_file: Optional[Any] = None,
    ) -> SyncDialogResult:
        """Keep sync responsive and stop it after a period without progress."""
        dialog = tk.Toplevel(self.root)
        dialog.title("Syncing Experiment Data")
        dialog.transient(self.root)
        dialog.resizable(False, False)
        dialog.grab_set()
        outcome: Optional[SyncDialogResult] = None
        poll_after_id: Optional[str] = None

        def progress_size() -> int:
            if progress_file is None:
                return 0
            try:
                return os.fstat(progress_file.fileno()).st_size
            except (OSError, ValueError):
                return 0

        last_progress_size = progress_size()
        last_progress_at = time.monotonic()

        tk.Label(
            dialog,
            text=(
                f"Syncing {len(plan.experiments)} experiment(s) to\n"
                f"{plan.destination}\n\n"
                "Old local experiments are removed only after a successful sync."
            ),
            font=("Helvetica", 16),
            padx=28,
            pady=24,
            justify="center",
        ).pack(fill="both", expand=True)

        def finish(result: SyncDialogResult, *, stop_process: bool) -> None:
            nonlocal outcome, poll_after_id
            if outcome is not None:
                return
            outcome = result
            if stop_process:
                terminate_process(
                    process,
                    process_group=os.name == "posix",
                )
            if poll_after_id is not None:
                try:
                    dialog.after_cancel(poll_after_id)
                except tk.TclError:
                    pass
                poll_after_id = None
            try:
                if dialog.winfo_exists():
                    dialog.destroy()
            except tk.TclError:
                pass

        def cancel() -> None:
            finish(SyncDialogResult.CANCELLED, stop_process=True)

        cancel_button = tk.Button(
            dialog,
            text="Cancel Sync",
            command=cancel,
            font=("Helvetica", 18, "bold"),
            padx=20,
            pady=14,
            bg=SHUTDOWN_BUTTON_BG,
            fg="white",
            activebackground=SHUTDOWN_BUTTON_ACTIVE_BG,
            activeforeground="white",
        )
        cancel_button.pack(fill="x", padx=28, pady=(0, 24))
        bind_dialog_keys(dialog, [cancel_button], cancel=cancel)

        def poll_process() -> None:
            nonlocal last_progress_at, last_progress_size, poll_after_id
            poll_after_id = None
            if process.poll() is not None:
                finish(SyncDialogResult.COMPLETED, stop_process=False)
                return

            now = time.monotonic()
            current_progress_size = progress_size()
            if current_progress_size > last_progress_size:
                last_progress_size = current_progress_size
                last_progress_at = now
            if now - last_progress_at >= DATA_SYNC_STALL_TIMEOUT_SECONDS:
                finish(SyncDialogResult.TIMED_OUT, stop_process=True)
                return
            poll_after_id = dialog.after(100, poll_process)

        poll_after_id = dialog.after(100, poll_process)
        try:
            self.root.wait_window(dialog)
        finally:
            if outcome is None:
                finish(SyncDialogResult.CANCELLED, stop_process=True)
        return outcome or SyncDialogResult.CANCELLED

    def _initialize_is_rig_mode(self) -> str:
        raw_mode = os.environ.get(IS_RIG_ENV_VAR)
        current_mode = normalize_is_rig(raw_mode)
        if current_mode is not None:
            return current_mode

        mode_problem = "not set" if raw_mode is None else f"set to invalid value {raw_mode!r}"
        self._run_mode_script(
            PORTABLE_MODE_VALUE,
            missing_message=(
                f"{IS_RIG_ENV_VAR} is {mode_problem}, and {SWITCH_TO_PORTABLE_SCRIPT} does not exist."
            ),
            failure_message=(
                f"Could not initialize {IS_RIG_ENV_VAR} from {mode_problem} with {SWITCH_TO_PORTABLE_SCRIPT}."
            ),
        )
        return normalize_is_rig(os.environ.get(IS_RIG_ENV_VAR)) or PORTABLE_MODE_VALUE

    def _run_mode_script(
        self,
        target_mode: str,
        *,
        missing_message: Optional[str] = None,
        failure_message: Optional[str] = None,
    ) -> bool:
        script_path = mode_script_for_target_mode(target_mode)
        if not script_path.exists():
            self.status_var.set("Mode switch unavailable")
            messagebox.showwarning(
                "Mode Switch Warning",
                missing_message or f"Script does not exist: {script_path}",
            )
            return False

        try:
            subprocess.run(
                mode_command_for_target_mode(target_mode),
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or str(exc)).strip()
            self.status_var.set("Mode switch failed")
            messagebox.showwarning(
                "Mode Switch Warning",
                f"{failure_message or 'Mode switch script failed.'}\n\n{detail}",
            )
            return False
        except Exception as exc:
            self.status_var.set("Mode switch failed")
            messagebox.showwarning(
                "Mode Switch Warning",
                f"{failure_message or 'Mode switch script failed.'}\n\n{exc}",
            )
            return False

        os.environ[IS_RIG_ENV_VAR] = target_mode
        self.is_rig = target_mode
        self.status_var.set(f"{IS_RIG_ENV_VAR}={target_mode}")
        return True

    def _switch_rig_mode(self) -> None:
        if self.task_active or getattr(self, "cleanup_active", False):
            self.status_var.set("Cannot switch modes while a task is running")
            return

        target_mode = target_mode_for_current_mode(self.is_rig)
        if self._run_mode_script(target_mode):
            self._render_root_menu()

    def _build_ui(self) -> None:
        self.root.title("Experiment Manager")
        try:
            set_tk_window_fullscreen(self.root, self.screen_info)
        except Exception as exc:
            print(f"Launcher fullscreen unavailable; using windowed menu: {exc}", file=sys.stderr)

        self.root.configure(bg="#e9ecef")
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        header = tk.Label(
            self.root,
            textvariable=self.page_title_var,
            font=("Helvetica", 24, "bold"),
            bg="#e9ecef",
            anchor="w",
            padx=24,
            pady=16,
        )
        header.grid(row=0, column=0, sticky="ew")

        self.button_frame = ScrollableButtonFrame(self.root, bg="#e9ecef")
        self.button_frame.grid(row=1, column=0, sticky="nsew", padx=18, pady=(0, 12))
        self.button_frame.inner.configure(bg="#e9ecef")
        self.button_container = self.button_frame.inner
        self._bind_menu_keys(self.root)

        self._render_root_menu()

        footer = tk.Label(
            self.root,
            textvariable=self.status_var,
            font=("Helvetica", 16),
            bg="#e9ecef",
            anchor="w",
            padx=24,
            pady=12,
            wraplength=max(200, self.screen_info.width - 48),
            justify="left",
        )
        footer.grid(row=2, column=0, sticky="ew")

    def _button_kwargs(self) -> Dict[str, Any]:
        return {
            "font": ("Helvetica", 22, "bold"),
            "height": 3,
            "padx": 16,
            "pady": 12,
            "wraplength": 900,
            "bg": BUTTON_BG,
            "activebackground": BUTTON_ACTIVE_BG,
            "relief": "raised",
            "overrelief": "raised",
            "bd": 2,
        }

    def _clear_buttons(self) -> None:
        self.button_frame.reset_scroll()
        for child in self.button_container.winfo_children():
            child.destroy()

    def _place_button(self, button: tk.Button, row_idx: int) -> None:
        self.button_frame.register_button(button)
        # Widget bindings run before Tk's platform-specific Button bindings,
        # so Return invokes the command exactly once on every platform.
        self._bind_menu_keys(button)
        button.grid(row=row_idx, column=0, sticky="ew", pady=10, padx=10)
        self.button_container.grid_columnconfigure(0, weight=1)

    def _bind_menu_keys(self, widget: tk.Misc) -> None:
        for sequence in MENU_KEYS:
            widget.bind(sequence, self._on_menu_key, add="+")

    def _on_menu_key(self, event: tk.Event) -> str:
        if self.task_active or self.cleanup_active or self.root.grab_current() is not None:
            return "break"
        panel = getattr(self, "debug_panel", None)
        frame = panel.scroller if panel is not None else self.button_frame
        if event.keysym in {"Up", "Down"}:
            frame.move_selection(-1 if event.keysym == "Up" else 1)
        else:
            frame.invoke_selection()
        return "break"

    def _render_root_menu(self) -> None:
        self._clear_buttons()
        self.page_stack = []
        self.page_title_var.set("Experiment Manager")
        self.status_var.set("Choose an action")

        self._create_start_experiment_button(0)
        self._create_debug_button(1)
        self._create_diagnostic_button(2)
        self._create_shell_button(3)
        self._create_rig_mode_button(4)
        self._create_desktop_button(5)
        self._create_shutdown_button(6)

    def _create_debug_button(self, row_idx: int) -> None:
        button = tk.Button(
            self.button_container, text="Debug Mode",
            command=self._open_debug_mode, **self._button_kwargs(),
        )
        self._place_button(button, row_idx)

    def _create_start_experiment_button(self, row_idx: int) -> None:
        button = tk.Button(
            self.button_container,
            text="Start Experiment",
            command=self._render_subject_selection,
            **self._button_kwargs(),
        )
        self._place_button(button, row_idx)

    def _create_diagnostic_button(self, row_idx: int) -> None:
        button = tk.Button(
            self.button_container,
            text="Run System Diagnostic",
            command=self._run_system_diagnostic,
            **self._button_kwargs(),
        )
        self._place_button(button, row_idx)

    def _create_shell_button(self, row_idx: int) -> None:
        button = tk.Button(
            self.button_container,
            text="Shell",
            command=self._launch_shell,
            **self._button_kwargs(),
        )
        self._place_button(button, row_idx)

    def _launch_shell(self) -> None:
        """Open an LXTerminal on the experimenter display in the task venv."""
        if self.task_active or getattr(self, "cleanup_active", False):
            self.status_var.set("Cannot open shell during another operation")
            return

        try:
            if getattr(self, "environment_cfg", None):
                self.working_dir = _get_working_directory(self.environment_cfg, self.config_dir)
            python_path = Path(self.python_cmd).expanduser()
            if not python_path.is_absolute():
                python_path = (self.working_dir / python_path).resolve()
            venv_bin = python_path.parent
            venv_dir = venv_bin.parent
            if venv_bin.name != "bin":
                raise ValueError(
                    "environment.python must point to a virtual-environment "
                    "interpreter inside a bin directory"
                )

            env = os.environ.copy()
            env["VIRTUAL_ENV"] = str(venv_dir)
            env["PATH"] = os.pathsep.join(
                part
                for part in (str(venv_bin), env.get("PATH", ""))
                if part
            )
            env.pop("PYTHONHOME", None)

            # LXTerminal accepts standard X geometry offsets even though its
            # short help describes only the columns/rows portion.  The
            # experimenter screen is the secondary screen resolved for this
            # interface, so an inset from its origin keeps the new window on it.
            x = int(self.screen_info.x) + 24
            y = int(self.screen_info.y) + 24
            x_offset = f"+{x}" if x >= 0 else str(x)
            y_offset = f"+{y}" if y >= 0 else str(y)
            geometry = f"80x24{x_offset}{y_offset}"
            command = [
                "lxterminal",
                "--no-remote",
                "--title=neuro_tasks shell",
                f"--geometry={geometry}",
                f"--working-directory={self.working_dir}",
            ]
            subprocess.Popen(command, cwd=self.working_dir, env=env)
        except Exception as exc:
            print(f"Could not launch shell: {exc}", file=sys.stderr)
            self.status_var.set("Shell launch failed")
            return

        self.status_var.set("Shell opened on secondary monitor")

    def _hide_interface_for_process(self) -> None:
        self.root.withdraw()
        self.root.update_idletasks()
        if self.idle_guard is not None:
            try:
                self.idle_guard.prepare_task_launch()
            except Exception:
                # Do not leave the manager inaccessible when the focus barrier
                # rejects a launch before a child process exists.
                self.idle_guard.restore_interface_focus()
                raise

    def _restore_interface_after_process(self) -> None:
        if self.idle_guard is not None:
            self.idle_guard.enter_idle()
            return
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()
        self.root.update_idletasks()

    def _run_system_diagnostic(self) -> None:
        if self.task_active or getattr(self, "cleanup_active", False):
            self.status_var.set("Cannot run diagnostic during another operation")
            return

        if not self._prepare_experiment_environment():
            return

        diagnostic_path = self.working_dir / "task" / "system_diagnostic.py"
        if not diagnostic_path.is_file():
            self.status_var.set("Diagnostic unavailable")
            messagebox.showerror(
                "System Diagnostic",
                f"Diagnostic script not found: {diagnostic_path}",
            )
            return

        self.task_active = True
        self.status_var.set("Running system diagnostic on the main monitor...")
        result: Dict[str, Any]
        try:
            self._hide_interface_for_process()
            with tempfile.TemporaryDirectory(prefix="neuro_tasks_diagnostic_") as temp_dir:
                temp_path = Path(temp_dir)
                result_path = temp_path / "result.json"
                ready_path = temp_path / ".task_window_ready"
                release_path = temp_path / ".task_window_released"
                cmd = [
                    self.python_cmd,
                    str(diagnostic_path),
                    "--config",
                    str(self.config_path),
                    "--result",
                    str(result_path),
                ]
                env = os.environ.copy()
                if self.idle_guard is not None:
                    env[TASK_WINDOW_READY_ENV] = str(ready_path)
                    env[TASK_WINDOW_RELEASE_ENV] = str(release_path)

                process = subprocess.Popen(cmd, cwd=self.working_dir, env=env)
                try:
                    returncode = wait_for_task_process(
                        process,
                        ready_path=(
                            ready_path if self.idle_guard is not None else None
                        ),
                        release_path=(
                            release_path if self.idle_guard is not None else None
                        ),
                        on_window_ready=(
                            self.idle_guard.task_window_ready
                            if self.idle_guard is not None
                            else None
                        ),
                    )
                except BaseException:
                    stop_task_process(process)
                    raise
                if not result_path.is_file():
                    raise RuntimeError(
                        f"Diagnostic exited with status {returncode} without producing a result"
                    )
                loaded_result = json.loads(result_path.read_text(encoding="utf-8"))
                if not isinstance(loaded_result, dict):
                    raise ValueError("Diagnostic result must contain a JSON object")
                result = loaded_result
        except Exception as exc:
            result = {
                "success": False,
                "refresh_rate_hz": None,
                "checks": [
                    {
                        "name": "Diagnostic runner",
                        "status": "fail",
                        "detail": "The system diagnostic could not be launched or read",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                ],
            }
        finally:
            self.task_active = False
            self._restore_interface_after_process()

        refresh_rate = result.get("refresh_rate_hz")
        try:
            refresh_status = (
                f"{float(refresh_rate):.3f} Hz"
                if refresh_rate is not None
                else "refresh unavailable"
            )
        except (TypeError, ValueError):
            refresh_status = "refresh unavailable"
        report = format_diagnostic_report(result)
        if bool(result.get("success", False)):
            self.status_var.set(f"Diagnostic passed — {refresh_status}")
            messagebox.showinfo("System Diagnostic", report)
        else:
            self.status_var.set(f"Diagnostic found errors — {refresh_status}")
            messagebox.showerror("System Diagnostic", report)

    def _render_subject_selection(self) -> None:
        if getattr(self, "cleanup_active", False):
            return
        if not self._prepare_experiment_environment():
            return
        self._clear_buttons()
        self.page_title_var.set("Select Subject")
        self.status_var.set("Choose the subject to start a new experiment")
        for row_idx, (subject_name, subject_code) in enumerate(self.subjects_cfg.items()):
            button = tk.Button(
                self.button_container,
                text=str(subject_name),
                command=lambda n=str(subject_name), c=str(subject_code): self._select_subject(n, c),
                **self._button_kwargs(),
            )
            self._place_button(button, row_idx)
        self._create_root_menu_button(len(self.subjects_cfg))

    def _select_subject(self, subject_name: str, subject_code: str) -> None:
        if self.experiment is not None or getattr(self, "cleanup_active", False):
            return
        associated_external_data = False
        # The config enables the choice; only this experiment's Yes answer
        # enables the recording and end-of-experiment confirmations.
        if self.cfg.get("external_aquisition", False):
            associated_external_data = choose_dialog(
                self.root, "External Acquisition",
                "Does this experiment need external data acquisition?",
                [("Yes", True), ("No", False)], cancel_value=None,
            )
            if associated_external_data is None:
                self.status_var.set("Experiment start cancelled")
                return
        quiet_mode = getattr(self, "quiet_mode", None)
        try:
            if quiet_mode is not None:
                quiet_mode.enter()
            self.experiment = ExperimentManager(
                working_dir=self.working_dir,
                launch_config_path=self.config_path,
                launch_config=self.cfg,
                subject_name=subject_name,
                subject_code=subject_code,
                associated_external_data=associated_external_data,
            )
        except Exception as exc:
            if quiet_mode is not None:
                try:
                    quiet_mode.exit()
                except Exception:
                    pass
            messagebox.showerror("Experiment Error", str(exc))
            self.status_var.set("Could not start experiment")
            return
        self.page_stack = [("Tasks", self.tasks_cfg)]
        self.status_var.set(
            f"Subject: {subject_name} — {self.experiment.experiment_dir.name}"
        )
        self._render_current_page()

    def _render_current_page(self) -> None:
        self._clear_buttons()

        page_name, page_cfg = self._current_page()
        self.page_title_var.set(self._current_page_label())

        row_idx = 0
        for task_name, task_cfg in page_cfg.items():
            self._create_task_button(row_idx, task_name, task_cfg)
            row_idx += 1

        if len(self.page_stack) == 1:
            self._create_shell_button(row_idx)
            self._create_end_experiment_button(row_idx + 1)
        else:
            self._create_back_button(row_idx)

    def _create_task_button(self, row_idx: int, task_name: str, task_cfg: Any) -> None:
        if not isinstance(task_cfg, dict):
            raise ValueError(f"Task '{task_name}' must be a JSON object")

        if self._is_launchable_task(task_cfg):
            command = lambda n=task_name, c=task_cfg: self._run_task(n, c)
        else:
            command = lambda n=task_name, c=task_cfg: self._enter_page(n, c)

        button = tk.Button(
            self.button_container,
            text=task_name,
            command=command,
            **self._button_kwargs(),
        )
        self._place_button(button, row_idx)

    def _create_rig_mode_button(self, row_idx: int) -> None:
        button = tk.Button(
            self.button_container,
            text=mode_button_label(self.is_rig),
            command=self._switch_rig_mode,
            **self._button_kwargs(),
        )
        self._place_button(button, row_idx)

    def _create_desktop_button(self, row_idx: int) -> None:
        button = tk.Button(
            self.button_container,
            text="Desktop",
            command=self._exit_to_desktop,
            **self._button_kwargs(),
        )
        self._place_button(button, row_idx)

    def _exit_to_desktop(self) -> None:
        if getattr(self, "debug_panel", None) is not None:
            self.debug_panel.close()
            return
        if getattr(self, "cleanup_active", False):
            return
        if self.task_active:
            self.status_var.set("Cannot exit to desktop while a task is running")
            return
        quiet_mode = getattr(self, "quiet_mode", None)
        try:
            if quiet_mode is not None:
                quiet_mode.exit()
        except Exception as exc:
            self.status_var.set("Could not restore quiet mode")
            messagebox.showerror("Desktop Error", str(exc))
            return
        try:
            if self.idle_guard is not None:
                self.idle_guard.release_for_desktop()
        except Exception as exc:
            self.status_var.set("Could not restore main touchscreen")
            messagebox.showerror("Desktop Error", str(exc))
            return
        if getattr(self, "experiment", None) is not None:
            self.experiment.finish()
        self.root.destroy()

    def _create_shutdown_button(self, row_idx: int) -> None:
        button_kwargs = self._button_kwargs()
        button_kwargs.update(
            {
                "bg": SHUTDOWN_BUTTON_BG,
                "fg": "white",
                "activebackground": SHUTDOWN_BUTTON_ACTIVE_BG,
                "activeforeground": "white",
            }
        )
        button = tk.Button(
            self.button_container,
            text="Shutdown",
            command=self._shutdown_system,
            **button_kwargs,
        )
        self._place_button(button, row_idx)

    def _create_back_button(self, row_idx: int) -> None:
        button = tk.Button(
            self.button_container,
            text="Back",
            command=self._go_back,
            **self._button_kwargs(),
        )
        self._place_button(button, row_idx)

    def _create_root_menu_button(self, row_idx: int) -> None:
        button = tk.Button(
            self.button_container,
            text="Back",
            command=self._render_root_menu,
            **self._button_kwargs(),
        )
        self._place_button(button, row_idx)

    def _create_end_experiment_button(self, row_idx: int) -> None:
        button = tk.Button(
            self.button_container,
            text="End Experiment",
            command=self._end_experiment,
            **self._button_kwargs(),
        )
        self._place_button(button, row_idx)

    def _end_experiment(self) -> None:
        if self.task_active or getattr(self, "cleanup_active", False):
            self.status_var.set("Cannot end experiment while a task is running")
            return
        if (self.experiment is not None
                and self.experiment.state.get("associated_external_data", False) is True):
            confirmed = choose_dialog(
                self.root, "External Acquisition",
                "Please ensure external acquisition system is stopped, the data is saved, "
                "and uploaded with the following name:\n\n"
                f"{self.experiment.external_data_name}",
                [("Confirm", True), ("Cancel", False)], cancel_value=False,
            )
            if confirmed is not True:
                self.status_var.set("End experiment cancelled")
                return
        quiet_mode = getattr(self, "quiet_mode", None)
        try:
            if quiet_mode is not None:
                quiet_mode.exit()
        except Exception as exc:
            messagebox.showerror("Experiment Cleanup Error", str(exc))
            self.status_var.set("Could not restore quiet mode")
            return
        if self.experiment is not None:
            self.experiment.finish()
        self.experiment = None
        self.cleanup()
        self._render_root_menu()
        report = getattr(self, "cleanup_report", None)
        if report is not None:
            self.status_var.set(report.summary)
            if not report.code_ok or report.data_result is not CleanupResult.SUCCESS:
                messagebox.showwarning("Experiment Cleanup", report.details, parent=self.root)

    def _shutdown_command(self) -> list[str]:
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            return ["shutdown", "-h", "now"]
        return ["sudo", "-n", "shutdown", "-h", "now"]

    def _ask_retry_data_network(self) -> Optional[bool]:
        """Report each cleanup outcome; closing this dialog cancels shutdown."""
        report = getattr(self, "cleanup_report", None)
        detail = report.details if report is not None else "Cleanup did not complete."
        log_note = (
            "Details saved to logs/interface_sync.log" if getattr(self, "_sync_log_saved", False)
            else "Could not save diagnostics to logs/interface_sync.log; see the details above."
        )
        return choose_dialog(
            self.root, "Shutdown Cleanup", detail + f"\n\n{log_note}",
            [("Retry", True), ("Shut down anyway", False), ("Cancel shutdown", None)],
            cancel_value=None,
        )

    def _shutdown_system(self) -> None:
        if self.task_active or getattr(self, "cleanup_active", False):
            self.status_var.set("Cannot shut down while a task is running")
            return

        try:
            while True:
                self.status_var.set("Cleaning up before shutdown...")
                self.root.update_idletasks()
                cleanup_result = self.cleanup()
                if cleanup_result is CleanupResult.SUCCESS:
                    break
                if cleanup_result is CleanupResult.CANCELLED:
                    self.status_var.set("Shutdown cancelled")
                    return

                report = getattr(self, "cleanup_report", None)
                self.status_var.set(report.summary if report is not None else "Cleanup did not complete")
                retry = self._ask_retry_data_network()
                if retry is None:
                    self.status_var.set("Shutdown cancelled")
                    return
                if not retry:
                    break

            self.cleanup_active = True
            future = request_eye_tracker_shutdown(self.cfg)
        except Exception as exc:
            self.cleanup_active = False
            self.status_var.set("Shutdown failed")
            messagebox.showerror("Shutdown Error", str(exc))
            return
        self._finish_shutdown(future)

    def _finish_shutdown(self, tracker_future) -> None:
        if tracker_future is not None:
            if not tracker_future.done():
                self.status_var.set("Waiting for eye tracker shutdown acknowledgement...")
                self.root.after(100, lambda: self._finish_shutdown(tracker_future))
                return
            try:
                tracker_future.result()
            except Exception as exc:
                show_eye_tracker_warning(
                    f"Eye tracker shutdown failed: {exc}. Local shutdown will continue."
                )
        try:
            subprocess.run(
                self._shutdown_command(),
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            self.cleanup_active = False
            detail = (exc.stderr or exc.stdout or str(exc)).strip()
            self.status_var.set("Shutdown failed")
            messagebox.showerror("Shutdown Error", detail)
            return
        except Exception as exc:
            self.cleanup_active = False
            self.status_var.set("Shutdown failed")
            messagebox.showerror("Shutdown Error", str(exc))
            return

        self.status_var.set("Shutdown requested")
        self.root.after(1000, self.root.destroy)

    def _run_block(self, block: PreparedBlock) -> subprocess.CompletedProcess:
        if self.experiment is None:
            raise RuntimeError("Select a subject before launching a task")
        cmd = [self.python_cmd, str(block.launch_path), "--config", str(block.config_path)]
        ready_path = block.output_dir / ".task_window_ready"
        release_path = block.output_dir / ".task_window_released"
        process_log_path = block.output_dir / TASK_PROCESS_LOG_FILENAME
        from bin.block_sync import VIDEO_PATH_ENV
        process: Optional[subprocess.Popen] = None
        recording = None
        returncode = None
        task_status = "failed"
        try:
            self.status_var.set(f"Running block {block.block_num}: {block.block_name}")
            ready_path.unlink(missing_ok=True)
            release_path.unlink(missing_ok=True)
            env = self.experiment.subprocess_environment(block)
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONFAULTHANDLER"] = "1"
            env.pop(VIDEO_PATH_ENV, None)
            if self.idle_guard is not None:
                env[TASK_WINDOW_READY_ENV] = str(ready_path)
                env[TASK_WINDOW_RELEASE_ENV] = str(release_path)
            sync_enabled = SyncBarConfig.from_mapping(
                json.loads(block.config_path.read_text()).get("sync_bar")
            ).enabled
            self._hide_interface_for_process()
            if getattr(self, "cfg", {}).get("record_experiment_video", False):
                video_config = self.cfg.get("video_config")
                if not isinstance(video_config, str) or not video_config.strip():
                    raise ValueError(
                        "video_config must be a path when record_experiment_video is true"
                    )
                try:
                    recording = record_video(
                        block.output_dir / "camera.h264",
                        config_path=_resolve_candidate(
                            video_config,
                            (self.working_dir, self.config_dir),
                        ),
                    )
                    if sync_enabled:
                        recording.wait_until_ready()
                        env[VIDEO_PATH_ENV] = str(block.output_dir / "camera.h264")
                except RecordingError as exc:
                    if sync_enabled:
                        raise
                    print(
                        f"Video recording warning for block {block.block_num}: {exc}",
                        file=sys.stderr,
                    )
            # Write directly to disk: a pipe can fill during a long block,
            # and captured output must not accumulate in launcher memory.
            with process_log_path.open("ab") as process_log:
                process = subprocess.Popen(
                    cmd,
                    cwd=self.working_dir,
                    env=env,
                    stdout=process_log,
                    stderr=subprocess.STDOUT,
                )
            try:
                returncode = wait_for_task_process(
                    process,
                    ready_path=ready_path if self.idle_guard is not None else None,
                    release_path=(
                        release_path if self.idle_guard is not None else None
                    ),
                    on_window_ready=(
                        self.idle_guard.task_window_ready
                        if self.idle_guard is not None
                        else None
                    ),
                )
            except BaseException:
                stop_task_process(process)
                returncode = process.returncode
                raise
            _print_failed_task_output(process_log_path, returncode)
            incomplete = incomplete_sync_packet(block.output_dir)
            if incomplete:
                raise RuntimeError(
                    f"Block sync {incomplete} did not complete; the block sequence was stopped "
                    f"(task exit {returncode}). See {process_log_path}"
                )
            if returncode == 0:
                task_status = "completed"
            elif returncode == USER_EXIT_CODE:
                task_status = "stopped"
            return subprocess.CompletedProcess(cmd, returncode)
        finally:
            try:
                if recording is not None:
                    try:
                        recording.stop()
                    except RecordingError as exc:
                        print(
                            f"Video recording warning for block {block.block_num}: {exc}",
                            file=sys.stderr,
                        )
            finally:
                try:
                    self._restore_interface_after_process()
                finally:
                    try:
                        ready_path.unlink(missing_ok=True)
                    finally:
                        try:
                            release_path.unlink(missing_ok=True)
                        finally:
                            self.experiment.finish_block(block, task_status=task_status, task_exit_code=returncode)

    def _confirm_external_recording_start(self) -> bool:
        """Gate the first block on confirmation that external recording is running."""
        experiment = self.experiment
        if experiment is None:
            raise RuntimeError("Select a subject before launching a task")
        if not experiment.blocks and experiment.state.get("associated_external_data", False):
            return choose_dialog(
                self.root, "Confirm External Recording",
                "Please confirm external acquisition system is recording to directory named:\n\n"
                f"{experiment.external_data_name} !",
                [("Confirm", True), ("Cancel", False)], cancel_value=False,
            ) is True
        return True

    def _run_task(self, task_name: str, task_cfg: Dict[str, Any]) -> None:
        if self.task_active or getattr(self, "cleanup_active", False):
            return
        if self.experiment is None:
            messagebox.showerror("Launch Error", "Select a subject before launching a task")
            return

        self.task_active = True
        blocks_run = 0
        try:
            for launch_value, config_value in task_run_sequence(task_name, task_cfg):
                if not self._confirm_external_recording_start():
                    self.status_var.set(f"Launch cancelled: {task_name}")
                    return
                block = self.experiment.prepare_block(
                    task_name=task_name,
                    launch_value=launch_value,
                    config_value=config_value,
                )
                result = self._run_block(block)
                blocks_run += 1
                if result.returncode == USER_EXIT_CODE:
                    self.status_var.set(
                        f"Stopped: {task_name} after {blocks_run} block(s)"
                    )
                    break
                if result.returncode != 0:
                    self.status_var.set(
                        f"Failed: {block.block_name} (exit {result.returncode})"
                    )
                    messagebox.showwarning(
                        "Task Finished",
                        f"Block '{block.block_name}' exited with status {result.returncode}; its loop was stopped.\n\n"
                        f"Task output and traceback: {block.output_dir / TASK_PROCESS_LOG_FILENAME}",
                    )
                    break
            else:
                self.status_var.set(f"Finished: {task_name} ({blocks_run} block(s))")
        except Exception as exc:
            messagebox.showerror("Launch Error", str(exc))
            self.status_var.set(f"Launch failed: {task_name}")
        finally:
            self.task_active = False


def main() -> None:
    args = parse_args()
    config_path = None
    config_error = ""
    try:
        if not args.config:
            raise ValueError("No launcher config supplied; Debug Mode can run without one")
        config_path = Path(args.config).expanduser().resolve()
        cfg = load_launcher_config(config_path, validate_experiment=False)
    except Exception as exc:
        cfg = {}
        config_error = str(exc)
        print(f"Launcher config unavailable; Debug Mode remains available: {exc}", file=sys.stderr)

    root = tk.Tk()
    app = None
    try:
        screen_info = resolve_launcher_screen(root, cfg, experimenter_selector=args.experimenter_screen)
        app = TouchInterfaceApp(
            root,
            config_path,
            cfg,
            screen_info=screen_info,
            main_selector=args.main_screen,
            experimenter_selector=args.experimenter_screen,
            config_error=config_error,
        )
        if args.debug_mode:
            app._open_debug_mode()
        root.mainloop()
    finally:
        if app is not None and app.debug_panel is not None:
            app.debug_panel.controller.stop_all()
            app.debug_panel.controller.close()
            deadline = time.monotonic() + 8.0
            while app.debug_panel.controller.busy and time.monotonic() < deadline:
                time.sleep(0.01)
            if app.debug_panel.controller.busy or app.debug_panel.controller.uncleared:
                print("Debug Mode: could not confirm all outputs OFF", file=sys.stderr)
        if app is not None and app.experiment is not None:
            app.experiment.finish()
        if app is not None and app.quiet_mode is not None:
            try:
                app.quiet_mode.exit()
            except Exception as exc:
                print(f"Could not restore quiet-mode services: {exc}", file=sys.stderr)
        if app is not None and app.idle_guard is not None:
            try:
                app.idle_guard.release_for_desktop()
            except Exception as exc:
                print(f"Could not restore main touchscreen: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
