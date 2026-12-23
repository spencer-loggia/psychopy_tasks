from __future__ import annotations

import atexit
import csv
import datetime as dt
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Iterable, Mapping, Optional

from .task_clock import TaskClock
from .run_identity import prepare_block_identity
from .block_sync import EXPERIMENT_NUMBER_ENV, BLOCK_NUMBER_ENV
from .network_events import NetworkEventsConfig, NetworkEventSender


EVENT_LOG_FILENAME = "event_log.tsv"
MESSAGE_LOG_FILENAME = "message_log.tsv"
BEHAVIOR_LOG_FILENAME = "behavior_log.tsv"
EVENT_CODE_LIBRARY_FILENAME = "event_code_library.json"
CALIBRATION_FILENAME = "calibration.json"
EVENT_NAME_LIBRARY_FILENAME = "event_name_library.json"
EXACT_SESSION_DIR_ENV = "NEURO_TASK_SESSION_DIR"
EVENT_LIBRARY_ENV = "NEURO_EVENT_NAME_LIBRARY"
ALLOWED_EVENT_TYPES = frozenset({"frame_flip", "interaction", "signal", "lifecycle"})
ALLOWED_MESSAGE_LEVELS = frozenset({"INFO", "WARN", "ERROR"})
EVENT_FIELDS = (
    "trial_num", "requested_task_time_ns", "task_time_ns", "event", "event_code",
    "event_type", "requested_duration", "sync_transition_num", "sync_phase",
)


def option_position_columns(index: int) -> tuple[str, str]:
    """Behavior columns for one zero-based option's participant-pixel center."""
    return (f"option_{index}_x", f"option_{index}_y")


def option_position_values(positions: Iterable[Iterable[float]]) -> dict[str, str]:
    """Serialize final participant-pixel centers without a coordinate transform."""
    return {
        name: f"{float(value):.9f}"
        for index, position in enumerate(positions)
        for name, value in zip(option_position_columns(index), position)
    }


@dataclass(frozen=True)
class EventDefinition:
    code: int
    description: str
    default_type: str


@dataclass(frozen=True)
class EventPatternDefinition:
    event_name_regex: re.Pattern[str]
    code_base: int
    code_group: str
    description_template: str
    default_type: str

    def resolve(self, event_name: str, event_type: str) -> Optional[EventDefinition]:
        normalized_type = _normalize_event_type(event_type)
        if normalized_type != self.default_type:
            return None
        match = self.event_name_regex.fullmatch(event_name)
        if match is None:
            return None
        group_value = match.group(self.code_group)
        code = int(self.code_base) + int(group_value)
        return EventDefinition(
            code=code,
            description=self.description_template.format(**match.groupdict()),
            default_type=self.default_type,
        )


def sanitize_filename_component(value: str) -> str:
    text = str(value).strip()
    if not text:
        return "unnamed"
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("._-") or "unnamed"


def _uniquify_dir(path: Path) -> Path:
    if not path.exists():
        return path
    idx = 1
    while True:
        candidate = path.parent / f"{path.name}_{idx}"
        if not candidate.exists():
            return candidate
        idx += 1


def _normalize_event_type(event_type: str) -> str:
    normalized = str(event_type).strip()
    if normalized not in ALLOWED_EVENT_TYPES:
        raise ValueError(
            f"Invalid event_type '{event_type}'. Expected one of {sorted(ALLOWED_EVENT_TYPES)}."
        )
    return normalized


def _normalize_message_level(level: str) -> str:
    normalized = str(level).strip().upper()
    if normalized not in ALLOWED_MESSAGE_LEVELS:
        raise ValueError(
            f"Invalid message level '{level}'. Expected one of {sorted(ALLOWED_MESSAGE_LEVELS)}."
        )
    return normalized


def default_event_name_library_path() -> Path:
    configured_path = os.environ.get(EVENT_LIBRARY_ENV)
    if configured_path:
        return Path(configured_path).expanduser().resolve()
    return Path(__file__).resolve().parents[1] / EVENT_NAME_LIBRARY_FILENAME


def _load_event_name_library_payload(library_path: Optional[str | Path] = None) -> dict[str, Any]:
    path = Path(library_path) if library_path is not None else default_event_name_library_path()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a top-level JSON object.")
    return payload


def load_task_event_definitions(
    task_name: Optional[str] = None,
    *,
    library_path: Optional[str | Path] = None,
) -> tuple[dict[str, EventDefinition], list[EventPatternDefinition]]:
    payload = _load_event_name_library_payload(library_path=library_path)
    events_section = payload.get("events")
    task_event_sets = payload.get("task_event_sets")
    template_section = payload.get("event_templates", {})

    if not isinstance(events_section, dict):
        raise ValueError("event_name_library.json must contain an 'events' object.")
    if task_name is not None and not isinstance(task_event_sets, dict):
        raise ValueError("event_name_library.json must contain a 'task_event_sets' object.")

    if task_name is None:
        selected_event_names = sorted(events_section)
        selected_template_payloads = list(template_section.values()) if isinstance(template_section, dict) else []
    else:
        if task_name not in task_event_sets:
            raise KeyError(f"Task '{task_name}' is not defined in {EVENT_NAME_LIBRARY_FILENAME}.")
        selected_event_names = list(task_event_sets[task_name])
        if not isinstance(selected_event_names, list):
            raise ValueError(f"task_event_sets['{task_name}'] must be a list of event names.")
        if not isinstance(template_section, dict):
            raise ValueError("event_name_library.json 'event_templates' must be an object when provided.")
        selected_template_payloads = [
            template_payload
            for template_payload in template_section.values()
            if task_name in tuple(template_payload.get("task_names", []))
        ]

    definitions: dict[str, EventDefinition] = {}
    for event_name in selected_event_names:
        event_payload = events_section.get(event_name)
        if not isinstance(event_payload, dict):
            raise KeyError(
                f"Event '{event_name}' referenced by task '{task_name}' is missing from {EVENT_NAME_LIBRARY_FILENAME}."
            )
        definitions[event_name] = EventDefinition(
            code=int(event_payload["code"]),
            description=str(event_payload["description"]),
            default_type=_normalize_event_type(event_payload["event_type"]),
        )

    patterns: list[EventPatternDefinition] = []
    for template_payload in selected_template_payloads:
        patterns.append(
            EventPatternDefinition(
                event_name_regex=re.compile(str(template_payload["event_name_regex"])),
                code_base=int(template_payload["code_base"]),
                code_group=str(template_payload["code_group"]),
                description_template=str(template_payload["description_template"]),
                default_type=_normalize_event_type(template_payload["event_type"]),
            )
        )
    return definitions, patterns


def build_session_dirname(
    task_name: str,
    config_name: str,
    when: Optional[dt.datetime] = None,
) -> str:
    timestamp = when or dt.datetime.now()
    safe_task = sanitize_filename_component(task_name)
    safe_config = sanitize_filename_component(config_name)
    return f"L_{timestamp:%Y%m%d%H%M%S}_{safe_task}_{safe_config}"


def build_session_output_dir(
    output_root: str | Path,
    task_name: str,
    config_name: str,
    when: Optional[dt.datetime] = None,
) -> Path:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    session_dir = root / build_session_dirname(task_name, config_name, when=when)
    session_dir = _uniquify_dir(session_dir)
    session_dir.mkdir(parents=True, exist_ok=False)
    return session_dir


# Kept as an import alias for existing callers; there is no block-local clock.
SessionClock = TaskClock


class EventCodeLibrary:
    def __init__(
        self,
        definitions: Optional[Mapping[str, EventDefinition]] = None,
        event_patterns: Optional[Iterable[EventPatternDefinition]] = None,
    ):
        self._definitions: dict[str, EventDefinition] = {}
        self._used_event_names: set[str] = set()
        self._event_name_by_code: dict[int, str] = {}
        self._patterns = list(event_patterns or [])

        for event_name, definition in dict(definitions or {}).items():
            self._register_definition(event_name, definition)

    def _register_definition(self, event_name: str, definition: EventDefinition) -> EventDefinition:
        normalized_event = str(event_name).strip()
        if not normalized_event:
            raise ValueError("Event name must be a non-empty string.")

        normalized_definition = EventDefinition(
            code=int(definition.code),
            description=str(definition.description),
            default_type=_normalize_event_type(definition.default_type),
        )
        existing_name = self._event_name_by_code.get(normalized_definition.code)
        if existing_name is not None and existing_name != normalized_event:
            raise ValueError(
                f"Duplicate event code {normalized_definition.code} for events '{existing_name}' and '{normalized_event}'."
            )
        self._definitions[normalized_event] = normalized_definition
        self._event_name_by_code[normalized_definition.code] = normalized_event
        return normalized_definition

    def ensure(self, event: str, event_type: str, description: Optional[str] = None) -> EventDefinition:
        normalized_event = str(event).strip()
        if not normalized_event:
            raise ValueError("Event name must be a non-empty string.")
        normalized_type = _normalize_event_type(event_type)

        existing = self._definitions.get(normalized_event)
        if existing is None:
            for pattern_definition in self._patterns:
                existing = pattern_definition.resolve(normalized_event, normalized_type)
                if existing is not None:
                    existing = self._register_definition(normalized_event, existing)
                    break

        if existing is None:
            raise KeyError(
                f"Event '{normalized_event}' is not defined in {EVENT_NAME_LIBRARY_FILENAME}."
            )
        if existing.default_type != normalized_type:
            raise ValueError(
                f"Event '{normalized_event}' is registered as type '{existing.default_type}', not '{normalized_type}'."
            )
        if description is not None and str(description).strip() and str(description).strip() != existing.description:
            raise ValueError(
                f"Event '{normalized_event}' description does not match the shared {EVENT_NAME_LIBRARY_FILENAME} entry."
            )
        self._used_event_names.add(normalized_event)
        return existing

    def export_used(self, out_path: str | Path) -> Path:
        payload: dict[str, Any] = {}
        for event_name in sorted(self._used_event_names, key=lambda name: self._definitions[name].code):
            definition = self._definitions[event_name]
            payload[str(definition.code)] = {
                "event": event_name,
                "event_type": definition.default_type,
                "description": definition.description,
            }
        out_file = Path(out_path)
        out_file.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out_file


class EventLogger:
    def __init__(
        self,
        out_dir: str | Path,
        session_clock: SessionClock,
        event_library: EventCodeLibrary,
        filename: str = EVENT_LOG_FILENAME,
        auto_flush: bool = True,
        network_sender: Optional[NetworkEventSender] = None,
    ):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.out_dir / filename
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file, delimiter="\t")
        self.auto_flush = bool(auto_flush)
        self._pending_rows: list[list[str]] = []
        self._clock = session_clock
        self._library = event_library
        self._network_sender = network_sender
        self._sync_flips_by_time: dict[int, tuple[int, int]] = {}
        self._writer.writerow(EVENT_FIELDS)

    def task_time_ns(self, timestamp_perf_s=None, *, timestamp_perf_ns=None) -> int:
        return self._clock.task_time_ns(timestamp_perf_s, timestamp_perf_ns=timestamp_perf_ns)

    def log_event(
        self,
        *,
        trial_num: Optional[int],
        event: str,
        event_type: str,
        requested_duration: Optional[float] = None,
        timestamp_perf_s: Optional[float] = None,
        timestamp_perf_ns: Optional[int] = None,
        requested_timestamp_perf_ns: Optional[int] = None,
        requested_timestamp_perf_s: Optional[float] = None,
        description: Optional[str] = None,
        sync_transition_num: Optional[int] = None,
        sync_phase: Optional[int] = None,
    ) -> None:
        if self._file.closed:
            raise ValueError("Event log is closed")
        if (sync_transition_num is None) != (sync_phase is None):
            raise ValueError("Sync transition number and phase must be supplied together")
        if sync_transition_num is not None and (
            type(sync_transition_num) is not int or sync_transition_num < 1
            or type(sync_phase) is not int or sync_phase not in (0, 1)
        ):
            raise ValueError("Sync transition number must be positive and phase must be 0 or 1")
        if requested_duration is not None:
            requested_duration = float(requested_duration)
            if not math.isfinite(requested_duration) or requested_duration < 0:
                raise ValueError(
                    "requested_duration must be finite and non-negative when provided."
                )
        definition = self._library.ensure(event, event_type=event_type, description=description)
        timestamp_ns = self.task_time_ns(timestamp_perf_s, timestamp_perf_ns=timestamp_perf_ns)
        if definition.default_type == "frame_flip":
            if event.strip() == "sync_bar_flip" and sync_transition_num is not None and sync_phase is not None:
                self._sync_flips_by_time[timestamp_ns] = (sync_transition_num, sync_phase)
            elif sync_transition_num is None:
                # The sync presenter writes the bar row before returning from
                # the same swap. Label task rows with that exact visual time.
                sync_transition_num, sync_phase = self._sync_flips_by_time.get(timestamp_ns, (None, None))
        requested_ns = (
            None if requested_timestamp_perf_s is None and requested_timestamp_perf_ns is None
            else self.task_time_ns(requested_timestamp_perf_s, timestamp_perf_ns=requested_timestamp_perf_ns)
        )
        row = [
            "" if trial_num is None else str(int(trial_num)),
            (
                ""
                if requested_ns is None
                else str(requested_ns)
            ),
            str(timestamp_ns),
            str(event).strip(),
            str(definition.code),
            definition.default_type,
            "" if requested_duration is None else f"{float(requested_duration):.9f}",
            "" if sync_transition_num is None else str(sync_transition_num),
            "" if sync_phase is None else str(sync_phase),
        ]
        if self.auto_flush:
            self._writer.writerow(row)
            self._file.flush()
        else:
            self._pending_rows.append(row)
        if self._network_sender is not None:
            self._network_sender.submit("event_log", row, EVENT_FIELDS)

    def log_frame_flip(
        self,
        *,
        trial_num: Optional[int],
        event: str,
        timestamp_perf_s: Optional[float] = None,
        timestamp_perf_ns: Optional[int] = None,
        requested_timestamp_perf_s: Optional[float] = None,
        requested_timestamp_perf_ns: Optional[int] = None,
        requested_duration: Optional[float] = None,
        description: Optional[str] = None,
    ) -> None:
        self.log_event(
            trial_num=trial_num,
            event=event,
            event_type="frame_flip",
            requested_duration=requested_duration,
            timestamp_perf_s=timestamp_perf_s,
            timestamp_perf_ns=timestamp_perf_ns,
            requested_timestamp_perf_s=requested_timestamp_perf_s,
            requested_timestamp_perf_ns=requested_timestamp_perf_ns,
            description=description,
        )

    def log_interaction(
        self,
        *,
        trial_num: Optional[int],
        event: str,
        timestamp_perf_s: Optional[float] = None,
        timestamp_perf_ns: Optional[int] = None,
        description: Optional[str] = None,
    ) -> None:
        self.log_event(
            trial_num=trial_num,
            event=event,
            event_type="interaction",
            timestamp_perf_s=timestamp_perf_s,
            timestamp_perf_ns=timestamp_perf_ns,
            description=description,
        )

    def log_signal(
        self,
        *,
        trial_num: Optional[int],
        event: str,
        timestamp_perf_s: Optional[float] = None,
        timestamp_perf_ns: Optional[int] = None,
        requested_timestamp_perf_s: Optional[float] = None,
        requested_timestamp_perf_ns: Optional[int] = None,
        requested_duration: Optional[float] = None,
        description: Optional[str] = None,
    ) -> None:
        self.log_event(
            trial_num=trial_num,
            event=event,
            event_type="signal",
            requested_duration=requested_duration,
            timestamp_perf_s=timestamp_perf_s,
            timestamp_perf_ns=timestamp_perf_ns,
            requested_timestamp_perf_s=requested_timestamp_perf_s,
            requested_timestamp_perf_ns=requested_timestamp_perf_ns,
            description=description,
        )

    def flush(self) -> None:
        if self._pending_rows:
            self._writer.writerows(self._pending_rows)
            self._pending_rows.clear()
        self._file.flush()

    def close(self) -> None:
        self.flush()
        self._file.close()


class MessageLogger:
    def __init__(
        self,
        out_dir: str | Path,
        session_clock: SessionClock,
        filename: str = MESSAGE_LOG_FILENAME,
        auto_flush: bool = True,
    ):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.out_dir / filename
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file, delimiter="\t")
        self.auto_flush = bool(auto_flush)
        self._pending_rows: list[list[str]] = []
        self._clock = session_clock
        self._writer.writerow(["task_time_ns", "level", "message"])

    def log(self, level: str, message: str, *, timestamp_perf_s=None, timestamp_perf_ns=None) -> None:
        normalized_level = _normalize_message_level(level)
        timestr = str(self._clock.task_time_ns(timestamp_perf_s, timestamp_perf_ns=timestamp_perf_ns))
        row = [timestr, normalized_level, str(message)]
        if self.auto_flush:
            self._writer.writerow(row)
            self._file.flush()
        else:
            self._pending_rows.append(row)

    def flush(self) -> None:
        if self._pending_rows:
            self._writer.writerows(self._pending_rows)
            self._pending_rows.clear()
        self._file.flush()

    def close(self) -> None:
        self.flush()
        self._file.close()


class BehaviorLogger:
    def __init__(
        self,
        out_dir: str | Path,
        fieldnames: list[str],
        filename: str = BEHAVIOR_LOG_FILENAME,
        auto_flush: bool = True,
        network_sender: Optional[NetworkEventSender] = None,
    ):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.out_dir / filename
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=fieldnames, delimiter="\t")
        self._writer.writeheader()
        self.auto_flush = bool(auto_flush)
        self._pending_rows: list[dict[str, Any]] = []
        self._network_sender = network_sender

    def writerow(self, row: Mapping[str, Any]) -> None:
        if self._file.closed:
            raise ValueError("Behavior log is closed")
        normalized = {key: row.get(key, "") for key in self._writer.fieldnames}
        if self._network_sender is not None:
            # Freeze the exact TSV cells for both outputs before callers can
            # mutate or reuse their row, including non-JSON scalar types.
            normalized = {key: "" if value is None else str(value) for key, value in normalized.items()}
        if self.auto_flush:
            self._writer.writerow(normalized)
            self._file.flush()
        else:
            self._pending_rows.append(normalized)
        if self._network_sender is not None:
            self._network_sender.submit("behavior_log", normalized)

    def flush(self) -> None:
        if self._pending_rows:
            self._writer.writerows(self._pending_rows)
            self._pending_rows.clear()
        self._file.flush()

    def close(self) -> None:
        self.flush()
        self._file.close()


class SessionLogBundle:
    def __init__(
        self,
        *,
        output_root: str | Path,
        task_name: str,
        config_name: str,
        behavior_fieldnames: Optional[list[str]] = None,
        additional_table_fieldnames: Optional[
            Mapping[str, list[str]]
        ] = None,
        when: Optional[dt.datetime] = None,
        auto_flush: bool = True,
        event_name_library_path: Optional[str | Path] = None,
        eye_tracking_config=None,
        on_eye_state=None,
        eye_recalibration=None,
        live_settings=None,
        network_events_config: Optional[NetworkEventsConfig] = None,
    ):
        self.session_clock = TaskClock(started_at=when)
        block_start_perf_ns = time.perf_counter_ns()
        self._closed = False
        self.finish_sync = None
        self.live_settings = live_settings
        exact_session_dir = os.environ.get(EXACT_SESSION_DIR_ENV)
        if exact_session_dir:
            self.session_dir = Path(exact_session_dir).expanduser().resolve()
            configured_output_root = Path(output_root).expanduser().resolve()
            if configured_output_root != self.session_dir:
                raise ValueError(
                    f"Config output_dir {configured_output_root} does not match "
                    f"{EXACT_SESSION_DIR_ENV}={self.session_dir}"
                )
            self.session_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.session_dir = build_session_output_dir(
                output_root=output_root,
                task_name=task_name,
                config_name=config_name,
                when=self.session_clock.started_at,
            )
        self.identity = prepare_block_identity(self.session_dir)
        self.calibration_path = self.session_dir / CALIBRATION_FILENAME
        definitions, event_patterns = load_task_event_definitions(
            task_name=task_name,
            library_path=event_name_library_path,
        )
        self.event_library = EventCodeLibrary(definitions, event_patterns=event_patterns)
        self.network_events = None
        self._network_error_reported = False
        if network_events_config is not None:
            started_at = self.session_clock.started_at.astimezone()
            experiment_number = os.environ.get(EXPERIMENT_NUMBER_ENV)
            block_number = os.environ.get(BLOCK_NUMBER_ENV)
            self.network_events = NetworkEventSender(network_events_config, {
                "date": started_at.date().isoformat(),
                "time": started_at.timetz().isoformat(timespec="microseconds"),
                "experiment_number": (
                    int(experiment_number) if experiment_number is not None
                    else network_events_config.experiment_number
                ),
                "subject": network_events_config.subject,
                "block_config_name": config_name,
                "config_file_name": network_events_config.config_file_name,
                "task_name": task_name,
                "block_number": int(block_number) if block_number is not None else None,
                "experiment_id": self.identity["experiment_id"],
                "block_id": self.identity["block_id"],
                "task_time_ns": self.session_clock.task_time_ns(timestamp_perf_ns=block_start_perf_ns),
            })
        self.event_logger = EventLogger(
            self.session_dir,
            session_clock=self.session_clock,
            event_library=self.event_library,
            auto_flush=auto_flush,
            network_sender=self.network_events,
        )
        self.event_logger.log_event(
            trial_num=None, event="block_start", event_type="lifecycle",
            timestamp_perf_ns=block_start_perf_ns,
        )
        # Persist the first row even when the task buffers its subsequent events.
        self.event_logger.flush()
        self.message_logger = MessageLogger(
            self.session_dir,
            session_clock=self.session_clock,
            auto_flush=auto_flush,
        )
        if self.live_settings is not None:
            self.live_settings.log_initial(self.message_logger)
        self.behavior_logger = (
            BehaviorLogger(self.session_dir, fieldnames=behavior_fieldnames, auto_flush=auto_flush,
                           network_sender=self.network_events)
            if behavior_fieldnames
            else None
        )
        self.table_loggers: dict[str, BehaviorLogger] = {}
        for table_name, fieldnames in dict(
            additional_table_fieldnames or {}
        ).items():
            safe_name = sanitize_filename_component(table_name)
            self.table_loggers[str(table_name)] = BehaviorLogger(
                self.session_dir,
                fieldnames=list(fieldnames),
                filename=f"{safe_name}.tsv",
                auto_flush=auto_flush,
            )
        self.eye_tracking = None
        atexit.register(self.close)
        if eye_tracking_config is not None:
            from .task_eye_tracking import TaskEyeTrackingSession

            try:
                self.eye_tracking = TaskEyeTrackingSession(
                    eye_tracking_config,
                    output_dir=self.session_dir,
                    task_clock=self.session_clock,
                    on_state=on_eye_state,
                    recalibration=eye_recalibration,
                    block_id=self.identity["block_id"],
                )
                self.message_logger.log(
                    "INFO", f"eye_tracking_started eye_id=0 settings={json.dumps(asdict(eye_tracking_config))}"
                )
            except Exception:
                self.close()
                raise

    @property
    def eye_tracking_preview(self):
        return self.eye_tracking.preview_state if self.eye_tracking is not None else None

    def set_eye_tracking_screen(self, native_size, rotation_degrees=0) -> None:
        """Share task geometry once; eye sampling never depends on a window flip."""
        if self.eye_tracking is not None:
            self.eye_tracking.set_screen_geometry(native_size, rotation_degrees)
            self.message_logger.log(
                "INFO",
                f"eye_recording_screen native_size={tuple(native_size)} "
                f"rotation_deg={rotation_degrees} coordinates=centered_subject_pixels",
            )

    def flush(self) -> None:
        if self.network_events is not None and self.network_events.error and not self._network_error_reported:
            self.message_logger.log("WARN", f"network_events_failed error={self.network_events.error}")
            self._network_error_reported = True
        if self.live_settings is not None:
            self.live_settings.log_requests(self.message_logger)
        self.event_logger.flush()
        self.message_logger.flush()
        if self.behavior_logger is not None:
            self.behavior_logger.flush()
        for table_logger in self.table_loggers.values():
            table_logger.flush()
        if self.eye_tracking is not None:
            self.eye_tracking.check_recording_error()

    def close(self) -> None:
        if self._closed:
            return
        sync_error = None
        if self.finish_sync is not None:
            try:
                self.finish_sync()
            except Exception as exc:
                sync_error = exc
                self.message_logger.log("ERROR", f"sync_footer_failed error={exc}")
        if self.eye_tracking is not None and self.eye_tracking.recorder is not None:
            self.eye_tracking.recorder.stop_accepting()
        block_end_perf_ns = time.perf_counter_ns()
        self._closed = True
        atexit.unregister(self.close)
        settings_error = None
        if self.live_settings is not None:
            try:
                self.live_settings.close(self.message_logger)
            except Exception as exc:
                settings_error = exc
                self.message_logger.log("ERROR", f"live_setting_audit_incomplete error={exc}")
        self.event_logger.log_event(
            trial_num=None, event="block_end", event_type="lifecycle",
            timestamp_perf_ns=block_end_perf_ns,
        )
        if self.network_events is not None:
            self.network_events.close()
            self.message_logger.log("INFO", self.network_events.summary())
        eye_error = None
        if self.eye_tracking is not None:
            try:
                self.eye_tracking.close()
            except Exception as exc:
                eye_error = exc
                self.message_logger.log("ERROR", f"eye_tracking_cleanup_failed error={exc}")
            self.eye_tracking = None
        self.flush()
        self.event_library.export_used(self.session_dir / EVENT_CODE_LIBRARY_FILENAME)
        self.event_logger.close()
        self.message_logger.close()
        if self.behavior_logger is not None:
            self.behavior_logger.close()
        for table_logger in self.table_loggers.values():
            table_logger.close()
        if eye_error is not None:
            raise eye_error
        if settings_error is not None:
            raise settings_error
        if sync_error is not None:
            raise sync_error
