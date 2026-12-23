"""
Helpers to load and validate JSON configuration files for tasks.
"""
import json
import math
from pathlib import Path
from typing import Dict, Any, List, Mapping, Optional
from json import JSONDecodeError


def load_config(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(p, "r", encoding="utf-8") as f:
        text = f.read()
        if not text.strip():
            raise ValueError(f"Config file is empty: {path}")
        # Accept files that may be wrapped in Markdown code fences (```json ... ```)
        s = text.strip()
        if s.startswith("```"):
            # remove first line (the fence) and last line if it's a fence
            lines = s.splitlines()
            if len(lines) >= 3 and lines[0].startswith("```") and lines[-1].startswith("```"):
                s = "\n".join(lines[1:-1])
            else:
                # fallback: strip leading/trailing fences
                s = s.lstrip("`").rstrip("`")
        try:
            cfg = json.loads(s)
        except JSONDecodeError as e:
            # re-raise a clearer error that includes the filename
            raise ValueError(f"Error parsing JSON config '{path}': {e.msg} (line {e.lineno} col {e.colno})") from e
    if not isinstance(cfg, dict):
        raise ValueError("Config file must contain a top-level JSON object")
    from .sync_bar import SyncBarConfig, validate_sync_pin
    SyncBarConfig.from_mapping(cfg.get("sync_bar"))
    validate_sync_pin(cfg.get("sync_pin"))
    validate_sync_override(cfg.get("sync_override", False))
    from .eye_tracking_config import resolve_eye_tracking_paths

    resolve_eye_tracking_paths(cfg, p.parent)
    return cfg


def _expect_key(cfg: Dict[str, Any], key: str):
    if key not in cfg:
        raise KeyError(f"Missing required config key: '{key}'")


def validate_sync_override(value: Any) -> None:
    if not isinstance(value, bool):
        raise ValueError("sync_override must be true or false")


def resolve_subject_mapped_value(
    value: Any,
    *,
    subject: Optional[str],
    field_name: str,
) -> str:
    """Resolve an exact subject entry from a required subject-to-path mapping."""
    if not isinstance(value, Mapping):
        raise ValueError(
            f"Config field '{field_name}' must be a subject-to-path object"
        )

    resolved_subject = "" if subject is None else str(subject).strip()
    if not resolved_subject:
        raise ValueError(
            f"Config field '{field_name}' is subject-mapped, but config field 'subject' is not set"
        )
    if resolved_subject not in value:
        available = ", ".join(sorted(str(key) for key in value)) or "none"
        raise ValueError(
            f"Config field '{field_name}' has no entry for subject '{resolved_subject}'. "
            f"Available subjects: {available}"
        )
    selected = value[resolved_subject]
    if not isinstance(selected, str) or not selected.strip():
        raise ValueError(
            f"Config field '{field_name}' entry for subject '{resolved_subject}' must be a path string"
        )
    return selected.strip()


def choice_delay_values(value):
    """Normalize the optional delay into a nonempty set of sampling slots."""
    values = value if isinstance(value, list) else [0.0 if value is None else value]
    if not values or any(
        isinstance(delay, bool) or not isinstance(delay, (int, float))
        or not math.isfinite(delay) or delay < 0 for delay in values
    ):
        raise ValueError("choice_delay must be null, a finite non-negative number of seconds, "
                         "or a nonempty list of such numbers")
    return tuple(map(float, values))


def isi_values(value, *, field="isi"):
    """Return a scalar interval or list entries as trial sampling options."""
    values = value if isinstance(value, list) else [value]
    if not values or any(
        isinstance(seconds, bool) or not isinstance(seconds, (int, float))
        or not math.isfinite(seconds) or seconds < 0 for seconds in values
    ):
        raise ValueError(f"{field} must be a finite non-negative number of seconds or a nonempty list of such numbers")
    return tuple(map(float, values))


def validate_config(
    cfg: Dict[str, Any],
    required: Optional[List[str]] = None,
    *,
    allow_zero_duration: bool = False,
    allow_isi_list: bool = False,
) -> Dict[str, Any]:
    """
    Very small validator that ensures required keys exist and some basic checks.

    Parameters
    - cfg: loaded JSON dict
    - required: list of required top-level keys

    Returns cfg (unchanged) or raises an error.
    """
    from .sync_bar import SyncBarConfig, validate_sync_pin
    SyncBarConfig.from_mapping(cfg.get("sync_bar"))
    validate_sync_pin(cfg.get("sync_pin"))
    validate_sync_override(cfg.get("sync_override", False))
    if required is None:
        required = []
    if "choice_period_idicator_tone" in cfg:
        from .choice_tone import validate_choice_tone
        validate_choice_tone(cfg["choice_period_idicator_tone"])
    if cfg.get("block_context_symbol") is not None and not isinstance(cfg["block_context_symbol"], str):
        raise ValueError("block_context_symbol must be a string")
    for k in required:
        _expect_key(cfg, k)

    # Basic type checks for commonly expected keys (if present)
    if "n" in cfg:
        if not isinstance(cfg["n"], int) or cfg["n"] < 1:
            raise ValueError("Config 'n' must be an integer >= 1")
    if "duration" in cfg:
        if not (isinstance(cfg["duration"], int) or isinstance(cfg["duration"], float)):
            raise ValueError("Config 'duration' must be a number (seconds)")
        if allow_zero_duration:
            if cfg["duration"] < 0:
                raise ValueError("Config 'duration' must be a non-negative number (seconds)")
        else:
            if cfg["duration"] <= 0:
                raise ValueError("Config 'duration' must be a positive number (seconds)")
    if "isi" in cfg:
        if allow_isi_list:
            isi_values(cfg["isi"])
        elif not (isinstance(cfg["isi"], int) or isinstance(cfg["isi"], float)) or cfg["isi"] < 0:
            raise ValueError("Config 'isi' must be a non-negative number (seconds)")
    if allow_isi_list and cfg.get("dot_interval", "isi") != "isi":
        isi_values(cfg["dot_interval"], field="dot_interval")
    if "choice_delay" in cfg:
        choice_delay_values(cfg["choice_delay"])
    # `bg` is task-specific. active_foraging derives background from colors_tsv,
    # but other tasks may still provide `bg`.
    if "bg" in cfg:
        bg = cfg["bg"]
        if not (isinstance(bg, list) or isinstance(bg, tuple)) or len(bg) != 3:
            raise ValueError("Config 'bg' must be a list of three integers 0-255")
        for v in bg:
            if not isinstance(v, int) or v < 0 or v > 255:
                raise ValueError("Config 'bg' values must be integers in 0-255 range")

    # Validate paths if present
    if "images_dir" in cfg:
        p = Path(cfg["images_dir"])
        if not p.exists() or not p.is_dir():
            raise ValueError(f"images_dir does not exist or is not a directory: {cfg.get('images_dir')}")
    if "output_dir" in cfg:
        # Directory may not exist yet; that's okay, but parent should be writable.
        outp = Path(cfg["output_dir"]).resolve()
        try:
            outp.parent.exists()
        except Exception:
            raise ValueError(f"output_dir path seems invalid: {cfg.get('output_dir')}")

    return cfg
