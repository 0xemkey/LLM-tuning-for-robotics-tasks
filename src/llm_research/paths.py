"""Centralized repository and machine-local path configuration."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

CONFIG_DIR = REPO_ROOT / "configs"
PATH_CONFIG = CONFIG_DIR / "paths.json"
LOCAL_PATH_CONFIG = CONFIG_DIR / "paths.local.json"


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge local configuration over shared defaults."""
    result = base.copy()

    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value

    return result


def _read_json(path: Path) -> dict:
    """Read a JSON configuration file."""
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"Configuration must contain a JSON object: {path}")

    return data


def load_paths() -> dict:
    """Load shared configuration and apply optional local overrides."""
    shared = _read_json(PATH_CONFIG)
    local = _read_json(LOCAL_PATH_CONFIG)

    return _deep_merge(shared, local)


def get_setting(section: str, key: str, default: Any = None) -> Any:
    """Retrieve a configuration value without converting it to a path."""
    config = load_paths()
    return config.get(section, {}).get(key, default)


def resolve_repo_path(value: str | Path) -> Path:
    """Resolve a path relative to the repository unless it is absolute."""
    path = Path(os.path.expandvars(str(value))).expanduser()

    if path.is_absolute():
        return path.resolve()

    return (REPO_ROOT / path).resolve()


def get_path(
    section: str,
    key: str,
    required: bool = True,
) -> Path | None:
    """Retrieve and resolve a configured filesystem path."""
    value = get_setting(section, key)

    if value is None:
        if required:
            raise ValueError(
                f"Missing configuration: {section}.{key}. "
                f"Set it in paths.json or paths.local.json."
            )
        return None

    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Invalid path configuration: {section}.{key}={value!r}"
        )

    return resolve_repo_path(value)