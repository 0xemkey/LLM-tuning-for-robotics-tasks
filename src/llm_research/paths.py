"""Repository path helpers. Existing experiment scripts are not yet wired to this module."""
from __future__ import annotations
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PATH_CONFIG = REPO_ROOT / "configs" / "paths.json"

def load_paths() -> dict:
    """Load repository-relative path declarations from configs/paths.json."""
    with PATH_CONFIG.open("r", encoding="utf-8") as f:
        return json.load(f)

def resolve_repo_path(value: str) -> Path:
    """Resolve a repository-relative path; absolute paths are returned unchanged."""
    p = Path(value)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()