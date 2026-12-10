"""Shared configuration, path resolution, hashing, and Git metadata helpers."""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS_PATH = REPO_ROOT / "mlops" / "params.yaml"


def load_params(params_path: Path | str | None = None) -> dict[str, Any]:
    """Load the single MLOps params.yaml configuration file."""
    path = Path(params_path) if params_path else DEFAULT_PARAMS_PATH
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to the repository root if not already absolute."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else REPO_ROOT / p


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file using buffered reads."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit(short: bool = False) -> str:
    """Return current HEAD commit SHA, or 'unknown' outside a git worktree."""
    cmd = ["git", "rev-parse", "--short", "HEAD"] if short else ["git", "rev-parse", "HEAD"]
    try:
        out = subprocess.check_output(cmd, cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return "unknown"
