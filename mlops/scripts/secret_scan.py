"""Repository secret scanner: fails with exit code 1 if hardcoded keys/tokens are detected."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from mlops.pipeline.common import REPO_ROOT

IGNORE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    "node_modules",
    "mlruns",
    "report_build",
}
SCAN_EXTS = {
    ".py", ".yaml", ".yml", ".json", ".toml", ".ini", ".cfg", ".env",
    ".sh", ".bat", ".md", ".txt", ".dockerfile", "",
}
PLACEHOLDER_TOKENS = ("your_key_here", "example", "placeholder", "changeme", "dummy", "<")

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("AWS Access Key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("OpenAI / Anthropic Style Key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("GitHub Token", re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{20,}\b")),
    ("GitHub Fine-Grained PAT", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("Private Key Block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    (
        "Hardcoded Secret Assignment",
        re.compile(
            r"""(?i)\b(?:api_key|secret_key|access_token|password|openweather_api_key)\b\s*[:=]\s*["']([A-Za-z0-9_\-./+=]{12,})["']"""
        ),
    ),
]


def scan_directory(root: Path) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_path = path.relative_to(root)
        if any(part in IGNORE_DIRS for part in rel_path.parts):
            continue
        if path.name.lower() != "dockerfile" and path.suffix.lower() not in SCAN_EXTS:
            continue
        if path.name == ".env.example":
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        rel = str(path.relative_to(root)).replace("\\", "/")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for label, pat in SECRET_PATTERNS:
                m = pat.search(line)
                if not m:
                    continue
                matched = m.group(1) if m.groups() else m.group(0)
                if any(ph in matched.lower() for ph in PLACEHOLDER_TOKENS):
                    continue
                findings.append({"file": rel, "line": str(lineno), "rule": label})
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan repository for hardcoded secrets and API keys.")
    parser.add_argument("--root", type=str, default=str(REPO_ROOT), help="Root directory to scan.")
    args = parser.parse_args()

    findings = scan_directory(Path(args.root))
    if findings:
        print("SECRET SCAN FAILED — potential secrets detected:", file=sys.stderr)
        for item in findings:
            print(f"  {item['file']}:{item['line']} [{item['rule']}]", file=sys.stderr)
        return 1

    print(f"Secret scan passed (0 secrets found under {args.root}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
