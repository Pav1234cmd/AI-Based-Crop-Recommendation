"""Secret scan: fail (exit 1) if a credential-looking string is in a git-tracked file (or in the given paths).

    python -m mlops.secret_scan              # all git-tracked text files
    python -m mlops.secret_scan path1 path2  # specific files (used by the self-test)
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PATTERNS = {
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    "slack_token": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
    "google_api_key": re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    # key/secret/token/password assigned a long literal value, e.g. OPENWEATHER_API_KEY=3f2a...
    "assigned_secret": re.compile(
        r"""(?i)\b[\w-]*(?:api[_-]?key|secret|token|passw(?:or)?d)\b\s*[:=]\s*["']?([A-Za-z0-9_\-/+]{20,})["']?"""),
}
PLACEHOLDERS = re.compile(r"(?i)your[_-]?key|example|placeholder|changeme|dummy|xxxx")
SKIP_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".joblib", ".pkl", ".db", ".pdf", ".docx", ".pptx", ".zip"}


def tracked_files() -> list[Path]:
    out = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True)
    return [ROOT / f for f in out.splitlines() if f]


def scan_file(path: Path) -> list[tuple[int, str]]:
    if path.suffix.lower() in SKIP_SUFFIXES or not path.is_file():
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return []
    hits = []
    for n, line in enumerate(text.splitlines(), 1):
        for name, rx in PATTERNS.items():
            m = rx.search(line)
            if not m:
                continue
            value = m.group(1) if m.groups() else m.group(0)
            if name == "assigned_secret" and (PLACEHOLDERS.search(value) or value.isupper() or "os.environ" in line
                                              or "getenv" in line or re.fullmatch(r"[a-z_]+", value)):
                continue  # variable names, env lookups and documented placeholders are not secrets
            hits.append((n, name))
    return hits


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    files = [Path(a) for a in argv] if argv else tracked_files()
    findings = 0
    for f in files:
        for line, kind in scan_file(f):
            findings += 1
            rel = f.relative_to(ROOT) if f.is_absolute() and ROOT in f.parents else f
            print(f"SECRET? {rel}:{line}  [{kind}]")       # never print the value itself
    print(f"secret scan: {len(files)} files, {findings} finding(s)")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
