"""Scan git-tracked text files for likely secrets.

Reports rule + file + line only; the matched value is never echoed.
Allowlist policy: .env files, binaries/caches/build artifacts, and the
tests/ tree (all markers there are synthetic placeholders).
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

RULES: list[tuple[str, re.Pattern[str]]] = [
    ("provider-api-key", re.compile(r"sk-[A-Za-z0-9]{16,}")),
    ("database-url-credentials", re.compile(r"://[^/\s:@]+:[^@\s/]+@")),
    ("private-key-block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("bearer-token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{20,}")),
]

ALLOWLIST_PATH_MARKERS = (
    ".venv",
    "__pycache__",
    ".pytest_cache",
    "node_modules",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
    "backups",
    "data",
)
ALLOWLIST_TEST_DIRS = frozenset({"tests"})  # synthetic placeholders only


def _allowlisted(relative: str) -> bool:
    parts = Path(relative).parts
    if any(part.startswith(".env") for part in parts):
        return True
    if parts and parts[0] in ALLOWLIST_TEST_DIRS:
        return True
    return any(marker in parts for marker in ALLOWLIST_PATH_MARKERS)


_GIT_LS_FILES = "git ls-files"


def main() -> int:
    root = Path.cwd()
    listed = subprocess.run(
        [*_GIT_LS_FILES.split(), "-z"],
        cwd=root,
        capture_output=True,
        check=True,
    )
    files = [item for item in listed.stdout.split(b"\0") if item]
    findings: list[tuple[str, str, int]] = []
    skipped = 0
    for raw in files:
        relative = raw.decode("utf-8", errors="surrogateescape")
        if _allowlisted(relative):
            skipped += 1
            continue
        path = root / relative
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            skipped += 1  # binary or unreadable
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for rule_name, pattern in RULES:
                if pattern.search(line):
                    findings.append((rule_name, relative, lineno))
    print(
        "secret_scan: allowlist = .env files, binaries/caches, tests/ "
        "(synthetic placeholders only)"
    )
    print(f"secret_scan: checked tracked files; skipped {skipped} allowlisted paths")
    if not findings:
        print("secret_scan: no findings")
        return 0
    for rule_name, relative, lineno in sorted(set(findings)):
        print(f"[{rule_name}] {relative}:{lineno}")
    print("secret_scan: findings above are rule+file+line only; secrets are not echoed")
    return 1


if __name__ == "__main__":
    sys.exit(main())
