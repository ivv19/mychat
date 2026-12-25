"""Keep the standalone lifecycle demo runnable without credentials or a user DB."""

import json
import os
import subprocess
import sys
from pathlib import Path


def test_memory_lifecycle_replay(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[2] / "scripts" / "eval_memory_lifecycle.py"
    result = subprocess.run(
        [sys.executable, "-B", str(script)],
        cwd=tmp_path,
        env={
            **os.environ,
            "TMPDIR": str(tmp_path),
            "MYCHAT_DATABASE_URL": "invalid://never-use-environment-settings",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    report = json.loads(result.stdout)
    assert report["failures"] == []
    assert report["passed"] == report["total"] == len(report["checks"])
    assert report["checks"]["cross_app_new_conversation"]
    assert report["checks"]["private_excluded_from_cloud"]
    assert report["checks"]["deleted_after_reopen_no_resurrection"]
    assert not list(tmp_path.glob("mychat-memory-*"))
