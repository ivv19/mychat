"""Run browser-independent checks against the shipped voice scripts."""

import shutil
import subprocess
from pathlib import Path

import pytest


def test_voice_session_and_audio_worklet() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required to test browser voice controls")
    subprocess.run(
        [node, "--test", str(Path(__file__).with_name("voice_session.cjs"))],
        check=True,
        timeout=20,
    )
