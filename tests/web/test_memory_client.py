"""Exercise the actual client response handling with a bodyless DELETE."""

import shutil
import subprocess
from pathlib import Path

import pytest


def test_memory_delete_succeeds_without_json_body() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required to exercise the JS client")
    script = Path(__file__).resolve().parents[2] / "src/mychat/web/app.js"
    js = script.read_text(encoding="utf-8")
    api = js[js.index("async function apiFetch("):js.index("function withBusy(")]
    subprocess.run(
        [node, "-"],
        input=api.encode() + b"""
const assert = require('node:assert/strict');
async function fetch(path, options) {
  assert.equal(options.method, 'DELETE');
  return {ok: true, status: 204, json() {throw Error('missing body')}};
}
apiFetch('/v1/memories/abc', {method:'DELETE'})
  .then(result => assert.equal(result, null))
  .catch(error => { console.error(error); process.exitCode = 1; });
""",
        check=True,
        timeout=20,
    )
