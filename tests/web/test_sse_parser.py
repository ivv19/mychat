"""Real-JS behavioral tests for the shipped SSE parser inside app.js."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(
    NODE is None, reason="node executable is required for parser tests"
)

APP_JS = Path(__file__).resolve().parents[2] / "src" / "mychat" / "web" / "app.js"
BEGIN = "/* === BEGIN SSE PARSER (test-extracted) === */"
END = "/* === END SSE PARSER (test-extracted) === */"

RUNNER = r"""
const { createSSEParser } = require(process.argv[2]);
let input = '';
process.stdin.on('data', (chunk) => { input += chunk; });
process.stdin.on('end', () => {
  const scenario = JSON.parse(input);
  const events = [];
  const parser = createSSEParser((name, payload) => {
    events.push({ name, payload });
  });
  for (const chunk of scenario.chunks) {
    parser.feed(chunk);
  }
  if (scenario.flush) {
    parser.flush();
  }
  process.stdout.write(JSON.stringify(events));
});
"""


def _module_path(tmp: Path) -> Path:
    """Write the extracted parser into a require-able module."""
    source = APP_JS.read_text(encoding="utf-8")
    begin = source.index(BEGIN)
    end = source.index(END)
    code = source[begin + len(BEGIN) : end]
    module = tmp / "parser.cjs"
    module.write_text(
        f"module.exports = {{ createSSEParser: ({code}) }};\n",
        encoding="utf-8",
    )
    return module


@pytest.fixture(scope="module")
def parsed(tmp_path_factory: pytest.TempPathFactory):
    tmp = tmp_path_factory.mktemp("sse-parser")
    runner = tmp / "runner.cjs"
    runner.write_text(RUNNER, encoding="utf-8")

    def _run(chunks: list[str], *, flush: bool = True) -> list[dict[str, object]]:
        completed = subprocess.run(
            [NODE, str(runner), str(_module_path(tmp))],
            input=json.dumps({"chunks": chunks, "flush": flush}),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert completed.returncode == 0, completed.stderr
        return json.loads(completed.stdout)

    return _run


def test_parser_requires_app_js_markers() -> None:
    source = APP_JS.read_text(encoding="utf-8")
    assert BEGIN in source and END in source


def test_single_event_with_name(parsed) -> None:
    wire = "event: delta\ndata: {\"text\":\"hi\"}\n\n"
    assert parsed([wire]) == [{"name": "delta", "payload": {"text": "hi"}}]


def test_default_event_name_is_message(parsed) -> None:
    assert parsed(["data: {}\n\n"]) == [{"name": "message", "payload": {}}]


def test_arbitrary_chunk_boundaries_produce_same_events(parsed) -> None:
    wire = (
        "event: delta\ndata: {\"text\":\"hi\"}\n\nevent: usage\n"
        "data: {\"tokens\": 7}\n\n"
    )
    whole = parsed([wire])
    one_byte = parsed(list(wire))
    assert one_byte == whole
    odd = parsed([wire[i : i + 3] for i in range(0, len(wire), 3)])
    assert odd == whole


def test_crlf_and_cr_separators(parsed) -> None:
    expected = [{"name": "message", "payload": {"a": 1}}]
    assert parsed(["data: {\"a\":1}\r\n\r\n"]) == expected
    assert parsed(["data: {\"a\":1}\r\r"]) == expected


def test_multi_line_data_joined_with_newline(parsed) -> None:
    assert parsed(['data: {"a":\ndata: 1}\n\n']) == [
        {"name": "message", "payload": {"a": 1}}
    ]


def test_comments_are_ignored(parsed) -> None:
    assert parsed([": keep-alive\ndata: {}\n\n"]) == [
        {"name": "message", "payload": {}}
    ]


def test_empty_data_field_dispatches_nothing(parsed) -> None:
    assert parsed(["event: ping\ndata:\n\n"]) == []


def test_event_without_data_dispatches_nothing(parsed) -> None:
    assert parsed(["event: ping\n\n"]) == []


def test_unknown_fields_are_ignored(parsed) -> None:
    wire = "id: 7\nretry: 1000\nevent: done\ndata: {}\n\n"
    assert parsed([wire]) == [{"name": "done", "payload": {}}]


def test_flush_dispatches_pending_event_without_blank_line(parsed) -> None:
    wire = "event: done\ndata: {\"ok\":true}\n"
    assert parsed([wire], flush=True) == [
        {"name": "done", "payload": {"ok": True}}
    ]
    assert parsed([wire], flush=False) == []


def test_malformed_json_yields_generic_error_event(parsed) -> None:
    events = parsed(["event: delta\ndata: this is not json\n\n"])
    assert len(events) == 1
    assert events[0]["name"] == "error"
    error = events[0]["payload"]["error"]
    assert error["code"] == "malformed_sse"
    assert "this is not json" not in str(events[0]["payload"])


def test_parser_never_fabricates_done(parsed) -> None:
    events = parsed(["event: delta\ndata: {\"text\":\"x\"}\n"], flush=True)
    assert [item["name"] for item in events] == ["delta"]


def test_large_payload_survives_tiny_chunks(parsed) -> None:
    big = {"text": "x" * 100_000, "list": list(range(50))}
    wire = f"event: delta\ndata: {json.dumps(big)}\n\n"
    assert parsed(list(wire)) == [{"name": "delta", "payload": big}]


def test_repeated_events_in_one_stream(parsed) -> None:
    wire = (
        "event: delta\ndata: {\"text\":\"a\"}\n\n"
        "event: delta\ndata: {\"text\":\"b\"}\n\n"
        "event: done\ndata: {}\n\n"
    )
    assert parsed([wire]) == [
        {"name": "delta", "payload": {"text": "a"}},
        {"name": "delta", "payload": {"text": "b"}},
        {"name": "done", "payload": {}},
    ]
