"""Streaming sentence-splitting regression tests run with a node harness.

The frontend renders streamed tokens as sentence bubbles; a regression made
token-level chunks overwrite the in-progress bubble, leaving only the final
punctuation (a lone "?" or "?") visible. These tests replay the exact
streaming logic from app.js with DOM stubs and assert the final bubbles.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(
    NODE is None, reason="node executable is required for streaming tests"
)

WEB = Path(__file__).resolve().parents[2] / "src" / "mychat" / "web"
APP_JS = WEB / "app.js"

HARNESS_HEAD = r"""
// setTimeout runs synchronously; returning null mimics an expired timer so
// scheduleBubble can start the next one (a real browser returns a live id).
const window = { setTimeout: function (fn) { fn(); return null; }, clearTimeout: function () {} };
// The bubble-delay constants live outside the extracted slice, so the
// harness defines its own deterministic version (timeouts fire instantly).
const BUBBLE_DELAY_MS = 480;
const BUBBLE_DELAY_JITTER_MS = 0;
function bubbleDelay() { return BUBBLE_DELAY_MS; }
const logEl = { scrollTop: 0, scrollHeight: 100, appendChild() {}, querySelector() { return null; }, querySelectorAll() { return []; } };
const bubbles = [];
function el(tag, attrs) {
  const node = {
    tag,
    class: attrs.class,
    textContent: attrs.text || '',
    remove() {},
    children: [],
    querySelector() { return null; },
    appendChild(child) { this.children.push(child); return child; },
    getAttribute() { return null; },
    setAttribute() {},
  };
  if (String(attrs.class).indexOf('assistant') !== -1) bubbles.push(node);
  return node;
}
const document = {
  getElementById: () => logEl,
  querySelector() { return null; },
  querySelectorAll() { return []; },
};
"""

SCENARIOS = r"""
function reset() { bubbles.length = 0; chatState.assistantBubble = null; chatState.pending = ''; chatState.bubbleDue = false; chatState.queuedSentences.length = 0; chatState.nextTail = ''; }
function visible() { return bubbles.filter(function (b) { return b.class === 'turn assistant' && b.textContent; }); }

// S1: token-level chunks must accumulate into one sentence bubble.
for (const tok of __TOK1__) appendChatDelta(tok, 'content');
let assistant = visible();
console.log('S1 bubbles:', JSON.stringify(assistant.map(function (b) { return b.textContent; })));
if (assistant.length !== 1 || assistant[0].textContent !== __S1__) { console.error('S1 FAIL'); process.exit(1); }

reset();
// S2: char-by-char multi-sentence stream splits into sentence bubbles.
for (const tok of __S2__.split('')) appendChatDelta(tok, 'content');
assistant = visible();
console.log('S2 bubbles:', JSON.stringify(assistant.map(function (b) { return b.textContent; })));
if (assistant.length !== 2 || assistant[0].textContent !== __S2A__ || assistant[1].textContent !== __S2B__) {
  console.error('S2 FAIL'); process.exit(1);
}

reset();
// S3: memory-proposal JSON appended after text stays hidden.
for (const tok of __TOK3__) appendChatDelta(tok, 'content');
assistant = visible();
console.log('S3 bubbles:', JSON.stringify(assistant.map(function (b) { return b.textContent; })));
if (assistant.length !== 1 || assistant[0].textContent !== __S3__) { console.error('S3 FAIL'); process.exit(1); }

console.log('ALL STREAM SCENARIOS PASSED');
"""


def _c(*codepoints: int) -> str:
    return "".join(chr(cp) for cp in codepoints)


S1 = _c(0x6211, 0x53EB, 0x8BC0, 0x5141, 0xFF0C, 0x4F60, 0x53EF, 0x4EE5, 0x53EB, 0x6211, 0x5141, 0x3002)  # ????????????
TOK1 = [
    _c(0x6211, 0x53EB, 0x8BC0, 0x5141),  # ????
    _c(0xFF0C),  # ?
    _c(0x4F60, 0x53EF, 0x4EE5, 0x53EB, 0x6211, 0x5141),  # ??????
    _c(0x3002),  # ?
]
S2 = _c(
    0x6709, 0x65F6, 0x5019, 0x4E00, 0x4E2A, 0x53E5, 0x53F7, 0x5C31, 0x80FD,
    0x8868, 0x8FBE, 0x6240, 0x6709, 0xFF0C, 0x5C31, 0x50CF, 0x73B0, 0x5728,
    0x8FD9, 0x6837, 0x3002, 0x6709, 0x4EC0, 0x4E48, 0x60F3, 0x804A, 0x804A,
    0x5417, 0xFF1F,
)  # ?????????????????????????????
S2A = _c(
    0x6709, 0x65F6, 0x5019, 0x4E00, 0x4E2A, 0x53E5, 0x53F7, 0x5C31, 0x80FD,
    0x8868, 0x8FBE, 0x6240, 0x6709, 0xFF0C, 0x5C31, 0x50CF, 0x73B0, 0x5728,
    0x8FD9, 0x6837, 0x3002,
)  # ?????????????????????
S2B = _c(0x6709, 0x4EC0, 0x4E48, 0x60F3, 0x804A, 0x804A, 0x5417, 0xFF1F)  # ????????
S3 = _c(0x8BB0, 0x4F4F, 0xFF0C, 0x6211, 0x559C, 0x6B22, 0x84DD, 0x8272, 0x3002)  # ?????????
LAN = _c(0x84DD, 0x8272)  # ??
TOK3 = [
    _c(0x8BB0, 0x4F4F, 0xFF0C),  # ???
    _c(0x6211, 0x559C, 0x6B22),  # ???
    _c(0x84DD, 0x8272, 0x3002),  # ???
    "[memory_proposals]",
    ' {"kind":"fact","content":"' + LAN + '",',
    '"tier":"long"}',
]


def _slice(source: str, start_marker: str, end_marker: str) -> str:
    start = source.index(start_marker)
    return source[start:source.index(end_marker, start)]


def _build_harness() -> str:
    source = APP_JS.read_text(encoding="utf-8")
    chat_state = _slice(source, "const chatState = {", "};") + "};"
    stream_funcs = (
        _slice(source, "function bubbleTime", "function parseJsonField")
        + _slice(
            source,
            "function looksLikeProposalJson",
            "function finalizeAssistantStream",
        )
    )
    scenarios = (
        SCENARIOS.replace("__TOK1__", json.dumps(TOK1, ensure_ascii=True))
        .replace("__S1__", json.dumps(S1, ensure_ascii=True))
        .replace("__S2__", json.dumps(S2, ensure_ascii=True))
        .replace("__S2A__", json.dumps(S2A, ensure_ascii=True))
        .replace("__S2B__", json.dumps(S2B, ensure_ascii=True))
        .replace("__TOK3__", json.dumps(TOK3, ensure_ascii=True))
        .replace("__S3__", json.dumps(S3, ensure_ascii=True))
    )
    return HARNESS_HEAD + "\n" + chat_state + "\n" + stream_funcs + scenarios


def test_streamed_tokens_accumulate_into_sentence_bubbles(tmp_path: Path) -> None:
    harness = _build_harness()
    script = tmp_path / "stream_harness.js"
    script.write_text(harness, encoding="utf-8")
    result = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "ALL STREAM SCENARIOS PASSED" in result.stdout


def test_stream_slice_markers_exist() -> None:
    """Keep the marker-based extraction honest if app.js is refactored."""
    source = APP_JS.read_text(encoding="utf-8")
    for marker in (
        "const chatState = {",
        "function bubbleTime",
        "function looksLikeProposalJson",
        "function finalizeAssistantStream",
        "function appendChatDelta",
    ):
        assert marker in source
