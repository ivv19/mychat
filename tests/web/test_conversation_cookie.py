"""Conversation-cookie adoption rules run with a node harness.

The shared restore cookie must only be claimed by the turn that created a
brand-new conversation; otherwise a stale tab can overwrite the newest
conversation id and the next page load restores an old chat. Restore
failures must not destroy the saved id except for a permanent 404.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(
    NODE is None, reason="node executable is required for cookie tests"
)

WEB = Path(__file__).resolve().parents[2] / "src" / "mychat" / "web"
APP_JS = WEB / "app.js"

HARNESS_HEAD = r"""
const logEl = { scrollTop: 0, scrollHeight: 100, appendChild() {}, querySelector() { return null; }, querySelectorAll() { return []; } };
function el(tag, attrs) {
  return { tag, class: attrs.class, textContent: attrs.text || '', remove() {} };
}
function clear() {}
const document = {
  getElementById: (id) => (id === 'chat-status' ? { textContent: '' } : logEl),
  querySelector() { return null; },
  querySelectorAll() { return []; },
};

"""

SCENARIOS = r"""
function reset() {
  cookieCalls.length = 0;
  cookieValue = null;
  chatState.adoptConversationId = false;
  chatState.conversationId = null;
  chatState.assistantBubble = null;
  chatState.pending = '';
}

// S1: a turn that created the conversation claims the cookie.
reset();
chatState.adoptConversationId = true;
chatState.conversationId = null;
onChatEvent('done', { conversation_id: 'cid-new' });
if (chatState.conversationId !== 'cid-new') { console.error('S1 cid'); process.exit(1); }
if (JSON.stringify(cookieCalls) !== JSON.stringify([['write', 'cid-new']])) {
  console.error('S1 write expected once, got', JSON.stringify(cookieCalls)); process.exit(1);
}
if (chatState.adoptConversationId !== false) { console.error('S1 flag'); process.exit(1); }

// S2: a continuation turn must NOT overwrite the shared cookie.
reset();
chatState.adoptConversationId = false;
chatState.conversationId = 'cid-old';
onChatEvent('done', { conversation_id: 'cid-old' });
if (chatState.conversationId !== 'cid-old') { console.error('S2 cid'); process.exit(1); }
if (cookieCalls.length !== 0) { console.error('S2 must not write', JSON.stringify(cookieCalls)); process.exit(1); }

// S3: a stale tab that sends into an old conversation must not hijack the
// cookie even though a newer conversation was already claimed.
reset();
cookieValue = 'cid-newest';
chatState.adoptConversationId = false;
chatState.conversationId = 'cid-old';
onChatEvent('done', { conversation_id: 'cid-old' });
if (cookieCalls.length !== 0) { console.error('S3 must not write'); process.exit(1); }

// S4: restore failure with 404 clears the saved id; network errors keep it.
reset();
cookieValue = 'cid-gone';
apiFetch = function () {
  const error = new Error('?????404?');
  error.status = 404;
  return Promise.reject(error);
};
restoreChat().then(function () {
  if (cookieValue !== null) { console.error('S4 404 must clear'); process.exit(1); }

  reset();
  cookieValue = 'cid-keep';
  apiFetch = function () { return Promise.reject(new Error('network down')); };
  return restoreChat().then(function () {
    if (cookieValue !== 'cid-keep') { console.error('S4 network must keep'); process.exit(1); }
    console.log('ALL COOKIE SCENARIOS PASSED');
  });
}).catch(function (error) { console.error('S4 fail', error); process.exit(1); });
"""


def _slice(source: str, start_marker: str, end_marker: str) -> str:
    start = source.index(start_marker)
    return source[start:source.index(end_marker, start)]


def _build_harness() -> str:
    source = APP_JS.read_text(encoding="utf-8")
    chat_state = _slice(source, "const chatState = {", "};") + "};"
    cookie_funcs = _slice(
        source, "function readConversationId", "function newChat"
    )
    done_handler = _slice(
        source, "function stripMemoryProposalJson", "async function sendChat"
    )
    return (
        HARNESS_HEAD
        + "\n"
        + chat_state
        + "\n"
        + cookie_funcs
        + "\n"
        + done_handler
        + "\n"
        + r"""
const cookieCalls = [];
let cookieValue = null;
// Override the extracted helpers (function declarations hoist, so these
// assignments run after them and win).
writeConversationId = function (value) { cookieCalls.push(['write', value]); };
clearConversationId = function () { cookieCalls.push(['clear']); cookieValue = null; };
readConversationId = function () { return cookieValue; };
"""
        + SCENARIOS
    )


def test_conversation_cookie_adoption_and_restore_failure(tmp_path: Path) -> None:
    script = tmp_path / "cookie_harness.js"
    script.write_text(_build_harness(), encoding="utf-8")
    result = subprocess.run(
        [NODE, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "ALL COOKIE SCENARIOS PASSED" in result.stdout


def test_cookie_slice_markers_exist() -> None:
    source = APP_JS.read_text(encoding="utf-8")
    for marker in (
        "const chatState = {",
        "function readConversationId",
        "function newChat",
        "function stripMemoryProposalJson",
        "function onChatEvent",
        "async function sendChat",
    ):
        assert marker in source
