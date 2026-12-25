# -*- coding: utf-8 -*-
"""Reminder toast + chat reminders panel behavior (node DOM-stub harness).

The proactive polling used to push reminders straight into the chat log as
formulaic assistant bubbles. This regression suite pins the notification
flow: due deliveries surface as bottom-left toast cards with 接收/接着聊
actions, empty claims are acked silently, and the chat reminders panel can
list and delete jobs.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(
    NODE is None, reason="node executable is required for reminder toast tests"
)

WEB = Path(__file__).resolve().parents[2] / "src" / "mychat" / "web"
APP_JS = WEB / "app.js"

HARNESS_HEAD = r"""
'use strict';
const fs = require('fs');
const src = fs.readFileSync(process.argv[2], 'utf8');

function slice(startMarker, endMarker) {
  const s = src.indexOf(startMarker);
  if (s === -1) throw new Error('missing start: ' + startMarker);
  const e = src.indexOf(endMarker, s);
  if (e === -1) throw new Error('missing end: ' + endMarker);
  return src.slice(s, e);
}

function makeEl(id) {
  return {
    id: id || '', hidden: false, children: [], textContent: '', className: '', attrs: {},
    focused: false, disabled: false, parentNode: null, scrollTop: 0, scrollHeight: 0,
    appendChild(c) { this.children.push(c); c.parentNode = this; return c; },
    removeChild(c) { const i = this.children.indexOf(c); if (i !== -1) this.children.splice(i, 1); },
    remove() {},
    querySelectorAll(sel) { return this.children.filter((c) => String(c.className).includes(sel.slice(1))); },
    querySelector() { return null; },
    getAttribute(k) { return this.attrs[k]; },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    addEventListener(type, fn) { this['on' + type] = fn; },
    focus() { this.focused = true; },
  };
}

const elements = {};
function getEl(id) { if (!elements[id]) elements[id] = makeEl(id); return elements[id]; }
const document = {
  getElementById: getEl,
  createElement: (tag) => makeEl(tag),
  querySelector() { return null; },
  querySelectorAll() { return []; },
};
const window = { confirm() { return true; } };

const calls = { fetches: [], tabCalls: [] };
const fetchStub = async (path, opts) => {
  calls.fetches.push({ path, method: (opts && opts.method) || 'GET' });
  if (path === '/v1/proactive/due') {
    return { ok: true, json: async () => ({ data: [
      { delivery_id: 'd1', job_id: 'j1', content: 'raw',
        tool_execution: { executed: true, result: { message: 'care message' } } },
      { delivery_id: 'd2', job_id: 'j2', content: '',
        tool_execution: { executed: true, result: { message: '   ' } } },
    ] }) };
  }
  if (path === '/v1/proactive/jobs') {
    return { ok: true, json: async () => ({ data: [
      { id: 'j1', type: 'reminder', content: 'reminder A', enabled: true, next_run_at: '2026-08-13T10:00:00Z' },
      { id: 'j2', type: 'care', content: 'reminder B', enabled: false, next_run_at: null },
    ] }) };
  }
  return { ok: true, json: async () => ({}) };
};

const code = [
  slice('function el(', '/* ---------- same-origin /v1/ client ---------- */'),
  slice('async function apiFetch', '/* ---------- tab navigation ---------- */'),
  slice('function openSettings()', 'function initTabs()'),
  slice('/* ---------- proactive due polling ---------- */', '/* ---------- startup ---------- */'),
].join('\n') + '\nactivateTab = function (tabId) { calls.tabCalls.push(tabId); };\n';

const fn = new Function(
  'document', 'window', 'fetch', 'calls',
  code + '\nreturn { pollProactiveDue, showReminderToast, toggleChatReminders };',
);
const api = fn(document, window, fetchStub, calls);
const tick = () => new Promise((r) => setTimeout(r, 5));

(async () => {
  await api.pollProactiveDue();
  const stack = getEl('notice-stack');
  if (stack.children.length !== 1) {
    throw new Error('expected 1 toast card, got ' + stack.children.length);
  }
  const card = stack.children[0];
  if (card.attrs['data-delivery'] !== 'd1') {
    throw new Error('toast bound to wrong delivery');
  }
  const body = card.children.find((c) => c.className === 'notice-body');
  if (!body || body.textContent !== 'care message') {
    throw new Error('toast body should use the tool execution message');
  }
  const acks = calls.fetches.filter((f) => String(f.path).includes('/ack'));
  if (acks.length !== 1 || acks[0].path !== '/v1/proactive/deliveries/d2/ack') {
    throw new Error('empty claims must be acked silently: ' + JSON.stringify(acks));
  }

  const actions = card.children.find((c) => c.className === 'notice-actions');
  actions.children[0].onclick();
  if (stack.children.length !== 0) {
    throw new Error('toast not dismissed after 接收');
  }
  if (!calls.fetches.some((f) => f.path === '/v1/proactive/deliveries/d1/ack')) {
    throw new Error('delivery not acked after 接收');
  }

  calls.fetches.length = 0;
  await api.showReminderToast({ delivery_id: 'd3', job_id: 'j3', content: 'one more', tool_execution: null });
  getEl('notice-stack').children[0]
    .children.find((c) => c.className === 'notice-actions').children[1].onclick();
  if (getEl('notice-stack').children.length !== 0) {
    throw new Error('toast not dismissed after 接着聊');
  }
  if (calls.tabCalls[calls.tabCalls.length - 1] !== 'chat') {
    throw new Error('接着聊 must switch to the chat tab');
  }
  if (!getEl('chat-message').focused) {
    throw new Error('接着聊 must focus the chat input');
  }
  if (!calls.fetches.some((f) => f.path === '/v1/proactive/deliveries/d3/ack')) {
    throw new Error('delivery not acked after 接着聊');
  }

  await api.toggleChatReminders(true);
  await tick();
  const panel = getEl('chat-reminders-view');
  if (panel.hidden) {
    throw new Error('reminders panel did not open');
  }
  if (getEl('chat-reminders').attrs['aria-expanded'] !== 'true') {
    throw new Error('aria-expanded not set when panel opens');
  }
  const items = panel.children.filter((c) => c.className === 'item');
  if (items.length !== 2) {
    throw new Error('expected 2 reminder items, got ' + items.length);
  }
  const deleteBtn = items[0].children.find((c) => c.className === 'actions').children[0];
  const before = calls.fetches.filter((f) => f.method === 'DELETE').length;
  deleteBtn.onclick();
  await tick();
  if (calls.fetches.filter((f) => f.method === 'DELETE').length !== before + 1) {
    throw new Error('delete request not issued');
  }

  await api.toggleChatReminders(false);
  if (!panel.hidden) {
    throw new Error('reminders panel did not close');
  }

  console.log('ALL REMINDER TOAST CHECKS PASSED');
})().catch((err) => {
  console.error('FAIL:', err.message);
  process.exit(1);
});
"""


def _build_harness() -> str:
    return HARNESS_HEAD


def test_reminder_toast_and_chat_panel_behavior(tmp_path: Path) -> None:
    script = tmp_path / "reminder_toast_harness.js"
    script.write_text(_build_harness(), encoding="utf-8")
    result = subprocess.run(
        [NODE, str(script), str(APP_JS)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "ALL REMINDER TOAST CHECKS PASSED" in result.stdout


def test_slice_markers_exist() -> None:
    """Keep the marker-based extraction honest if app.js is refactored."""
    source = APP_JS.read_text(encoding="utf-8")
    for marker in (
        "/* ---------- proactive due polling ---------- */",
        "function showReminderToast",
        "function toggleChatReminders",
        "function renderChatReminders",
        "/* ---------- startup ---------- */",
    ):
        assert marker in source