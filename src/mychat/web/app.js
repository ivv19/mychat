/* MyChat management PWA: framework-free, same-origin /v1/ client. */
'use strict';

/* === BEGIN SSE PARSER (test-extracted) === */
function createSSEParser(dispatch) {
  let buffer = '';
  let eventName = 'message';
  let dataLines = [];
  let pendingDispatch = false;

  function findLineEnd(text) {
    const cr = text.indexOf('\r');
    const lf = text.indexOf('\n');
    if (cr === -1) {
      return lf;
    }
    if (lf === -1) {
      return cr;
    }
    return Math.min(cr, lf);
  }

  function dispatchPending() {
    if (!pendingDispatch) {
      return;
    }
    pendingDispatch = false;
    const data = dataLines.join('\n');
    dataLines = [];
    if (data.length === 0) {
      return;
    }
    const name = eventName;
    eventName = 'message';
    let payload = null;
    try {
      payload = JSON.parse(data);
    } catch (error) {
      dispatch('error', {
        error: {
          category: 'protocol',
          code: 'malformed_sse',
          message: 'Malformed server event',
        },
      });
      return;
    }
    dispatch(name, payload);
  }

  function feed(chunk) {
    buffer += chunk;
    let index = -1;
    while ((index = findLineEnd(buffer)) !== -1) {
      const line = buffer.slice(0, index);
      buffer = buffer.slice(index + 1);
      if (line.length === 0) {
        dispatchPending();
        continue;
      }
      if (line.charCodeAt(0) === 58) {
        continue; // comment lines start with ':'
      }
      const colon = line.indexOf(':');
      const field = colon === -1 ? line : line.slice(0, colon);
      let value = colon === -1 ? '' : line.slice(colon + 1);
      if (value.length > 0 && value.charCodeAt(0) === 32) {
        value = value.slice(1);
      }
      if (field === 'event') {
        eventName = value;
      } else if (field === 'data') {
        dataLines.push(value);
        pendingDispatch = true;
      }
      // id, retry and unknown fields are intentionally ignored.
    }
  }

  function flush() {
    dispatchPending();
    buffer = '';
  }

  return { feed: feed, flush: flush };
}
/* === END SSE PARSER (test-extracted) === */
/* ---------- small DOM helpers ---------- */

function el(tag, attrs, children) {
  const node = document.createElement(tag);
  for (const key of Object.keys(attrs || {})) {
    const value = attrs[key];
    if (key === 'class') {
      node.className = value;
    } else if (key === 'text') {
      node.textContent = value;
    } else if (key === 'click') {
      node.addEventListener('click', value);
    } else {
      node.setAttribute(key, value);
    }
  }
  for (const child of children || []) {
    if (child !== null && child !== undefined) {
      node.appendChild(child);
    }
  }
  return node;
}

function clear(node) {
  while (node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

function nowIso() {
  return new Date().toISOString();
}

function resolvedTimezone() {
  try {
    return Intl.DateTimeFormat().resolvedOptions().timeZone || 'Asia/Shanghai';
  } catch (error) {
    return 'Asia/Shanghai';
  }
}

function bubbleTime(iso) {
  if (!iso) {
    return '';
  }
  const date = new Date(iso);
  if (isNaN(date.getTime())) {
    return '';
  }
  const yyyy = String(date.getFullYear()).padStart(4, '0');
  const MM = String(date.getMonth() + 1).padStart(2, '0');
  const dd = String(date.getDate()).padStart(2, '0');
  const hh = String(date.getHours()).padStart(2, '0');
  const mm = String(date.getMinutes()).padStart(2, '0');
  const ss = String(date.getSeconds()).padStart(2, '0');
  return yyyy + '-' + MM + '-' + dd + ' ' + hh + ':' + mm + ':' + ss;
}

function attachBubbleTime(bubble, iso) {
  if (!bubble || !iso) {
    return;
  }
  if (bubble.getAttribute && bubble.getAttribute('data-time')) {
    return;
  }
  const label = bubbleTime(iso);
  if (label && bubble.setAttribute) {
    const today = bubbleTime(new Date().toISOString()).slice(0, 10);
    bubble.setAttribute('title', label);
    bubble.setAttribute('data-time', label.startsWith(today) ? label.slice(11, 16) : label.slice(0, 16));
  }
}

function parseJsonField(raw, fallback) {
  const trimmed = String(raw || '').trim();
  if (!trimmed) {
    return fallback;
  }
  try {
    return JSON.parse(trimmed);
  } catch (error) {
    return trimmed;
  }
}

function metaLine() {
  const parts = [];
  for (const value of arguments) {
    if (value !== null && value !== undefined && value !== '') {
      parts.push(String(value));
    }
  }
  return parts.join(' · ');
}

/* ---------- same-origin /v1/ client ---------- */

async function apiFetch(path, options) {
  if (!path.startsWith('/v1/')) {
    throw new Error('仅允许调用 /v1/ API');
  }
  const opts = options || {};
  const raw = opts.raw;
  const init = Object.assign({}, opts);
  delete init.raw;
  const response = await fetch(path, init);
  if (!response.ok) {
    let message = '请求失败（' + response.status + '）';
    try {
      const body = await response.json();
      if (body && typeof body.detail === 'string') {
        message = body.detail;
      } else if (Array.isArray(body && body.detail)) {
        message = '请求参数无效';
      }
    } catch (error) {
      // keep the generic message
    }
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }
  if (raw) {
    return response;
  }
  if (response.status === 204) return null;
  return response.json();
}

function withBusy(button, task) {
  button.disabled = true;
  return Promise.resolve()
    .then(task)
    .finally(function () {
      button.disabled = false;
    });
}

function reportError(region, error) {
  clear(region);
  region.appendChild(
    el('div', { class: 'item' }, [el('div', { class: 'meta', text: String((error && error.message) || error) })]),
  );
}
/* ---------- tab navigation ---------- */

const TABS = ['chat', 'memories', 'persona', 'events', 'tools', 'proactive', 'usage', 'knowledge'];
const DRAWER_TABS = ['memories', 'persona', 'events', 'tools', 'proactive', 'usage', 'knowledge'];
const REFRESH_ON_SHOW = {
  memories: refreshMemories,
  persona: refreshPersonaAndEmotion,
  events: null,
  tools: refreshToolsAndApprovals,
  proactive: refreshProactive,
  usage: refreshUsageAndBudget,
  knowledge: refreshKnowledge,
};

let drawerOpener;
function openSettings() {
  if (typeof chatVoice !== 'undefined') chatVoice.exit();
  const drawer = document.getElementById('settings-drawer');
  const backdrop = document.getElementById('settings-backdrop');
  if (drawer.hidden) drawerOpener = document.activeElement;
  drawer.hidden = false;
  document.querySelector('.layout').inert = true;
  backdrop.hidden = false;
  document.body.classList.add('drawer-open');
}

function closeSettings() {
  const drawer = document.getElementById('settings-drawer');
  const backdrop = document.getElementById('settings-backdrop');
  drawer.hidden = true;
  document.querySelector('.layout').inert = false;
  if (drawerOpener) drawerOpener.focus();
  drawerOpener = null;
  backdrop.hidden = true;
  document.body.classList.remove('drawer-open');
}

function activateTab(tabId) {
  if (tabId === 'chat') {
    closeSettings();
    return;
  }
  openSettings();
  for (const id of DRAWER_TABS) {
    const button = document.getElementById('tab-' + id);
    const panel = document.getElementById('panel-' + id);
    const selected = id === tabId;
    button.setAttribute('aria-selected', String(selected));
    button.tabIndex = selected ? 0 : -1;
    panel.hidden = !selected;
  }
  document.getElementById('tab-' + tabId).focus();
  document.getElementById('drawer-panels').scrollTop = 0;
  const refresher = REFRESH_ON_SHOW[tabId];
  if (refresher) {
    refresher().catch(function () {
      document.getElementById('connection-status').textContent = '刷新失败';
    });
  }
}

function initTabs() {
  const panelsContainer = document.getElementById('drawer-panels');
  for (const id of DRAWER_TABS) {
    panelsContainer.appendChild(document.getElementById('panel-' + id));
  }
  const tabs = document.getElementById('drawer-tabs');
  tabs.addEventListener('keydown', function (event) {
    const index = DRAWER_TABS.indexOf(document.activeElement.id.replace('tab-', ''));
    if (index === -1) {
      return;
    }
    let next = index;
    if (event.key === 'ArrowDown' || event.key === 'ArrowRight') {
      next = (index + 1) % DRAWER_TABS.length;
    } else if (event.key === 'ArrowUp' || event.key === 'ArrowLeft') {
      next = (index - 1 + DRAWER_TABS.length) % DRAWER_TABS.length;
    } else if (event.key === 'Home') {
      next = 0;
    } else if (event.key === 'End') {
      next = DRAWER_TABS.length - 1;
    } else {
      return;
    }
    event.preventDefault();
    const target = document.getElementById('tab-' + DRAWER_TABS[next]);
    target.focus();
    activateTab(DRAWER_TABS[next]);
  });
  for (const id of DRAWER_TABS) {
    document.getElementById('tab-' + id).addEventListener('click', function () {
      activateTab(id);
    });
  }
  document.getElementById('settings-toggle').addEventListener('click', function () {
    activateTab('persona');
  });
  document.getElementById('settings-close').addEventListener('click', closeSettings);
  document.getElementById('settings-backdrop').addEventListener('click', closeSettings);
  document.addEventListener('keydown', function (event) {
    if (event.key === 'Escape' && !document.querySelector('dialog[open]') &&
        document.getElementById('doc-modal').hidden && !document.getElementById('settings-drawer').hidden) {
      closeSettings();
    }
  });
  closeSettings();
}

/* ---------- chat tab ---------- */

const BUBBLE_DELAY_MS = 1000;
const BUBBLE_DELAY_JITTER_MS = 500;
// Safety net for a half-open upstream stream: the backend bounds each turn
// with chat_stream_deadline_seconds (default 180s); this watchdog aborts a
// turn that somehow outlives it so the typing indicator never spins forever.
const CHAT_STREAM_WATCHDOG_MS = 240000;
const MAX_ATTACHMENTS = 4;
const MAX_ATTACHMENT_BYTES = 8 * 1024 * 1024;

// Real-human cadence: each assistant bubble lands one by one with a slight
// randomized pause, and the composer shows a typing indicator meanwhile.
function bubbleDelay() {
  return BUBBLE_DELAY_MS + Math.floor(Math.random() * BUBBLE_DELAY_JITTER_MS);
}

/* ---------- attachments (image via Qwen-VL, docs via text extraction) ---------- */

function attachmentKind(file) {
  return file.type && file.type.indexOf('image/') === 0 ? 'image' : 'file';
}

function renderAttachments() {
  const container = document.getElementById('chat-attachments');
  if (!container) {
    return;
  }
  clear(container);
  const items = chatState.attachments;
  container.hidden = items.length === 0;
  items.forEach(function (item, index) {
    const chip = el('span', { class: 'attach-chip' });
    if (item.kind === 'image' && item.previewUrl) {
      chip.appendChild(el('img', {
        class: 'attach-thumb',
        src: item.previewUrl,
        alt: item.name,
      }));
    } else {
      chip.appendChild(el('span', { class: 'attach-icon', text: '📄' }));
    }
    chip.appendChild(el('span', { class: 'attach-name', text: item.name }));
    chip.appendChild(el('button', {
      class: 'attach-remove',
      type: 'button',
      title: '移除',
      text: '×',
      click: function () {
        if (item.previewUrl) URL.revokeObjectURL(item.previewUrl);
        chatState.attachments.splice(index, 1);
        renderAttachments();
      },
    }));
    container.appendChild(chip);
  });
}

function addFiles(fileList) {
  const files = Array.prototype.slice.call(fileList || []);
  for (const file of files) {
    if (chatState.attachments.length >= MAX_ATTACHMENTS) {
      appendChat('error', '最多一次上传 ' + MAX_ATTACHMENTS + ' 个附件');
      break;
    }
    if (file.size > MAX_ATTACHMENT_BYTES) {
      appendChat('error', '附件 ' + file.name + ' 超过 8MB 上限');
      continue;
    }
    const kind = attachmentKind(file);
    const item = {
      file: file,
      name: file.name || '附件',
      mime_type: file.type || (kind === 'image' ? 'image/png' : 'application/octet-stream'),
      kind: kind,
      previewUrl: kind === 'image' ? URL.createObjectURL(file) : null,
    };
    chatState.attachments.push(item);
  }
  renderAttachments();
}

function fileToBase64(file) {
  return new Promise(function (resolve, reject) {
    const reader = new FileReader();
    reader.onload = function () {
      const result = reader.result;
      if (typeof result !== 'string') {
        reject(new Error('读取文件失败'));
        return;
      }
      const comma = result.indexOf(',');
      resolve(comma === -1 ? result : result.slice(comma + 1));
    };
    reader.onerror = function () {
      reject(new Error('读取文件失败'));
    };
    reader.readAsDataURL(file);
  });
}

async function readAttachmentPayloads(attachments) {
  const payloads = [];
  for (const item of attachments) {
    const dataBase64 = await fileToBase64(item.file);
    payloads.push({
      name: item.name,
      mime_type: item.mime_type,
      data_base64: dataBase64,
    });
  }
  return payloads;
}

const chatState = {
  streaming: false,
  controller: null,
  assistantBubble: null,
  assistantBubbles: [],
  reasoningWrap: null,
  attachments: [],
  pending: '',
  finished: false,
  conversationId: null,
  adoptConversationId: false,
  newConversationPending: false,
  turnStartedAt: null,
  bubbleDue: false,
  queuedSentences: [],
  nextTail: '',
  bubbleTimer: null,
  pendingUsage: null,
  responseContext: null,
  preferenceProposal: null,
  streamEnded: false,
  watchdog: null,
  timedOut: false,
  revision: 0,
};

function looksLikeProposalJson(parsed) {
  const items = Array.isArray(parsed) ? parsed : [parsed];
  if (!items.length) {
    return false;
  }
  return items.every(function (item) {
    return item !== null && typeof item === 'object' &&
      typeof item.kind === 'string' && typeof item.content === 'string';
  });
}

function looksLikeProposalLiteral(literal) {
  return /[\{\[]\s*"kind"\s*:\s*"[A-Za-z_]+"/.test(literal) &&
    /"content"\s*:/.test(literal);
}

function stripMemoryProposalJson(text) {
  // Removes complete memory-proposal JSON literals from chat text so raw
  // model output never shows in bubbles. Incomplete literals are returned
  // as pending and stay hidden until they close (or are dropped).
  let clean = '';
  let pos = 0;
  for (;;) {
    const stray = text.slice(pos).match(/^\s*\[\s*\/?\s*memory_proposals\s*\]/);
    if (stray) {
      pos += stray[0].length;
      continue;
    }
    const relative = text.slice(pos).search(/[\{\[]\s*"kind"\s*:/);
    if (relative === -1) {
      clean += text.slice(pos);
      break;
    }
    const match = pos + relative;
    let scanStart = match;
    if (text[scanStart] === '{') {
      let j = scanStart - 1;
      while (j >= 0 && /\s/.test(text[j])) {
        j -= 1;
      }
      if (j >= 0 && (text[j] === '[' || text[j] === ',')) {
        let k = j;
        while (k >= 0 && /\s/.test(text[k])) {
          k -= 1;
        }
        if (k >= 0 && text[k] === '[') {
          scanStart = k;
        }
      }
    }
    clean += text.slice(pos, scanStart);
    pos = scanStart;
    let brace = 0;
    let bracket = 0;
    let end = -1;
    for (let i = scanStart; i < text.length; i += 1) {
      const ch = text[i];
      if (ch === '{') {
        brace += 1;
      } else if (ch === '}') {
        brace -= 1;
        if (brace === 0 && bracket === 0) {
          end = i + 1;
          break;
        }
      } else if (ch === '[') {
        bracket += 1;
      } else if (ch === ']') {
        bracket -= 1;
        if (brace === 0 && bracket === 0) {
          end = i + 1;
          break;
        }
      }
    }
    if (end === -1) {
      return { clean: clean, pending: text.slice(scanStart) };
    }
    const literal = text.slice(scanStart, end);
    let parsed = null;
    try {
      parsed = JSON.parse(literal);
    } catch (err) {
      parsed = null;
    }
    if ((parsed !== null && looksLikeProposalJson(parsed)) ||
        (parsed === null && looksLikeProposalLiteral(literal))) {
      clean = clean.replace(/\[\s*\/?\s*memory_proposals\s*\]\s*$/, '');
      pos = end;
      continue;
    }
    clean += literal;
    pos = end;
  }
  clean = clean.replace(/\n{3,}/g, '\n\n');
  return { clean: clean, pending: '' };
}

function appendChat(kind, text, timeIso, message = {}) {
  const log = document.getElementById('chat-log');
  if (kind === 'user') {
    const bubble = el('div', { class: 'turn user', text: String(text) });
    if (message.id) {
      bubble.id = 'chat-source-' + message.id;
      bubble.tabIndex = -1;
    }
    attachBubbleTime(bubble, timeIso);
    log.appendChild(bubble);
    log.scrollTop = log.scrollHeight;
    return bubble;
  }
  if (kind === 'assistant') {
    const clean = stripMemoryProposalJson(String(text)).clean;
    const parts = splitSentences(clean);
    let first = null;
    let last = null;
    for (const part of parts) {
      if (!part) {
        continue;
      }
      last = el('div', { class: 'turn assistant', text: part });
      if (!first) {
        first = last;
      }
      log.appendChild(last);
    }
    if (!last) {
      last = el('div', { class: 'turn assistant', text: '' });
      first = last;
      log.appendChild(last);
    }
    attachBubbleTime(first, timeIso);
    renderTurnControls(clean, message.response_context, null, false);
    log.scrollTop = log.scrollHeight;
    return last;
  }
  const turn = el('div', { class: 'turn ' + kind, text: text });
  log.appendChild(turn);
  log.scrollTop = log.scrollHeight;
  return turn;
}

function countUnclosedCodeFences(text) {
  const fences = text.match(/```/g);
  return fences !== null && fences.length % 2 === 1;
}

function findCutPoint(text) {
  if (!text) {
    return 0;
  }
  if (countUnclosedCodeFences(text)) {
    return 0;
  }
  const length = text.length;
  let soft = 0;
  for (let i = 0; i < length; i += 1) {
    const ch = text[i];
    if (ch === '\n') {
      return i + 1;
    }
    if (ch === '。' || ch === '！' || ch === '？' || ch === '；' || ch === '!' || ch === '?' || ch === ';') {
      return i + 1;
    }
    if (ch === '…') {
      if (i + 1 >= length) {
        break;
      }
      if (text[i + 1] === '…') {
        if (i + 2 < length && '。！？；!?;'.indexOf(text[i + 2]) !== -1) {
          return i + 3;
        }
        return i + 2;
      }
      return i + 1;
    }
    if (ch === '.') {
      const next = i + 1 < length ? text[i + 1] : '';
      if (next && (next === ' ' || next === '\n' || next === '\t')) {
        return i + 1;
      }
      if (!next) {
        break;
      }
    }
    if (i >= 80 && !soft && (ch === '，' || ch === ',' || ch === '、' || ch === ' ')) {
      soft = i + 1;
    }
  }
  if (length >= 240 && soft > 0) {
    return soft;
  }
  return 0;
}

function splitSentences(text) {
  const parts = [];
  const chunks = text.split(/```/);
  for (let i = 0; i < chunks.length; i += 1) {
    if (i % 2 === 1) {
      parts.push('```' + chunks[i] + '```');
      continue;
    }
    let rest = chunks[i];
    for (;;) {
      const cut = findCutPoint(rest);
      if (cut <= 0) {
        break;
      }
      const part = rest.slice(0, cut).trim();
      rest = rest.slice(cut);
      if (part) {
        parts.push(part);
      }
    }
    if (rest.trim()) {
      parts.push(rest.trim());
    }
  }
  return parts.filter(Boolean);
}

function appendChatDelta(text, channel) {
  const log = document.getElementById('chat-log');
  if (channel === 'reasoning') {
    // Claude-style collapsible thinking: a single "深度思考" header that
    // expands into the full reasoning trace, instead of dumping a wall of
    // italic text into the conversation. Each turn gets its own block.
    let wrap = chatState.reasoningWrap;
    if (!wrap) {
      wrap = el('div', { class: 'reasoning-wrap' });
      const toggle = el('button', {
        class: 'reasoning-toggle',
        type: 'button',
        'aria-expanded': 'false',
      }, [
        el('span', { class: 'reasoning-chevron', text: '▸' }),
        el('span', { class: 'reasoning-label', text: '深度思考中…' }),
      ]);
      const body = el('div', { class: 'reasoning-body', hidden: true });
      toggle.addEventListener('click', function () {
        const expanded = toggle.getAttribute('aria-expanded') === 'true';
        toggle.setAttribute('aria-expanded', String(!expanded));
        body.hidden = expanded;
        toggle.querySelector('.reasoning-chevron').textContent = expanded ? '▸' : '▾';
      });
      wrap.appendChild(toggle);
      wrap.appendChild(body);
      log.appendChild(wrap);
      chatState.reasoningWrap = wrap;
    }
    const body = wrap.querySelector('.reasoning-body');
    body.textContent += text;
    log.scrollTop = log.scrollHeight;
    return;
  }
  chatState.pending = (chatState.pending || '') + text;
  const stripped = stripMemoryProposalJson(chatState.pending);
  let pendingText = stripped.clean;
  let emitted = false;
  for (;;) {
    const cut = findCutPoint(pendingText);
    if (cut <= 0) {
      break;
    }
    const sentence = pendingText.slice(0, cut).trim();
    pendingText = pendingText.slice(cut);
    if (sentence) {
      // A complete sentence supersedes any half-typed tail before it.
      chatState.nextTail = '';
      chatState.queuedSentences.push(sentence);
      emitted = true;
    }
  }
  // Keep the un-emitted remainder (partial sentence plus any incomplete
  // memory-proposal literal) so the next chunk continues the same sentence
  // instead of replacing it. Without this, token-level deltas left only the
  // last punctuation in the bubble (e.g. a lone "?" or "?").
  chatState.pending = pendingText + stripped.pending;
  const tail = pendingText.trim();
  chatState.nextTail = tail;
  if (emitted || chatState.bubbleDue) {
    chatState.bubbleDue = true;
    scheduleBubble();
  }
  log.scrollTop = log.scrollHeight;
}

function createAssistantBubble(text) {
  const log = document.getElementById('chat-log');
  const bubble = el('div', { class: 'turn assistant', text: text });
  log.appendChild(bubble);
  chatState.assistantBubble = bubble;
  chatState.assistantBubbles.push(bubble);
  log.scrollTop = log.scrollHeight;
  return bubble;
}

function showTypingIndicator() {
  const indicator = document.getElementById('chat-typing');
  if (indicator) {
    indicator.hidden = false;
  }
}

function hideTypingIndicator() {
  const indicator = document.getElementById('chat-typing');
  if (indicator) {
    indicator.hidden = true;
  }
}

function scheduleBubble() {
  if (chatState.bubbleTimer !== null) {
    return;
  }
  showTypingIndicator();
  chatState.bubbleTimer = window.setTimeout(function () {
    chatState.bubbleTimer = null;
    let content = '';
    if (chatState.queuedSentences.length) {
      content = chatState.queuedSentences.shift();
    } else if (chatState.streamEnded && chatState.nextTail) {
      content = chatState.nextTail;
      chatState.nextTail = '';
    }
    if (content) {
      const firstBubble = chatState.assistantBubble === null;
      const bubble = createAssistantBubble(content);
      if (firstBubble) {
        attachBubbleTime(bubble, chatState.turnStartedAt);
      }
    }
    if (chatState.queuedSentences.length || (chatState.streamEnded && chatState.nextTail)) {
      scheduleBubble();
    } else {
      chatState.bubbleDue = false;
      cleanupAssistantBubbles();
      finishBubbleQueue();
    }
  }, bubbleDelay());
}

function flushPendingBubbles() {
  if (chatState.bubbleTimer !== null) {
    window.clearTimeout(chatState.bubbleTimer);
    chatState.bubbleTimer = null;
  }
  let firstFlush = chatState.assistantBubble === null;
  while (chatState.queuedSentences.length) {
    const bubble = createAssistantBubble(chatState.queuedSentences.shift());
    if (firstFlush) {
      attachBubbleTime(bubble, chatState.turnStartedAt);
      firstFlush = false;
    }
  }
  if (chatState.nextTail) {
    const bubble = createAssistantBubble(chatState.nextTail);
    if (firstFlush) {
      attachBubbleTime(bubble, chatState.turnStartedAt);
    }
    chatState.nextTail = '';
  }
  chatState.bubbleDue = false;
  hideTypingIndicator();
}

function cleanupAssistantBubbles() {
  const remaining = [];
  for (const bubble of chatState.assistantBubbles) {
    const stripped = stripMemoryProposalJson(bubble.textContent);
    bubble.textContent = stripped.clean.trim();
    if (!bubble.textContent ||
        bubble.textContent.startsWith('[memory_proposals]')) {
      bubble.remove();
    } else {
      remaining.push(bubble);
    }
  }
  chatState.assistantBubbles = remaining;
  chatState.assistantBubble = remaining.length ? remaining[remaining.length - 1] : null;
}

function finishBubbleQueue(autoRead = true) {
  hideTypingIndicator();
  if (!chatState.streamEnded) return;
  chatState.streamEnded = false;
  const text = chatState.assistantBubbles.map((bubble) => bubble.textContent).join('\n');
  if (text || chatState.responseContext || chatState.preferenceProposal) {
    renderTurnControls(text, chatState.responseContext, chatState.preferenceProposal, autoRead);
  }
  chatState.responseContext = null;
  chatState.preferenceProposal = null;
  if (chatState.pendingUsage) {
    appendChat('status', chatState.pendingUsage);
    chatState.pendingUsage = null;
  }
}

function finalizeReasoning() {
  const wrap = chatState.reasoningWrap;
  if (!wrap) {
    return;
  }
  const label = wrap.querySelector('.reasoning-label');
  if (label && label.textContent === '深度思考中…') {
    label.textContent = '深度思考';
  }
}

function finalizeAssistantStream() {
  chatState.streamEnded = true;
  chatState.pending = '';
  if (chatState.queuedSentences.length || chatState.nextTail) {
    // Keep releasing queued bubbles at the human cadence instead of
    // dumping them all at once when the stream ends.
    scheduleBubble();
    return;
  }
  cleanupAssistantBubbles();
  finishBubbleQueue();
}

const RESPONSE_STYLE_LABELS = {
  auto: '自动',
  balanced: '自然回应',
  listen: '先听我说',
  reflect: '一起理清',
  plan: '帮我想下一步',
};

const RESPONSE_SOURCE_LABELS = {
  explicit: '本轮选择',
  preference: '已确认的偏好',
  default: '自动选择',
};

async function showMemorySource(memoryId, opener, revised = false) {
  const controller = new AbortController();
  const title = el('h2', { id: 'memory-source-heading', class: 'curve-modal-title', text: '记忆来源' });
  const close = el('button', { type: 'button', text: '关闭', autofocus: '' });
  const status = el('p', { class: 'meta', role: 'status', text: '正在读取原消息…' });
  const body = el('div');
  const dialog = el('dialog', {
    class: 'curve-modal-panel memory-source-dialog',
    'aria-labelledby': 'memory-source-heading',
  }, [el('div', { class: 'curve-modal-head' }, [close]), title, status, body]);
  close.addEventListener('click', () => dialog.close());
  dialog.addEventListener('close', function () {
    controller.abort();
    dialog.remove();
    if (opener.isConnected) opener.focus();
  }, { once: true });
  document.body.appendChild(dialog);
  dialog.showModal();
  try {
    const source = await apiFetch('/v1/memories/' + encodeURIComponent(memoryId) + '/source', {
      signal: controller.signal,
    });
    if (!dialog.open) return;
    status.textContent = metaLine(revised ? '修订前的原话' : '来自聊天', bubbleTime(source.client_at), resolvedTimezone());
    body.appendChild(el('pre', { class: 'doc-text', text: source.content }));
  } catch (error) {
    if (!dialog.open) return;
    status.textContent = error.status === 404
      ? '这条记忆的原消息已无法查看。'
      : '暂时无法读取原消息，可以关闭后重试。';
  }
}

function updateMemoryReferences(id, status) {
  for (const entry of document.querySelectorAll('.turn-context [data-memory-id]')) {
    if (entry.dataset.memoryId !== id) continue;
    if (status === 'deleted') {
      entry.textContent = '这条记忆已删除';
    } else {
      entry.querySelectorAll('.mark-outdated, .revise-inline').forEach(button => button.remove());
      const flag = entry.querySelector('.memory-state');
      if (flag) flag.textContent = status === 'archived' ? '现已归档' : '旧版已停用';
    }
  }
}

const memoryReasons = {
  lexical: '关键词匹配', semantic: '语义相近', hybrid: '关键词与语义匹配',
  preference: '默认回应偏好', recall: '相关记忆',
};
const memoryOrigins = {
  same_chat: '本次对话', other_chat: '另一段对话', revision: '修订版本', library: '记忆库',
};
const continuityLabels = {
  revisit: '轻提相关经历，先听你说现在的感受。',
  historical: '旧经历只作过去的背景，以这次描述为准。',
  fresh_start: '这轮不翻旧记忆。仍保留最近的聊天，也可以记录新内容。',
  update: '近况有变化，按你这次的说法回应。',
  task: '先完成这次任务，暂不沿用默认回应偏好。',
};

function memoryTime(label, iso) {
  const stamp = bubbleTime(iso);
  if (!stamp) return null;
  return el('time', {
    datetime: iso, title: stamp + ' · ' + resolvedTimezone(),
    text: label + ' ' + stamp.slice(0, 16),
  });
}

async function reviseMemory(item, button, onUpdated) {
  const content = await editMemory(item.content);
  if (!content?.trim() || !button.isConnected) return;
  return onUpdated(button, () => apiFetch('/v1/memories/' + encodeURIComponent(item.id) + '/revise', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ content: content.trim() }),
  }));
}

function renderTraceItem(item) {
  const state = item.status === 'archived' ? '现已归档' : item.status === 'superseded' ? '旧版已停用' : '';
  const buttons = el('div', { class: 'trace-buttons' });
  const message = el('span', { role: 'status' });
  if (item.source_message_id && item.content != null) {
    buttons.appendChild(el('button', {
      type: 'button', text: '查看原消息',
      click: function () { showMemorySource(item.id, this, item.origin === 'revision'); },
    }));
  }
  if (item.id && item.content && (!item.status || item.status === 'confirmed')) {
    if (item.reason !== 'preference' && item.reason) {
      buttons.appendChild(el('button', {
        type: 'button', class: 'revise-inline', text: '修订',
        click: function () {
          return reviseMemory(item, this, async (button, request) => {
            try {
              await withBusy(button, request);
              updateMemoryReferences(item.id, 'superseded');
              selectedHeat = '';
              document.getElementById('mem-filter-form').reset();
              document.getElementById('mem-status').value = 'proposed';
              document.getElementById('mem-filters').hidden = false;
              document.getElementById('mem-refine').setAttribute('aria-expanded', 'true');
              document.getElementById('mem-feedback').textContent = '旧版本已停用，请确认新内容。';
              activateTab('memories');
            } catch (error) {
              message.textContent = error.message || '修订失败，请重试。';
            }
          });
        },
      }));
    }
    buttons.appendChild(el('button', {
      class: 'mark-outdated', type: 'button', text: '标为过时', title: '归档后不再用于后续记忆检索',
      click: async function () {
        if (!window.confirm('归档这条记忆？后续不会再从记忆库召回。')) return;
        try {
          await withBusy(this, () => apiFetch('/v1/memories/' + encodeURIComponent(item.id) + '/archive', { method: 'POST' }));
          updateMemoryReferences(item.id, 'archived');
        } catch {
          this.textContent = '归档失败，重试';
        }
      },
    }));
  }
  return el('li', { 'data-memory-id': item.id }, [
    el('div', { class: 'trace-meta' }, [
      el('span', { text: metaLine(memoryOrigins[item.origin], memoryReasons[item.reason]) }),
      el('span', { class: 'memory-state', text: state }),
    ]),
    el('div', { class: 'trace-text', text: item.content ?? '这条记忆当前不可查看' }),
    el('div', { class: 'trace-meta' }, [
      memoryTime('记录于', item.created_at),
      item.heat_before ? el('span', { class: 'heat-label ' + item.heat_before, text: '带入前为' + heatLabels[item.heat_before] }) : null,
    ]),
    buttons, message,
  ]);
}

function renderResponseContext(context) {
  const style = RESPONSE_STYLE_LABELS[context.response_style] || RESPONSE_STYLE_LABELS.balanced;
  const source = RESPONSE_SOURCE_LABELS[context.response_style_source] || '';
  const demo = Boolean(document.querySelector('.app-brand small'));
  const destination = demo ? '本机脚本' :
    context.trust === 'local' ? '本地模型' : '云端模型';
  const used = Array.isArray(context.memories) ? context.memories : [];
  const silent = context.memory_mode === 'silent';
  const label = silent ? '记忆已暂停' : used.length ? '带入 ' + used.length + ' 条记忆' : '本轮详情';
  const note = silent ? '本轮暂停读写记忆，聊天记录仍保留。' :
    used.length ? '这些记忆进入了本轮上下文。' : '本轮未带入记忆。';
  const details = el('details', { class: 'turn-context' }, [
    el('summary', { text: style + ' · ' + label }),
    el('div', { class: 'trace-body' }, [
      el('p', { class: 'turn-context-route', text: metaLine(destination, demo ? '' : context.model_id, source) }),
      context.continuity ? el('p', { class: 'continuity-note', text: continuityLabels[context.continuity] }) : null,
      el('p', { text: note }),
      used.length ? el('ul', {}, used.map(renderTraceItem)) : null,
      el('div', { class: 'trace-footer' }, [
        el('button', { type: 'button', text: '查看记忆库', click: openAllMemories }),
        context.usageLabel ? el('span', { text: context.usageLabel }) : null,
      ]),
    ]),
  ]);
  details.addEventListener('toggle', () => {
    if (details.open) details.scrollIntoView({ block: 'nearest' });
  });
  return details;
}

function renderPreferenceProposal(memory) {
  const style = RESPONSE_STYLE_LABELS[memory.style];
  const visibility = memory.privacy === 'cloud' ? '本地和云端回复均可使用' : '仅在本地模型回复时生效';
  const status = el('p', { role: 'status' });
  const actions = el('div', { class: 'turn-memory-actions' });
  const dismiss = el('button', { type: 'button', text: '仅本轮', click: () => submit('archive') });
  const confirm = el('button', { type: 'button', text: '保存为默认', click: () => submit('confirm') });
  actions.append(dismiss, confirm);

  async function submit(action) {
    dismiss.disabled = true;
    confirm.disabled = true;
    status.textContent = '';
    try {
      await apiFetch('/v1/memories/' + encodeURIComponent(memory.id) + '/' + action, { method: 'POST' });
      clear(actions);
      status.textContent = action === 'confirm' ? '已保存为默认 · ' + visibility : '本轮选择已使用，默认偏好保持不变。';
    } catch (error) {
      dismiss.disabled = false;
      confirm.disabled = false;
      status.textContent = error.message || '未能更新偏好，可以重试。';
    }
  }

  return el('section', { class: 'turn-memory', 'aria-label': '确认回应偏好' }, [
    el('p', { class: 'turn-memory-title', text: style ? '以后默认「' + style + '」？' : '记住这个回应偏好？' }),
    el('p', { class: 'turn-memory-scope', text: visibility }),
    actions,
    status,
  ]);
}

function renderTurnControls(text, context, memory, autoRead) {
  const read = typeof chatVoice === 'undefined' ? null : chatVoice.makeReadButton(text);
  if (!context && !memory && !read) return;
  const log = document.getElementById('chat-log');
  const actions = el('div', { class: 'turn-actions' }, [
    context ? renderResponseContext(context) : null,
    read,
    memory ? renderPreferenceProposal(memory) : null,
  ]);
  log.appendChild(actions);
  log.scrollTop = log.scrollHeight;
  if (autoRead && read) chatVoice.readAutomatically(text, read);
}

function syncResponseStyle() {
  const style = document.getElementById('response-style');
  const remember = document.getElementById('response-style-remember');
  const privacy = document.getElementById('response-style-privacy');
  if (!style || !remember) return;
  const caption = document.getElementById('style-caption');
  if (caption) caption.textContent = style.value === 'auto' ? '自然回应' : RESPONSE_STYLE_LABELS[style.value];
  remember.hidden = style.value === 'auto' || Boolean(document.getElementById('memory-silent')?.checked);
  if (remember.hidden) remember.setAttribute('aria-pressed', 'false');
  if (privacy) {
    privacy.hidden = remember.getAttribute('aria-pressed') !== 'true';
    if (privacy.hidden) privacy.value = 'private_local';
  }
}

function resetResponseStyle() {
  const style = document.getElementById('response-style');
  const remember = document.getElementById('response-style-remember');
  if (style) style.value = 'auto';
  if (remember) remember.setAttribute('aria-pressed', 'false');
  syncResponseStyle();
}

function initResponseStyle() {
  const style = document.getElementById('response-style');
  const remember = document.getElementById('response-style-remember');
  if (!style || !remember) return;
  style.addEventListener('change', function () {
    remember.setAttribute('aria-pressed', 'false');
    syncResponseStyle();
  });
  remember.addEventListener('click', function () {
    const active = remember.getAttribute('aria-pressed') === 'true';
    remember.setAttribute('aria-pressed', String(!active));
    syncResponseStyle();
  });
  resetResponseStyle();
}

function addResponseStyle(body) {
  const select = document.getElementById('response-style');
  if (!select || select.value === 'auto') return;
  body.response_style = select.value;
  const remember = document.getElementById('response-style-remember');
  if (remember && remember.getAttribute('aria-pressed') === 'true') {
    const privacy = document.getElementById('response-style-privacy');
    body.memory_preference = {
      style: select.value,
      privacy: privacy && privacy.value === 'cloud' ? 'cloud' : 'private_local',
    };
  }
  resetResponseStyle();
}

function onChatEvent(name, payload) {
  const status = document.getElementById('chat-status');
  if (name === 'route') {
    status.textContent = '路由：' + payload.provider + ' / ' + payload.model + '（' + payload.trust + '）';
  } else if (name === 'response_context') {
    chatState.responseContext = payload;
  } else if (name === 'response_preference_proposed') {
    chatState.preferenceProposal = payload.memory || null;
  } else if (name === 'delta') {
    appendChatDelta(payload.text || '', payload.channel || 'content');
  } else if (name === 'tool_status') {
    appendChat('status', '工具 ' + (payload.name || payload.id || '') + '：' + payload.status);
  } else if (name === 'memory_proposal') {
    const count = Array.isArray(payload.proposals) ? payload.proposals.length : 0;
    appendChat('status', '生成 ' + count + ' 条记忆建议');
  } else if (name === 'memory_saved') {
    const saved = Array.isArray(payload.saved) ? payload.saved : [];
    const counts = { long: 0, medium: 0, short: 0 };
    for (const item of saved) {
      if (counts[item.tier] !== undefined) {
        counts[item.tier] += 1;
      }
    }
    let text = '已自动保存 ' + saved.length + ' 条记忆';
    const parts = [];
    if (counts.long > 0) parts.push('长期 ' + counts.long);
    if (counts.medium > 0) parts.push('中期 ' + counts.medium);
    if (counts.short > 0) parts.push('短期 ' + counts.short);
    if (parts.length > 0) text += '（' + parts.join('，') + '）';
    const notice = appendChat('status', text);
    notice.appendChild(el('button', { class: 'view-saved', type: 'button', text: '查看记忆', click: openAllMemories }));
  } else if (name === 'reminder_scheduled') {
    const job = payload.job || {};
    let text = '⏰ 已设置提醒';
    const title = job.title || '';
    if (title) {
      text += '：' + title;
    } else if (job.content) {
      text += '：' + job.content;
    }
    if (job.content && job.content !== title) {
      text += '（' + job.content + '）';
    }
    if (job.next_run_at) {
      const when = new Date(job.next_run_at);
      if (!isNaN(when.getTime())) {
        text += ' · ' + bubbleTime(job.next_run_at) + ' 触发';
      }
    }
    appendChat('status', text);
  } else if (name === 'usage') {
    let text = '本次用量：' + (payload.total_tokens !== undefined ? payload.total_tokens : '?') + ' tokens';
    if (payload.cost_cny !== undefined) {
      text += ' · 费用 ¥' + payload.cost_cny;
    }
    if (payload.soft_limit_warning) {
      text += '（已接近软上限）';
    }
    const hit = payload.cache_hit_input_tokens;
    const input = hit + payload.cache_miss_input_tokens;
    if (Number.isFinite(input) && input > 0 && Number.isFinite(hit)) {
      text += ' · 输入缓存命中 ' + (100 * hit / input).toFixed(1) + '%';
    }
    if (chatState.responseContext) chatState.responseContext.usageLabel = text;
    if (!chatState.responseContext || payload.soft_limit_warning) chatState.pendingUsage = text;
  } else if (name === 'done') {
    chatState.finished = true;
    finalizeReasoning();
    // The usage line is appended by finishBubbleQueue once every queued
    // bubble has been released at the human cadence.
    finalizeAssistantStream();
    status.textContent = '完成';
    if (payload.conversation_id) {
      chatState.conversationId = payload.conversation_id;
      // Only a turn that created a brand-new conversation may claim the
      // shared cookie; otherwise a stale tab would overwrite the newest
      // conversation id and the next page load would restore an old chat.
      if (chatState.adoptConversationId) {
        chatState.adoptConversationId = false;
        writeConversationId(payload.conversation_id);
      }
    }
  } else if (name === 'error') {
    chatState.finished = true;
    finalizeReasoning();
    chatState.pendingUsage = null;
    flushPendingBubbles();
    cleanupAssistantBubbles();
    appendChat('error', '出错了：' + ((payload.error && payload.error.message) || '未知错误'));
  } else if (name === 'attachment_status') {
    appendChat('status', payload.text || '附件已处理');
  } else {
    appendChat('status', '收到未知事件，已忽略');
  }
}

async function sendChat() {
  if (chatState.streaming) {
    return;
  }
  const messageInput = document.getElementById('chat-message');
  const rawMessage = messageInput.value;
  const message = rawMessage.trim();
  const attachments = chatState.attachments.slice();
  if (!message && attachments.length === 0) {
    return;
  }
  const sendButton = document.getElementById('chat-send');
  const cancelButton = document.getElementById('chat-cancel');
  const silent = document.getElementById('memory-silent').checked;
  document.querySelector('.chat-options').open = false;
  const revision = ++chatState.revision;
  chatState.streaming = true;
  sendButton.disabled = true;
  const hadSuccessfulTurn = chatState.streamEnded;
  flushPendingBubbles();
  if (hadSuccessfulTurn) {
    cleanupAssistantBubbles();
    // A new turn takes priority over automatic reading of the previous reply.
    finishBubbleQueue(false);
  }
  if (typeof chatVoice !== 'undefined') {
    chatVoice.beforeSend();
  }
  // Read attachments up-front so a read failure never leaves a half-sent turn.
  let attachmentPayloads = [];
  if (attachments.length) {
    try {
      attachmentPayloads = await readAttachmentPayloads(attachments);
    } catch (error) {
      if (revision !== chatState.revision) return;
      chatState.streaming = false;
      sendButton.disabled = false;
      appendChat('error', '附件读取失败：' + ((error && error.message) || '未知错误'));
      return;
    }
  }
  if (revision !== chatState.revision) return;
  resetTurnPresentation();
  chatState.finished = false;
  cancelButton.disabled = false;
  const sentAt = nowIso();
  chatState.turnStartedAt = sentAt;
  appendChat('user', message, sentAt);
  if (messageInput.value === rawMessage) {
    messageInput.value = '';
    messageInput.style.height = 'auto';
  }
  const controller = new AbortController();
  chatState.controller = controller;
  chatState.timedOut = false;
  chatState.watchdog = window.setTimeout(function () {
    chatState.timedOut = true;
    controller.abort();
  }, CHAT_STREAM_WATCHDOG_MS);
  // Remember whether this turn starts a new conversation so the done
  // event can decide whether it may claim the shared restore cookie.
  chatState.adoptConversationId = !chatState.conversationId;
  const body = {
    message: message,
    client_at: sentAt,
    timezone: resolvedTimezone(),
    cloud_allowed: true,
    conversation_id: chatState.conversationId,
    new_conversation: chatState.newConversationPending,
  };
  addResponseStyle(body);
  if (silent) {
    body.memory_mode = 'silent';
    delete body.memory_preference;
  }
  if (attachmentPayloads.length) {
    body.attachments = attachmentPayloads;
  }
  // Attachments are consumed at send time; the chips vanish once the payload
  // is captured so a failed turn never silently re-sends the same files.
  chatState.attachments = chatState.attachments.filter((item) => !attachments.includes(item));
  attachments.forEach((item) => {
    if (item.previewUrl) URL.revokeObjectURL(item.previewUrl);
  });
  renderAttachments();
  chatState.newConversationPending = false;
  const mode = document.getElementById('chat-mode').value;
  const complexity = document.getElementById('chat-complexity').value;
  if (mode) {
    body.mode = mode;
  }
  if (complexity) {
    body.complexity = complexity;
  }
  if (document.getElementById('chat-thinking').checked) {
    body.thinking = true;
    // Bind the visible "深度思考" toggle to the provider's reasoning depth
    // so it is not a "假思考" no-op: without this the DeepSeek request would
    // only set thinking:{type:"enabled"} and leave reasoning_effort unset,
    // falling back to the provider default rather than the user's intent.
    body.reasoning_effort = 'high';
  }
  try {
    const response = await apiFetch('/v1/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: controller.signal,
      raw: true,
    });
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    const parser = createSSEParser(function (name, payload) {
      if (revision === chatState.revision) onChatEvent(name, payload);
    });
    for (;;) {
      const step = await reader.read();
      if (step.done) {
        break;
      }
      parser.feed(decoder.decode(step.value, { stream: true }));
    }
    parser.flush();
    if (revision !== chatState.revision) return;
    if (!chatState.finished) {
      flushPendingBubbles();
      cleanupAssistantBubbles();
      appendChat('status', '连接中断，回复不完整');
    }
  } catch (error) {
    if (revision !== chatState.revision) return;
    if (error && error.name === 'AbortError') {
      flushPendingBubbles();
      cleanupAssistantBubbles();
      if (chatState.timedOut) {
        appendChat('error', '回复超时，请重试。');
      } else {
        appendChat('status', '已取消，当前回复未完成');
      }
    } else {
      appendChat('error', '请求失败：' + ((error && error.message) || '未知错误'));
    }
  } finally {
    if (revision === chatState.revision) resetChatConnection();
  }
}

function resetChatConnection() {
  chatState.streaming = false;
  chatState.controller = null;
  if (chatState.watchdog !== null) {
    window.clearTimeout(chatState.watchdog);
    chatState.watchdog = null;
  }
  chatState.adoptConversationId = false;
  document.getElementById('chat-send').disabled = false;
  document.getElementById('chat-cancel').disabled = true;
}

function cancelChat() {
  if (chatState.controller) {
    chatState.controller.abort();
  }
  if (typeof chatVoice !== 'undefined') {
    chatVoice.exit();
  }
}

// Cookies are shared across ports. A temporary demo must not claim the personal chat.
const CONVERSATION_COOKIE = document.querySelector('.app-brand small')
  ? 'mychat_demo_' + location.port : 'mychat_conversation';

function readConversationId() {
  const prefix = CONVERSATION_COOKIE + '=';
  const parts = document.cookie.split(';');
  for (const part of parts) {
    const trimmed = part.trim();
    if (trimmed.indexOf(prefix) === 0) {
      return decodeURIComponent(trimmed.slice(prefix.length));
    }
  }
  return null;
}

function writeConversationId(value) {
  document.cookie = CONVERSATION_COOKIE + '=' + encodeURIComponent(value) +
    '; max-age=31536000; path=/; SameSite=Lax';
}

function clearConversationId() {
  document.cookie = CONVERSATION_COOKIE + '=; max-age=0; path=/; SameSite=Lax';
}

function resetTurnPresentation() {
  if (chatState.bubbleTimer !== null) {
    window.clearTimeout(chatState.bubbleTimer);
    chatState.bubbleTimer = null;
  }
  chatState.assistantBubble = null;
  chatState.assistantBubbles = [];
  chatState.reasoningWrap = null;
  chatState.pending = '';
  chatState.turnStartedAt = null;
  chatState.bubbleDue = false;
  chatState.queuedSentences = [];
  chatState.nextTail = '';
  chatState.pendingUsage = null;
  chatState.responseContext = null;
  chatState.preferenceProposal = null;
  chatState.streamEnded = false;
  hideTypingIndicator();
}

function clearChatLog() {
  clear(document.getElementById('chat-log'));
  resetTurnPresentation();
}

async function restoreChat() {
  // A reload must never inherit a stale "thinking" state from a previous
  // page session (e.g. a turn that was still streaming when the page was
  // closed): reset the streaming bookkeeping and typing indicator first.
  resetTurnPresentation();
  const revision = chatState.revision;
  let saved = readConversationId();
  const url = saved
    ? '/v1/chat/history?conversation_id=' + encodeURIComponent(saved)
    : '/v1/chat/history/latest';
  try {
    let payload;
    try {
      payload = await apiFetch(url);
    } catch (error) {
      if (!saved || error.status !== 404 || !document.querySelector('.app-brand small')) throw error;
      if (revision !== chatState.revision || readConversationId() !== saved) return;
      clearConversationId();
      saved = null;
      payload = await apiFetch('/v1/chat/history/latest');
    }
    if (revision !== chatState.revision) return;
    const conversationId = saved || (payload.conversation && payload.conversation.id);
    if (!conversationId) {
      return;
    }
    chatState.conversationId = conversationId;
    const messages = Array.isArray(payload.messages) ? payload.messages : [];
    for (const item of messages) {
      if (item.role === 'user') {
        appendChat('user', item.content || '', item.client_at, item);
      } else if (item.role === 'assistant') {
        appendChat('assistant', item.content || '', item.client_at, item);
      }
    }
    const status = document.getElementById('chat-status');
    if (messages.length > 0) {
      status.textContent = '已恢复最近对话（' + messages.length + ' 条消息）';
    }
    const log = document.getElementById('chat-log');
    log.scrollTop = log.scrollHeight;
  } catch (error) {
    if (revision !== chatState.revision) return;
    // Only a permanent miss (404) may drop the saved conversation id; a
    // transient failure must not destroy the restore link.
    if (error && error.status === 404 && saved && readConversationId() === saved) {
      clearConversationId();
    }
    chatState.conversationId = null;
  }
}

function newChat() {
  chatState.revision += 1;
  cancelChat();
  resetChatConnection();
  chatState.conversationId = null;
  chatState.adoptConversationId = false;
  chatState.newConversationPending = true;
  clearConversationId();
  clearChatLog();
  const status = document.getElementById('chat-status');
  status.textContent = '新对话';
  resetResponseStyle();
  const messageBox = document.getElementById('chat-message');
  messageBox.focus();
}

function initChat() {
  const light = document.getElementById('light-toggle');
  const silent = document.getElementById('memory-silent');
  const indicator = document.getElementById('silent-indicator');
  const options = document.querySelector('.chat-options');
  initAppearance(light);
  function syncSilent() {
    indicator.hidden = !silent.checked;
    document.getElementById('silent-note').hidden = !silent.checked;
    syncResponseStyle();
  }
  silent.addEventListener('change', syncSilent);
  indicator.addEventListener('click', function () {
    silent.checked = false;
    syncSilent();
  });
  syncSilent();
  document.addEventListener('click', function (event) {
    if (!options.contains(event.target)) options.open = false;
  });
  document.addEventListener('keydown', function (event) {
    if (event.key === 'Escape' && options.open) {
      options.open = false;
      options.querySelector('summary').focus();
    }
  });
  document.getElementById('chat-form').addEventListener('submit', function (event) {
    event.preventDefault();
    sendChat();
  });
  document.getElementById('chat-new').addEventListener('click', newChat);
  document.getElementById('chat-cancel').addEventListener('click', cancelChat);
  initResponseStyle();
  if (typeof chatVoice !== 'undefined') chatVoice.init();
  const attachButton = document.getElementById('chat-attach');
  const fileInput = document.getElementById('chat-file-input');
  if (attachButton && fileInput) {
    attachButton.addEventListener('click', function () {
      fileInput.click();
    });
    fileInput.addEventListener('change', function () {
      addFiles(fileInput.files);
      fileInput.value = '';
    });
  }
  document.getElementById('chat-lookup').addEventListener('click', openAllMemories);
  const remindersToggle = document.getElementById('chat-reminders');
  if (remindersToggle) {
    remindersToggle.addEventListener('click', function () {
      toggleChatReminders();
    });
  }
  const messageBox = document.getElementById('chat-message');
  const autoGrow = function () {
    messageBox.style.height = 'auto';
    messageBox.style.height = Math.min(messageBox.scrollHeight, 180) + 'px';
  };
  messageBox.addEventListener('input', autoGrow);
  messageBox.addEventListener('keydown', function (event) {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
      event.preventDefault();
      document.getElementById('chat-form').requestSubmit();
    }
  });
  window.addEventListener('resize', autoGrow);
  restoreChat();
}
/* ---------- memories and profile tab ---------- */

function editMemory(content) {
  return new Promise(function (resolve) {
    const input = el('textarea', { rows: '4', 'aria-label': '修订内容', required: '' });
    input.value = content;
    const dialog = el('dialog', { class: 'memory-source-dialog curve-modal-panel', 'aria-label': '修订记忆' }, [
      el('form', { method: 'dialog' }, [
        el('h2', { text: '修订记忆' }), input,
        el('p', { text: '提交后旧版本停用，新内容需要再次确认。' }),
        el('button', { value: 'cancel', text: '取消', formnovalidate: '' }),
        el('button', { value: 'save', text: '提交修订', class: 'primary' }),
      ]),
    ]);
    dialog.addEventListener('close', function () {
      dialog.remove();
      resolve(dialog.returnValue === 'save' ? input.value : null);
    }, { once: true });
    document.body.appendChild(dialog);
    dialog.showModal();
    input.focus();
  });
}

function memoryActions(memory, region) {
  const actions = el('div', { class: 'actions' });
  const typedPreference = memory.profile_key === 'response_style';
  const status = el('div', { class: 'meta', role: 'status' });
  const run = function (button, request) {
    status.textContent = '';
    return withBusy(button, request).then(function (updated) {
      if (updated?.supersedes_id) updateMemoryReferences(updated.supersedes_id, 'superseded');
      if (updated?.status === 'archived') updateMemoryReferences(memory.id, 'archived');
      if (!updated?.id) updateMemoryReferences(memory.id, 'deleted');
      return afterMemoryChange(updated);
    }).catch(function (error) {
      status.textContent = error.message || '更新记忆失败，可以重试。';
    });
  };
  if (memory.source_message_id) {
    actions.appendChild(el('button', {
      text: '查看原话', click: function () { showMemorySource(memory.id, this, memory.is_revision); },
    }));
  }
  if (memory.status === 'proposed') {
    actions.appendChild(el('button', {
      text: '确认',
      click: function () {
        return run(this, () => apiFetch('/v1/memories/' + memory.id + '/confirm', { method: 'POST' }));
      },
    }));
  }
  if (!typedPreference && ['confirmed', 'proposed'].includes(memory.status)) {
    actions.appendChild(el('button', {
      text: '修订',
      click: function () { return reviseMemory(memory, this, run); },
    }));
  }
  if (memory.status === 'confirmed' || memory.status === 'proposed') {
    actions.appendChild(el('button', {
      text: typedPreference ? (memory.status === 'confirmed' ? '撤回默认偏好' : '仅本轮') : '归档',
      click: function () {
        return run(this, () => apiFetch('/v1/memories/' + memory.id + '/archive', { method: 'POST' }));
      },
    }));
  }
  actions.appendChild(el('button', {
    class: 'danger',
    text: '删除',
    click: function () {
      if (!window.confirm('删除这条记忆？原聊天和历史版本仍会保留。')) {
        return Promise.resolve();
      }
      return run(this, () => apiFetch('/v1/memories/' + memory.id, { method: 'DELETE' }));
    },
  }));
  region.appendChild(actions);
  region.appendChild(status);
}

const heatLabels = { hot: '热记忆', warm: '温记忆', cold: '冷记忆' };
const heatDescriptions = {
  hot: '近期被带入回复。使用满 3 次后，保持热度的时间从 7 天延长到 14 天。',
  warm: '刚确认，或最近一段时间没有用到。',
  cold: '30 天未用，遇到强相关的问题时仍能唤回。',
};
const memoryPageSize = 30;
let memoryRevision = 0;
let selectedHeat = '';
let memoryOffset = 0;
let memoryTimer;
let memoryRequest;

function openAllMemories() {
  selectedHeat = '';
  document.getElementById('mem-filter-form').reset();
  document.getElementById('mem-feedback').textContent = '';
  activateTab('memories');
}

function memoryTimeline(item) {
  const history = el('div', { class: 'memory-dates' });
  for (const [label, iso] of [
    ['记录时间', item.created_at], ['生效时间', item.valid_from],
    ['最近带入', item.last_recalled_at], ['失效时间', item.valid_to], ['记录更新', item.updated_at],
  ]) {
    const stamp = bubbleTime(iso);
    if (stamp) history.appendChild(el('div', {}, [
      el('span', { text: label }), el('time', { datetime: iso, text: stamp }),
    ]));
  }
  const created = memoryTime(item.is_revision ? '修订于' : '记录于', item.created_at);
  const count = item.recall_count ? '带入 ' + item.recall_count + ' 次' : '尚未带入';
  return el('details', { class: 'memory-timeline' }, [
    el('summary', {}, [created, el('span', { text: count })]),
    history, el('span', { text: '设备时区 · ' + resolvedTimezone() }),
  ]);
}

function renderMemories(data) {
  const region = document.getElementById('mem-list');
  clear(region);
  const total = selectedHeat ? data.counts[selectedHeat] : data.total;
  const filters = ['kind', 'status', 'tier'].map(function (key) {
    const options = document.getElementById('mem-' + key).options;
    return [key, new Map(Array.from(options, option => [option.value, option.text]))];
  });
  document.getElementById('mem-count').textContent = total.toLocaleString() + ' 条';
  document.querySelectorAll('[data-heat]').forEach(function (button) {
    const heat = button.dataset.heat;
    button.setAttribute('aria-pressed', String(heat === selectedHeat));
    if (heat) button.title = heatDescriptions[heat];
    button.setAttribute('aria-label', heatLabels[heat] || '全部');
    button.textContent = heatLabels[heat] || '全部';
    button.appendChild(el('span', { text: (heat ? data.counts[heat] : data.total).toLocaleString() }));
  });
  for (const item of data.items) {
    const style = item.profile_key === 'response_style' ? RESPONSE_STYLE_LABELS[item.profile_value] : null;
    const local = item.privacy === 'private_local' || item.kind === 'boundary';
    const [kind, status, tier] = filters.map(([key, labels]) => labels.get(item[key]));
    const heat = item.status === 'confirmed' ? item.heat_tier : null;
    const node = el('article', { class: 'item', 'data-memory-id': item.id }, [
      el('div', { class: 'mem-line' }, [
        el('span', { class: 'heat-label ' + (heat || item.status),
          text: heatLabels[heat] || status, title: heatDescriptions[heat] || status }),
        el('span', { class: 'meta', text: metaLine(kind, tier, local ? '仅本地' : '允许云端') }),
      ]),
      el('p', { text: style ? '回应偏好 · ' + style : item.content }),
      memoryTimeline(item),
      memoryTime('最近带入', item.last_recalled_at),
    ]);
    memoryActions(item, node);
    region.appendChild(node);
  }
  if (!data.items.length) {
    region.appendChild(el('p', { class: 'meta empty', text: '没有符合条件的记忆' }));
  }
  const pages = document.getElementById('mem-pages');
  pages.hidden = total <= memoryPageSize;
  document.getElementById('mem-page').textContent =
    (1 + memoryOffset / memoryPageSize) + ' / ' + Math.max(1, Math.ceil(total / memoryPageSize));
  document.getElementById('mem-previous').disabled = !memoryOffset;
  document.getElementById('mem-next').disabled = memoryOffset + memoryPageSize >= total;
}

async function loadMemoryPage(offset = 0) {
  window.clearTimeout(memoryTimer);
  const revision = ++memoryRevision;
  memoryRequest?.abort();
  memoryRequest = new AbortController();
  const region = document.getElementById('mem-list');
  region.setAttribute('aria-busy', 'true');
  const params = {
    search: document.getElementById('mem-query').value.trim(),
    heat: selectedHeat || null, cloud_safe: false, offset, limit: memoryPageSize,
  };
  for (const key of ['kind', 'status', 'tier']) {
    params[key] = document.getElementById('mem-' + key).value || null;
  }
  try {
    const data = await apiFetch('/v1/memories/browse', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params), signal: memoryRequest.signal,
    });
    if (revision !== memoryRevision) return;
    if (offset && !data.items.length) return loadMemoryPage();
    memoryOffset = offset;
    renderMemories(data);
  } catch (error) {
    if (revision === memoryRevision && error.name !== 'AbortError') {
      reportError(region, error);
      document.getElementById('mem-pages').hidden = true;
      document.getElementById('mem-count').textContent = '';
    }
  } finally {
    if (revision === memoryRevision) region.removeAttribute('aria-busy');
  }
}

async function refreshMemories() {
  await Promise.all([loadMemoryPage(), apiFetch('/v1/profile').then(renderProfile)]);
}

function afterMemoryChange(item) {
  const proposed = item?.status === 'proposed';
  const confirmed = item?.status === 'confirmed';
  if (proposed || confirmed) {
    selectedHeat = '';
    document.getElementById('mem-filter-form').reset();
  }
  document.getElementById('mem-feedback').textContent = proposed
    ? '已提交，确认后才会用于回复。' : confirmed ? '已确认，后续回复可以带入这条记忆。' : '';
  return Promise.all([
    loadMemoryPage(proposed || confirmed ? 0 : memoryOffset),
    apiFetch('/v1/profile').then(renderProfile),
  ]);
}


function renderProfile(items) {
  const region = document.getElementById('profile-list');
  clear(region);
  for (const item of items) {
    const node = el('div', { class: 'item' }, [
      el('div', { text: item.key + ' = ' + String(item.value) }),
      el('div', {
        class: 'meta',
        text: metaLine('v' + item.version, item.locked ? '已锁定' : '未锁定', item.confidence),
      }),
    ]);
    const actions = el('div', { class: 'actions' });
    actions.appendChild(el('button', {
      text: item.locked ? '解锁' : '锁定',
      click: function () {
        return withBusy(this, function () {
          return apiFetch('/v1/profile/' + encodeURIComponent(item.key) + '/lock', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ locked: !item.locked }),
          });
        }).then(refreshMemories);
      },
    }));
    node.appendChild(actions);
    region.appendChild(node);
  }
  if (items.length === 0) {
    region.appendChild(el('div', { class: 'meta', text: '暂无画像' }));
  }
}

function initMemories() {
  const filter = document.getElementById('mem-filter-form');
  filter.addEventListener('submit', function (event) {
    event.preventDefault();
    loadMemoryPage();
  });
  filter.addEventListener('input', function (event) {
    if (event.target.id !== 'mem-query') return loadMemoryPage();
    window.clearTimeout(memoryTimer);
    memoryRequest?.abort();
    memoryTimer = window.setTimeout(() => loadMemoryPage(), 160);
  });
  for (const [direction, step] of [['previous', -1], ['next', 1]]) {
    document.getElementById('mem-' + direction).addEventListener('click', async () => {
      await loadMemoryPage(Math.max(0, memoryOffset + step * memoryPageSize));
      document.getElementById('drawer-panels').scrollTop = 0;
    });
  }
  for (const button of document.querySelectorAll('[data-heat]')) {
    button.addEventListener('click', function () {
      selectedHeat = button.dataset.heat;
      loadMemoryPage();
    });
  }
  for (const id of ['mem-open', 'mem-refine']) {
    const button = document.getElementById(id);
    const target = document.getElementById(button.getAttribute('aria-controls'));
    button.addEventListener('click', function () {
      target.hidden = !target.hidden;
      button.setAttribute('aria-expanded', String(!target.hidden));
      if (!target.hidden) target.querySelector('textarea, select').focus();
    });
  }
  document.getElementById('mem-compose').addEventListener('submit', function (event) {
    event.preventDefault();
    const button = document.getElementById('mem-create');
    withBusy(button, function () {
      const content = document.getElementById('mem-content').value.trim();
      if (!content) {
        throw new Error('内容不能为空');
      }
      return apiFetch('/v1/memories', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          kind: document.getElementById('mem-new-kind').value,
          tier: document.getElementById('mem-new-tier').value,
          content: content,
          privacy: document.getElementById('mem-new-privacy').value,
        }),
      }).then(function (item) {
        document.getElementById('mem-content').value = '';
        document.getElementById('mem-compose').hidden = true;
        document.getElementById('mem-open').setAttribute('aria-expanded', 'false');
        return afterMemoryChange(item);
      });
    }).catch(function (error) {
      document.getElementById('mem-feedback').textContent = error.message || '提交失败';
    });
  });
  document.getElementById('mem-export').addEventListener('click', function () {
    withBusy(this, function () {
      return apiFetch('/v1/memories/export').then(function (items) {
        const blob = new Blob([JSON.stringify(items, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const link = el('a', { href: url, download: 'memories-export.json' });
        document.body.appendChild(link);
        link.click();
        link.remove();
        URL.revokeObjectURL(url);
      });
    });
  });
  document.getElementById('profile-form').addEventListener('submit', function (event) {
    event.preventDefault();
    const button = event.target.querySelector('button[type="submit"]');
    const key = document.getElementById('profile-key').value.trim();
    const value = document.getElementById('profile-value').value.trim();
    if (!key) {
      return;
    }
    withBusy(button, function () {
      return apiFetch('/v1/profile/' + encodeURIComponent(key), {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ value: parseJsonField(value, ''), confidence: 1, locked: false }),
      }).then(function () {
        document.getElementById('profile-key').value = '';
        document.getElementById('profile-value').value = '';
        return refreshMemories();
      });
    }).catch(function (error) {
      reportError(document.getElementById('profile-list'), error);
    });
  });
}
/* ---------- persona and emotion tab ---------- */

async function refreshPersonaAndEmotion() {
  const persona = await apiFetch('/v1/persona');
  renderPersona(persona);
  const emotion = await apiFetch('/v1/emotion?at=' + encodeURIComponent(nowIso()));
  renderEmotion(emotion);
}

function renderPersona(payload) {
  const region = document.getElementById('persona-view');
  clear(region);
  if (payload.core && payload.core.document) {
    const traits = el('div', { class: 'item' });
    traits.appendChild(el('div', { text: '核心人设' }));
    for (const key of Object.keys(payload.core.document)) {
      traits.appendChild(el('div', { class: 'meta', text: key + ': ' + String(payload.core.document[key]) }));
    }
    region.appendChild(traits);
  } else {
    region.appendChild(el('div', { class: 'meta', text: '尚无核心人设' }));
  }
  for (const proposal of payload.overlays || []) {
    const node = el('div', { class: 'item' }, [
      el('div', { text: proposal.trait + ' → ' + String(proposal.target) }),
      el('div', { class: 'meta', text: metaLine(proposal.state, proposal.id) }),
    ]);
    if (proposal.state === 'proposed') {
      const actions = el('div', { class: 'actions' });
      actions.appendChild(el('button', {
        text: '激活',
        click: function () {
          return withBusy(this, function () {
            return apiFetch('/v1/persona/overlays/' + proposal.id + '/activate', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ actor: 'user' }),
            }).then(refreshPersonaAndEmotion);
          }).catch(function (error) {
            reportError(region, error);
          });
        },
      }));
      node.appendChild(actions);
    }
    region.appendChild(node);
  }
}

function renderEmotion(view) {
  const region = document.getElementById('emotion-view');
  clear(region);
  const coords = view.coordinates || {};
  const parts = [];
  for (const key of Object.keys(coords)) {
    parts.push(key + ' ' + Number(coords[key]).toFixed(3));
  }
  region.appendChild(el('div', { class: 'meta', text: parts.join(' · ') }));
}

function initPersona() {
  document.getElementById('persona-propose-form').addEventListener('submit', function (event) {
    event.preventDefault();
    const button = event.target.querySelector('button[type="submit"]');
    const trait = document.getElementById('persona-trait').value.trim();
    const target = parseFloat(document.getElementById('persona-target').value);
    const evidence = document.getElementById('persona-evidence').value
      .split(',')
      .map(function (item) { return item.trim(); })
      .filter(Boolean);
    if (!trait || Number.isNaN(target) || evidence.length < 3) {
      reportError(document.getElementById('persona-view'), new Error('需要特质、目标值，以及至少 3 个证据 ID'));
      return;
    }
    const payload = { trait: trait, target: target, evidence_ids: evidence };
    const reason = document.getElementById('persona-reason').value.trim();
    if (reason) {
      payload.reason = reason;
    }
    withBusy(button, function () {
      return apiFetch('/v1/persona/overlays/proposals', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }).then(refreshPersonaAndEmotion);
    }).catch(function (error) {
      reportError(document.getElementById('persona-view'), error);
    });
  });
  document.getElementById('persona-rollback-form').addEventListener('submit', function (event) {
    event.preventDefault();
    const button = event.target.querySelector('button[type="submit"]');
    const trait = document.getElementById('persona-rollback-trait').value.trim();
    const version = parseInt(document.getElementById('persona-rollback-version').value, 10);
    if (!trait || Number.isNaN(version) || version < 1) {
      return;
    }
    withBusy(button, function () {
      return apiFetch('/v1/persona/overlays/' + encodeURIComponent(trait) + '/rollback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target_version: version, actor: 'user' }),
      }).then(refreshPersonaAndEmotion);
    }).catch(function (error) {
      reportError(document.getElementById('persona-view'), error);
    });
  });
  document.getElementById('emotion-apply-form').addEventListener('submit', function (event) {
    event.preventDefault();
    const button = event.target.querySelector('button[type="submit"]');
    const trigger = document.getElementById('emotion-trigger').value.trim();
    if (!trigger) {
      return;
    }
    const deltas = {};
    for (const name of ['valence', 'arousal', 'trust', 'intimacy', 'concern']) {
      const input = document.getElementById('emotion-' + name);
      if (input.value !== '') {
        deltas[name] = parseFloat(input.value);
      }
    }
    withBusy(button, function () {
      return apiFetch('/v1/emotion/apply', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ deltas: deltas, trigger_ref: trigger, at: nowIso() }),
      }).then(function (view) {
        renderEmotion(view);
      });
    }).catch(function (error) {
      reportError(document.getElementById('emotion-view'), error);
    });
  });
  document.getElementById('emotion-reset').addEventListener('click', function () {
    const button = this;
    const trigger = document.getElementById('emotion-trigger').value.trim() || 'manual-reset';
    withBusy(button, function () {
      return apiFetch('/v1/emotion/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ trigger_ref: trigger, at: nowIso() }),
      }).then(function (view) {
        renderEmotion(view);
      });
    }).catch(function (error) {
      reportError(document.getElementById('emotion-view'), error);
    });
  });
}
/* ---------- events tab ---------- */

function renderEvent(container, item) {
  clear(container);
  if (!item) {
    container.appendChild(el('div', { class: 'meta', text: '未找到事件' }));
    return;
  }
  const node = el('div', { class: 'item' }, [
    el('div', { text: item.canonical_key + ' = ' + JSON.stringify(item.value) }),
    el('div', {
      class: 'meta',
      text: metaLine(item.status, '置信度 ' + item.confidence, item.id),
    }),
  ]);
  if (item.conflicts_with_id) {
    const actions = el('div', { class: 'actions' });
    actions.appendChild(el('button', {
      text: '接受澄清',
      click: function () {
        return withBusy(this, function () {
          return apiFetch('/v1/events/' + item.id + '/accept', { method: 'POST' });
        }).then(function () {
          return loadEvent(document.getElementById('event-view-key').value.trim());
        });
      },
    }));
    node.appendChild(actions);
  }
  container.appendChild(node);
}

async function loadEvent(key) {
  const container = document.getElementById('event-view');
  try {
    const item = await apiFetch('/v1/events/' + encodeURIComponent(key));
    renderEvent(container, item);
  } catch (error) {
    clear(container);
    container.appendChild(el('div', { class: 'meta', text: '未找到事件' }));
  }
  try {
    const history = await apiFetch('/v1/events/' + encodeURIComponent(key) + '/history');
    const historyRegion = document.getElementById('event-history');
    clear(historyRegion);
    for (const entry of history) {
      historyRegion.appendChild(el('div', { class: 'item' }, [
        el('div', { text: entry.canonical_key + ' = ' + JSON.stringify(entry.value) }),
        el('div', { class: 'meta', text: metaLine(entry.status, entry.occurred_at, entry.id) }),
      ]));
    }
  } catch (error) {
    // history may be unavailable; keep the panel silent
  }
}

function initEvents() {
  document.getElementById('event-create-form').addEventListener('submit', function (event) {
    event.preventDefault();
    const button = event.target.querySelector('button[type="submit"]');
    const key = document.getElementById('event-key').value.trim();
    const rawValue = document.getElementById('event-value').value.trim();
    const occurredAt = document.getElementById('event-occurred-at').value;
    const timezone = document.getElementById('event-timezone').value.trim();
    const confidence = parseFloat(document.getElementById('event-confidence').value);
    if (!key || !rawValue || !occurredAt) {
      return;
    }
    withBusy(button, function () {
      return apiFetch('/v1/events', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          canonical_key: key,
          value: parseJsonField(rawValue, rawValue),
          occurred_at: new Date(occurredAt).toISOString(),
          timezone: timezone || resolvedTimezone(),
          confidence: confidence,
        }),
      }).then(function () {
        return loadEvent(key);
      });
    }).catch(function (error) {
      reportError(document.getElementById('event-view'), error);
    });
  });
  document.getElementById('event-view-form').addEventListener('submit', function (event) {
    event.preventDefault();
    loadEvent(document.getElementById('event-view-key').value.trim());
  });
}

/* ---------- tools and approvals tab ---------- */

async function refreshToolsAndApprovals() {
  const payload = await apiFetch('/v1/tools');
  const select = document.getElementById('tool-name');
  clear(select);
  for (const definition of payload.data) {
    const option = el('option', { value: definition.name, text: definition.name + '（' + definition.risk + '）' });
    select.appendChild(option);
  }
  const approvals = await apiFetch('/v1/tool-approvals');
  renderApprovals(approvals.data);
}

function renderApprovals(items) {
  const region = document.getElementById('approvals-view');
  clear(region);
  for (const item of items) {
    const node = el('div', { class: 'item' }, [
      el('div', { text: item.tool_name }),
      el('div', {
        class: 'meta',
        text: metaLine(item.state, item.declared_risk, item.request_origin, item.id),
      }),
    ]);
    if (item.state === 'pending') {
      const actions = el('div', { class: 'actions' });
      actions.appendChild(el('button', {
        text: '批准',
        click: function () {
          return withBusy(this, function () {
            return apiFetch('/v1/tool-approvals/' + item.id + '/approve', { method: 'POST' });
          }).then(refreshToolsAndApprovals);
        },
      }));
      actions.appendChild(el('button', {
        text: '拒绝',
        click: function () {
          return withBusy(this, function () {
            return apiFetch('/v1/tool-approvals/' + item.id + '/reject', { method: 'POST' });
          }).then(refreshToolsAndApprovals);
        },
      }));
      node.appendChild(actions);
    }
    region.appendChild(node);
  }
  if (items.length === 0) {
    region.appendChild(el('div', { class: 'meta', text: '暂无审批' }));
  }
}

function initTools() {
  document.getElementById('tool-run-form').addEventListener('submit', function (event) {
    event.preventDefault();
    const button = event.target.querySelector('button[type="submit"]');
    const name = document.getElementById('tool-name').value;
    const rawArguments = document.getElementById('tool-arguments').value;
    let argumentsValue = {};
    try {
      argumentsValue = rawArguments.trim() ? JSON.parse(rawArguments) : {};
    } catch (error) {
      reportError(document.getElementById('tool-result'), new Error('参数必须是合法 JSON'));
      return;
    }
    withBusy(button, function () {
      return apiFetch('/v1/tools/' + encodeURIComponent(name) + '/requests', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ arguments: argumentsValue }),
      });
    }).then(function (payload) {
      const region = document.getElementById('tool-result');
      clear(region);
      if (payload.executed) {
        region.appendChild(el('div', { class: 'item', text: '已执行：' + JSON.stringify(payload.result) }));
      } else {
        region.appendChild(el('div', { class: 'item', text: '需要审批：' + payload.approval.id }));
      }
      return refreshToolsAndApprovals();
    }).catch(function (error) {
      reportError(document.getElementById('tool-result'), error);
    });
  });
}
/* ---------- proactive tab ---------- */

async function refreshProactive() {
  const settings = await apiFetch('/v1/proactive/settings');
  document.getElementById('pro-enabled').checked = Boolean(settings.enabled);
  document.getElementById('pro-timezone').value = settings.timezone || 'Asia/Shanghai';
  document.getElementById('pro-quiet-start').value = settings.quiet_start_minutes !== undefined ? settings.quiet_start_minutes : 0;
  document.getElementById('pro-quiet-end').value = settings.quiet_end_minutes !== undefined ? settings.quiet_end_minutes : 0;
  document.getElementById('pro-daily-max').value = settings.daily_max !== undefined ? settings.daily_max : 1;
  const jobs = await apiFetch('/v1/proactive/jobs');
  renderJobs(jobs.data);
}

function renderJobs(jobs) {
  const region = document.getElementById('jobs-view');
  clear(region);
  for (const job of jobs) {
    const node = el('div', { class: 'item' }, [
      el('div', { text: '[' + job.type + '] ' + job.content }),
      el('div', {
        class: 'meta',
        text: metaLine(
          job.enabled ? '启用' : '停用',
          job.user_confirmed ? '已确认' : '待确认',
          job.next_run_at,
          job.id,
        ),
      }),
    ]);
    const actions = el('div', { class: 'actions' });
    if (!job.user_confirmed) {
      actions.appendChild(el('button', {
        text: '确认',
        click: function () {
          return withBusy(this, function () {
            return apiFetch('/v1/proactive/jobs/' + job.id + '/confirm', { method: 'POST' });
          }).then(refreshProactive);
        },
      }));
    }
    actions.appendChild(el('button', {
      text: job.enabled ? '停用' : '启用',
      click: function () {
        return withBusy(this, function () {
          return apiFetch('/v1/proactive/jobs/' + job.id, {
            method: 'PATCH',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ enabled: !job.enabled }),
          });
        }).then(refreshProactive);
      },
    }));
    actions.appendChild(el('button', {
      class: 'danger',
      text: '删除',
      click: function () {
        if (!window.confirm('确认删除该任务？')) {
          return Promise.resolve();
        }
        return withBusy(this, function () {
          return apiFetch('/v1/proactive/jobs/' + job.id, { method: 'DELETE' });
        }).then(refreshProactive);
      },
    }));
    node.appendChild(actions);
    region.appendChild(node);
  }
  if (jobs.length === 0) {
    region.appendChild(el('div', { class: 'meta', text: '暂无定时任务' }));
  }
}

function initProactive() {
  document.getElementById('pro-settings-form').addEventListener('submit', function (event) {
    event.preventDefault();
    const button = event.target.querySelector('button[type="submit"]');
    withBusy(button, function () {
      return apiFetch('/v1/proactive/settings', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          enabled: document.getElementById('pro-enabled').checked,
          timezone: document.getElementById('pro-timezone').value.trim(),
          quiet_start_minutes: parseInt(document.getElementById('pro-quiet-start').value, 10),
          quiet_end_minutes: parseInt(document.getElementById('pro-quiet-end').value, 10),
          daily_max: parseInt(document.getElementById('pro-daily-max').value, 10),
        }),
      }).then(refreshProactive);
    }).catch(function (error) {
      reportError(document.getElementById('jobs-view'), error);
    });
  });
  document.getElementById('pro-job-form').addEventListener('submit', function (event) {
    event.preventDefault();
    const button = event.target.querySelector('button[type="submit"]');
    const nextRun = document.getElementById('pro-next-run').value;
    if (!nextRun) {
      return;
    }
    const body = {
      type: document.getElementById('pro-type').value,
      content: document.getElementById('pro-content').value.trim(),
      timezone: document.getElementById('pro-job-timezone').value.trim(),
      next_run_at: new Date(nextRun).toISOString(),
      enabled: document.getElementById('pro-job-enabled').checked,
    };
    const recurrence = document.getElementById('pro-recurrence').value;
    if (recurrence !== '') {
      body.recurrence_seconds = parseInt(recurrence, 10);
    }
    withBusy(button, function () {
      return apiFetch('/v1/proactive/jobs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      }).then(function () {
        document.getElementById('pro-content').value = '';
        return refreshProactive();
      });
    }).catch(function (error) {
      reportError(document.getElementById('jobs-view'), error);
    });
  });
  document.getElementById('pro-due-form').addEventListener('submit', function (event) {
    event.preventDefault();
    const button = event.target.querySelector('button[type="submit"]');
    const at = document.getElementById('pro-due-at').value;
    const body = at ? { at: new Date(at).toISOString() } : {};
    withBusy(button, function () {
      return apiFetch('/v1/proactive/due', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
    }).then(function (payload) {
      const region = document.getElementById('deliveries-view');
      clear(region);
      for (const claim of payload.data) {
        const node = el('div', { class: 'item' }, [
          el('div', { text: claim.content || claim.job_id }),
          el('div', { class: 'meta', text: metaLine(claim.local_date, claim.delivery_id) }),
        ]);
        const actions = el('div', { class: 'actions' });
        actions.appendChild(el('button', {
            text: '确认收到',
            click: function () {
              return withBusy(this, function () {
                return apiFetch('/v1/proactive/deliveries/' + claim.delivery_id + '/ack', { method: 'POST' });
              });
            },
          }));
        node.appendChild(actions);
        region.appendChild(node);
      }
      if (payload.data.length === 0) {
        region.appendChild(el('div', { class: 'meta', text: '当前没有到期任务' }));
      }
    }).catch(function (error) {
      reportError(document.getElementById('deliveries-view'), error);
    });
  });
}
/* ---------- usage and budget tab ---------- */

async function refreshUsageAndBudget() {
  const monthInput = document.getElementById('usage-month');
  const month = monthInput.value;
  const at = month ? new Date(month + '-01T00:00:00').toISOString() : nowIso();
  const usage = await apiFetch('/v1/metrics/usage?at=' + encodeURIComponent(at));
  const region = document.getElementById('usage-view');
  clear(region);
  region.appendChild(el('div', { class: 'item' }, [
    el('div', { text: '本月已计费：¥' + usage.accounted_cost_cny }),
    el('div', { class: 'meta', text: '共 ' + usage.records.length + ' 条记录' }),
  ]));
  for (const record of usage.records.slice(-20)) {
    region.appendChild(el('div', { class: 'item' }, [
      el('div', {
        text: record.provider + ' / ' + record.model + '（' + record.status + '）',
      }),
      el('div', {
        class: 'meta',
        text: metaLine(record.total_tokens + ' tokens', '¥' + record.cost_cny, record.created_at),
      }),
    ]));
  }
  const budget = await apiFetch('/v1/metrics/budget');
  const soft = document.getElementById('budget-soft');
  const hard = document.getElementById('budget-hard');
  soft.value = budget.soft_limit_cny !== null && budget.soft_limit_cny !== undefined ? budget.soft_limit_cny : '';
  hard.value = budget.hard_limit_cny !== null && budget.hard_limit_cny !== undefined ? budget.hard_limit_cny : '';
  document.getElementById('budget-enabled').checked = Boolean(budget.enabled);
  const budgetRegion = document.getElementById('budget-view');
  clear(budgetRegion);
  budgetRegion.appendChild(el('div', {
    class: 'meta',
    text: '软上限 ¥' + budget.soft_limit_cny + ' · 硬上限 ¥' + budget.hard_limit_cny + ' · ' + (budget.enabled ? '已启用' : '未启用'),
  }));
}

function initUsage() {
  document.getElementById('usage-form').addEventListener('submit', function (event) {
    event.preventDefault();
    const button = event.target.querySelector('button[type="submit"]');
    withBusy(button, refreshUsageAndBudget).catch(function (error) {
      reportError(document.getElementById('usage-view'), error);
    });
  });
  document.getElementById('budget-form').addEventListener('submit', function (event) {
    event.preventDefault();
    const button = event.target.querySelector('button[type="submit"]');
    const body = { hard_override: false };
    const soft = document.getElementById('budget-soft').value;
    const hard = document.getElementById('budget-hard').value;
    if (soft !== '') {
      body.soft_limit_cny = parseFloat(soft);
    }
    if (hard !== '') {
      body.hard_limit_cny = parseFloat(hard);
    }
    body.enabled = document.getElementById('budget-enabled').checked;
    withBusy(button, function () {
      return apiFetch('/v1/metrics/budget', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      }).then(refreshUsageAndBudget);
    }).catch(function (error) {
      reportError(document.getElementById('budget-view'), error);
    });
  });
}

/* ---------- geo (location & weather) ---------- */

let geoAskedOnce = false;

async function refreshGeo() {
  const state = await apiFetch('/v1/geo/state');
  const view = document.getElementById('geo-view');
  const place = state.place_name || '';
  document.getElementById('geo-place').value = place;
  if (state.lat !== null && state.lat !== undefined) {
    document.getElementById('geo-lat').value = state.lat;
    document.getElementById('geo-lon').value = state.lon;
  }
  const weather = await apiFetch('/v1/geo/weather');
  const hasLocation = place !== '' || (state.lat !== null && state.lat !== undefined);
  if (weather.summary) {
    view.textContent = (place ? place + ' · ' : '') + weather.summary;
    view.className = 'status ok';
  } else if (hasLocation) {
    view.textContent = (place ? place + ' · ' : '') + '天气暂不可用（未联网或服务未响应）';
    view.className = 'status';
  } else {
    view.textContent = '未设置位置：点击“获取我的位置”（浏览器会请求授权），或手动填写经纬度。';
    view.className = 'status';
  }
  return weather;
}

function initGeo() {
  const locate = document.getElementById('geo-locate');
  const form = document.getElementById('geo-form');
  const refresh = document.getElementById('geo-refresh');
  function putLocation(payload) {
    return apiFetch('/v1/geo/location', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }).then(refreshGeo);
  }
  function usePosition(position) {
    const lat = position.coords.latitude;
    const lon = position.coords.longitude;
    return putLocation({ lat: lat, lon: lon, source: 'browser' });
  }
  locate.addEventListener('click', function () {
    if (!navigator.geolocation) {
      reportError(document.getElementById('geo-view'), new Error('浏览器不支持定位'));
      return;
    }
    const button = this;
    withBusy(button, function () {
      return new Promise(function (resolve, reject) {
        navigator.geolocation.getCurrentPosition(
          function (position) {
            usePosition(position).then(resolve, reject);
          },
          reject,
          { enableHighAccuracy: false, timeout: 15000, maximumAge: 600000 },
        );
      });
    }).catch(function (error) {
      reportError(document.getElementById('geo-view'), error);
    });
  });
  form.addEventListener('submit', function (event) {
    event.preventDefault();
    const button = event.target.querySelector('button[type="submit"]');
    const lat = parseFloat(document.getElementById('geo-lat').value);
    const lon = parseFloat(document.getElementById('geo-lon').value);
    if (isNaN(lat) || isNaN(lon)) {
      reportError(document.getElementById('geo-view'), new Error('请填写有效经纬度'));
      return;
    }
    const payload = {
      lat: lat,
      lon: lon,
      source: 'manual',
      place_name: document.getElementById('geo-place').value.trim() || null,
    };
    withBusy(button, function () {
      return putLocation(payload);
    }).catch(function (error) {
      reportError(document.getElementById('geo-view'), error);
    });
  });
  refresh.addEventListener('click', function () {
    const button = this;
    withBusy(button, function () {
      return apiFetch('/v1/geo/weather?force=true').then(function (weather) {
        const view = document.getElementById('geo-view');
        if (weather.summary) {
          view.textContent = (weather.place ? weather.place + ' · ' : '') + weather.summary;
          view.className = 'status ok';
        } else {
          view.textContent = '天气暂不可用';
          view.className = 'status';
        }
      });
    }).catch(function (error) {
      reportError(document.getElementById('geo-view'), error);
    });
  });
  if (!geoAskedOnce) {
    geoAskedOnce = true;
    if (navigator.geolocation) {
      navigator.geolocation.getCurrentPosition(
        function (position) {
          usePosition(position).catch(function () { /* manual flow remains */ });
        },
        function () { /* permission denied; manual flow remains */ },
        { enableHighAccuracy: false, timeout: 10000, maximumAge: 600000 },
      );
    }
  }
  refreshGeo().catch(function () {
    reportError(document.getElementById('geo-view'), new Error('无法读取定位与天气'));
  });
}

/* ---------- proactive due polling ---------- */

function ingestChatNote(kind, content, atIso) {
  try {
    const timezone = typeof resolvedTimezone === 'function'
      ? resolvedTimezone()
      : 'Asia/Shanghai';
    const payload = {
      kind: kind,
      content: content,
      client_at: atIso || null,
      timezone: timezone,
    };
    const state = (typeof chatState !== 'undefined' && chatState) || null;
    if (state && state.conversationId) {
      payload.conversation_id = state.conversationId;
    }
    return apiFetch('/v1/chat/ingest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }).then(function (saved) {
      if (saved && saved.conversation_id && state && !state.conversationId) {
        state.conversationId = saved.conversation_id;
      }
      return saved;
    }).catch(function () {
      return null;
    });
  } catch (err) {
    return Promise.resolve(null);
  }
}

const seenDeliveries = new Set();
const pendingReminders = new Map();

function reminderMessage(claim) {
  const execution = claim.tool_execution;
  if (execution && execution.executed && execution.result &&
      typeof execution.result.message === 'string' &&
      execution.result.message.trim()) {
    return execution.result.message.trim();
  }
  return claim.content || '';
}

function ackReminder(deliveryId) {
  pendingReminders.delete(deliveryId);
  return apiFetch('/v1/proactive/deliveries/' + deliveryId + '/ack', {
    method: 'POST',
  }).catch(function () { return null; });
}

function dismissReminderToast(deliveryId) {
  const stack = document.getElementById('notice-stack');
  const cards = stack.querySelectorAll('.notice-card');
  for (const card of cards) {
    if (card.getAttribute('data-delivery') === String(deliveryId)) {
      stack.removeChild(card);
    }
  }
}

function showReminderToast(claim) {
  const message = reminderMessage(claim);
  if (!message) {
    ackReminder(claim.delivery_id);
    return;
  }
  const stack = document.getElementById('notice-stack');
  const goChat = function () {
    dismissReminderToast(claim.delivery_id);
    ackReminder(claim.delivery_id);
    activateTab('chat');
    const messageBox = document.getElementById('chat-message');
    if (messageBox) {
      messageBox.focus();
    }
  };
  const card = el('div', { class: 'notice-card', 'data-delivery': claim.delivery_id }, [
    el('div', { class: 'notice-head', text: '✦ ' + (claim.title || '提醒') }),
    el('div', { class: 'notice-body', text: message }),
    el('div', { class: 'notice-meta', text: bubbleTime(claim.scheduled_at || nowIso()) }),
    el('div', { class: 'notice-actions' }, [
      el('button', {
        class: 'primary',
        text: '接收',
        click: function () {
          dismissReminderToast(claim.delivery_id);
          ackReminder(claim.delivery_id);
        },
      }),
      el('button', { text: '接着聊', click: goChat }),
    ]),
  ]);
  stack.appendChild(card);
  while (stack.children.length > 3) {
    stack.removeChild(stack.firstChild);
  }
}

function pollProactiveDue() {
  return apiFetch('/v1/proactive/due', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: '{}',
  })
    .then(function (payload) {
      const items = Array.isArray(payload.data) ? payload.data : [];
      for (const claim of items) {
        if (seenDeliveries.has(claim.delivery_id)) {
          continue;
        }
        seenDeliveries.add(claim.delivery_id);
        pendingReminders.set(claim.delivery_id, claim);
        const message = reminderMessage(claim);
        if (message) {
          const title = claim.title ? claim.title + '：' : '';
          const content = '📌 ' + title + message;
          ingestChatNote('reminder', content, claim.scheduled_at || null).then(function (saved) {
            if (typeof appendChat === 'function') {
              appendChat('assistant', content, saved ? saved.client_at : (claim.scheduled_at || nowIso()));
            }
          });
        }
        showReminderToast(claim);
      }
    })
    .catch(function () {
      // polling must never disrupt the page
    });
}

/* ---------- chat reminders panel ---------- */

function toggleChatReminders(open) {
  const panel = document.getElementById('chat-reminders-view');
  const toggle = document.getElementById('chat-reminders');
  if (!panel || !toggle) {
    return;
  }
  const visible = open !== undefined ? open : panel.hidden;
  panel.hidden = !visible;
  toggle.setAttribute('aria-expanded', String(visible));
  if (visible) {
    refreshChatReminders().catch(function (error) {
      reportError(panel, error);
    });
  }
}

async function refreshChatReminders() {
  const payload = await apiFetch('/v1/proactive/jobs');
  renderChatReminders(Array.isArray(payload.data) ? payload.data : []);
}

function renderChatReminders(jobs) {
  const region = document.getElementById('chat-reminders-view');
  clear(region);
  const head = el('div', { class: 'reminders-head' }, [
    el('strong', { text: '提醒' }),
    el('button', { text: '收起', click: function () { toggleChatReminders(false); } }),
  ]);
  region.appendChild(head);
  if (jobs.length === 0) {
    region.appendChild(el('div', { class: 'meta', text: '暂无提醒' }));
    return;
  }
  for (const job of jobs) {
    const node = el('div', { class: 'item' }, [
      el('strong', { text: job.title || job.content || '提醒' }),
      el('div', { text: job.title ? job.content : '' }),
      el('div', {
        class: 'meta',
        text: metaLine(
          '[' + job.type + ']',
          job.enabled ? '启用' : '停用',
          job.next_run_at ? '下次 ' + bubbleTime(job.next_run_at) : '无计划',
          job.id,
        ),
      }),
    ]);
    const actions = el('div', { class: 'actions' });
    actions.appendChild(el('button', {
      class: 'danger',
      text: '删除',
      click: function () {
        if (!window.confirm('删除这条提醒？')) {
          return;
        }
        withBusy(this, function () {
          return apiFetch('/v1/proactive/jobs/' + job.id, { method: 'DELETE' });
        }).then(refreshChatReminders).catch(function (error) {
          reportError(region, error);
        });
      },
    }));
    node.appendChild(actions);
    region.appendChild(node);
  }
}

/* ---------- knowledge tab ---------- */

function renderKnowledgeItems(items) {
  const region = document.getElementById('knowledge-items');
  clear(region);
  if (items.length === 0) {
    region.appendChild(el('div', { class: 'meta', text: '知识库还是空的。开启每日学习后，AI 每天会自己探索并存入知识。' }));
    return;
  }
  for (const item of items) {
    const node = el('div', { class: 'item' }, [
      el('strong', { text: item.title }),
      el('div', { text: item.content }),
      el('div', {
        class: 'meta',
        text: metaLine(
          '兴趣 ' + Number(item.interest_score).toFixed(2),
          '来源 ' + item.source,
          item.tags && item.tags.length ? item.tags.join(' / ') : '无标签',
          '分享 ' + item.share_count + ' 次',
          item.created_at ? bubbleTime(item.created_at) : '',
        ),
      }),
    ]);
    if (item.status === 'active') {
      const actions = el('div', { class: 'actions' });
      actions.appendChild(el('button', {
        class: 'danger',
        text: '归档',
        click: function () {
          withBusy(this, function () {
            return apiFetch('/v1/knowledge/items/' + item.id + '/archive', { method: 'POST' });
          }).then(refreshKnowledge).catch(function (error) {
            reportError(region, error);
          });
        },
      }));
      node.appendChild(actions);
    }
    region.appendChild(node);
  }
}

function renderKnowledgeShares(items) {
  const region = document.getElementById('knowledge-shares');
  clear(region);
  if (items.length === 0) {
    region.appendChild(el('div', { class: 'meta', text: '暂无分享记录。' }));
    return;
  }
  for (const item of items) {
    region.appendChild(el('div', { class: 'item' }, [
      el('div', { text: item.content || '' }),
      el('div', {
        class: 'meta',
        text: metaLine(
          item.total_tokens ? item.total_tokens + ' tokens' : '0 tokens',
          item.local_date || '',
          item.created_at ? bubbleTime(item.created_at) : '',
        ),
      }),
    ]));
  }
}

function renderGrowthEvents(items) {
  const region = document.getElementById('growth-events');
  clear(region);
  if (items.length === 0) {
    region.appendChild(el('div', { class: 'meta', text: '暂无明显成长记录。' }));
    return;
  }
  for (const event of items) {
    let line = event.kind;
    if (event.content) {
      line += ' · ' + event.content;
    }
    if (event.detail && event.detail.inserted !== undefined) {
      line += ' · 入库 ' + event.detail.inserted + ' 条';
    }
    if (event.detail && event.detail.activated !== undefined) {
      line += ' · 已生效 ' + (event.detail.activated ? '是' : '否');
    }
    region.appendChild(el('div', { class: 'item' }, [
      el('div', { text: line }),
      el('div', {
        class: 'meta',
        text: metaLine(
          event.total_tokens ? event.total_tokens + ' tokens' : '0 tokens',
          event.local_date || '',
          event.created_at ? bubbleTime(event.created_at) : '',
        ),
      }),
    ]));
  }
}

let documentOpener = null;

function openDocument(title, text, opener) {
  const modal = document.getElementById('doc-modal');
  const body = document.getElementById('doc-modal-body');
  clear(body);
  body.appendChild(el('h2', { class: 'curve-modal-title', text: title }));
  body.appendChild(el('pre', { class: 'doc-text', text: text || '' }));
  documentOpener = opener;
  modal.hidden = false;
  document.getElementById('doc-modal-close').focus();
}

function closeDocument() {
  const modal = document.getElementById('doc-modal');
  modal.hidden = true;
  if (documentOpener && documentOpener.isConnected) documentOpener.focus();
  documentOpener = null;
}

function renderKnowledgeDocuments(items) {
  const region = document.getElementById('knowledge-documents');
  clear(region);
  if (items.length === 0) {
    region.appendChild(el('div', { class: 'meta', text: '还没有上传过知识文件。' }));
    return;
  }
  for (const item of items) {
    const titleButton = el('button', {
      class: 'doc-title',
      type: 'button',
      text: item.title,
      title: '点击查看全文',
      click: function () {
        const opener = this;
        withBusy(opener, function () {
          return apiFetch('/v1/knowledge/documents/' + item.id).then(function (doc) {
            openDocument(doc.title, doc.full_text, opener);
          });
        }).catch(function (error) {
          reportError(region, error);
        });
      },
    });
    const node = el('div', { class: 'item' }, [
      titleButton,
      el('div', { class: 'meta', text: metaLine(item.file_name, '字数 ' + item.text_length, item.tags && item.tags.length ? item.tags.join(' / ') : '') }),
    ]);
    const actions = el('div', { class: 'actions' });
    actions.appendChild(el('button', {
      class: 'danger',
      text: '删除',
      click: function () {
        if (!window.confirm('删除这份文件？它派生的知识条目也会一并归档。')) {
          return;
        }
        withBusy(this, function () {
          return apiFetch('/v1/knowledge/documents/' + item.id, { method: 'DELETE' });
        }).then(refreshKnowledge).catch(function (error) {
          reportError(region, error);
        });
      },
    }));
    node.appendChild(actions);
    region.appendChild(node);
  }
}

async function refreshKnowledgeDocuments() {
  const payload = await apiFetch('/v1/knowledge/documents?limit=50');
  renderKnowledgeDocuments(Array.isArray(payload.data) ? payload.data : []);
}

async function refreshKnowledge() {
  const settings = await apiFetch('/v1/growth/settings');
  document.getElementById('growth-persona-evolution').checked = settings.persona_evolution_enabled;
  document.getElementById('growth-auto-activate').checked = settings.persona_auto_activate;
  document.getElementById('growth-learning-enabled').checked = settings.learning_enabled;
  document.getElementById('growth-fetch-enabled').checked = settings.learning_fetch_enabled;
  document.getElementById('growth-daily-cap').value = settings.learning_daily_item_cap;
  const state = document.getElementById('growth-state');
  const parts = [];
  if (settings.last_learning_date) {
    parts.push('上次学习 ' + settings.last_learning_date);
  } else {
    parts.push('尚未学习');
  }
  if (settings.last_persona_growth_date) {
    parts.push('上次性格反思 ' + settings.last_persona_growth_date);
  }
  state.textContent = parts.join(' · ');
  const stats = await apiFetch('/v1/knowledge/stats');
  const statsRegion = document.getElementById('knowledge-stats');
  statsRegion.textContent = '活跃 ' + stats.active_items + ' 条 · 已归档 ' + stats.archived_items + ' 条 · 累计分享 ' + stats.shares + ' 次';
  const items = await apiFetch('/v1/knowledge/items?limit=30');
  renderKnowledgeItems(items.data || []);
  const shares = await apiFetch('/v1/knowledge/shares?limit=10');
  renderKnowledgeShares(shares.data || []);
  const events = await apiFetch('/v1/growth/events?limit=15');
  renderGrowthEvents(events.data || []);
  const documents = await apiFetch('/v1/knowledge/documents?limit=50');
  renderKnowledgeDocuments(documents.data || []);
}

function initKnowledge() {
  document.getElementById('growth-settings-form').addEventListener('submit', function (event) {
    event.preventDefault();
    const button = event.target.querySelector('button[type="submit"]');
    const body = {
      persona_evolution_enabled: document.getElementById('growth-persona-evolution').checked,
      persona_auto_activate: document.getElementById('growth-auto-activate').checked,
      learning_enabled: document.getElementById('growth-learning-enabled').checked,
      learning_fetch_enabled: document.getElementById('growth-fetch-enabled').checked,
      learning_daily_item_cap: parseInt(document.getElementById('growth-daily-cap').value, 10),
      knowledge_retention_days: 120,
      knowledge_max_active_items: 500,
    };
    withBusy(button, function () {
      return apiFetch('/v1/growth/settings', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      }).then(refreshKnowledge);
    }).catch(function (error) {
      reportError(document.getElementById('growth-state'), error);
    });
  });
  document.getElementById('growth-learning-run').addEventListener('click', function () {
    const button = this;
    withBusy(button, function () {
      return apiFetch('/v1/growth/learning/run', { method: 'POST' }).then(function (result) {
        const region = document.getElementById('growth-state');
        if (result.ran) {
          const detail = result.event.detail || {};
          region.textContent = '本次学习入库 ' + detail.inserted + ' 条（拒绝 ' + detail.rejected + ' 条）';
        } else {
          region.textContent = '今天已经学习过，或模型不可用。';
        }
        return refreshKnowledge();
      });
    }).catch(function (error) {
      reportError(document.getElementById('growth-state'), error);
    });
  });
  document.getElementById('growth-persona-run').addEventListener('click', function () {
    const button = this;
    withBusy(button, function () {
      return apiFetch('/v1/growth/persona/run', { method: 'POST' }).then(function (result) {
        const region = document.getElementById('growth-state');
        if (result.ran) {
          const detail = result.event.detail || {};
          if (detail.proposed) {
            region.textContent = '性格反思：' + detail.trait + ' ' + detail.direction + '（已生效：' + (detail.activated ? '是' : '否，待人工激活') + '）';
          } else {
            region.textContent = '性格反思：未发现值得变化的新偏好。';
          }
        } else {
          region.textContent = '今天已经反思过，或模型不可用。';
        }
        return refreshKnowledge();
      });
    }).catch(function (error) {
      reportError(document.getElementById('growth-state'), error);
    });
  });
  const uploadButton = document.getElementById('knowledge-upload');
  const fileInput = document.getElementById('knowledge-file-input');
  if (uploadButton && fileInput) {
    uploadButton.addEventListener('click', function () {
      fileInput.click();
    });
    fileInput.addEventListener('change', function () {
      const file = fileInput.files && fileInput.files[0];
      fileInput.value = '';
      if (!file) {
        return;
      }
      withBusy(uploadButton, function () {
        return fileToBase64(file).then(function (dataBase64) {
          return apiFetch('/v1/knowledge/documents', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              file_name: file.name,
              mime_type: file.type || 'application/octet-stream',
              data_base64: dataBase64,
            }),
          });
        }).then(refreshKnowledge);
      }).catch(function (error) {
        reportError(document.getElementById('knowledge-documents'), error);
      });
    });
  }
  const docModalClose = document.getElementById('doc-modal-close');
  const docModalBackdrop = document.getElementById('doc-modal-backdrop');
  if (docModalClose) {
    docModalClose.addEventListener('click', closeDocument);
  }
  if (docModalBackdrop) {
    docModalBackdrop.addEventListener('click', closeDocument);
  }
  document.addEventListener('keydown', function (event) {
    const docModal = document.getElementById('doc-modal');
    if (event.key === 'Escape' && docModal && !docModal.hidden) {
      closeDocument();
    }
  });
}

/* ---------- startup ---------- */

function init() {
  initTabs();
  initChat();
  initMemories();
  initPersona();
  initEvents();
  initTools();
  initProactive();
  initUsage();
  initGeo();
  initKnowledge();
  setInterval(pollProactiveDue, 30000);
  pollProactiveDue();
  const status = document.getElementById('connection-status');
  apiFetch('/v1/tools')
    .then(function () {
      status.textContent = '已连接';
      status.className = 'status pill ok';
    })
    .catch(function () {
      status.textContent = '无法连接';
      status.className = 'status pill error';
    });
}

document.addEventListener('DOMContentLoaded', init);
