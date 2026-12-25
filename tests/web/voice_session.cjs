'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');
const script = file => fs.readFileSync(path.resolve(__dirname, '../../src/mychat/web/', file), 'utf8');
const tick = () => new Promise(resolve => setImmediate(resolve));

class Control extends EventTarget {
  constructor() {
    super();
    this.dataset = {};
    this.hidden = true;
    this.value = '';
    this.selectionEnd = 0;
  }
  emit(type) { this.dispatchEvent(new Event(type)); }
  setAttribute(key, value) { this[key] = value; }
  querySelector() { return null; }
  focus() {}
  setRangeText(text, start, end) {
    this.value = this.value.slice(0, start) + text + this.value.slice(end);
  }
}

async function client({ local = true, installed = true, permission, transcribe } = {}) {
  const controls = new Map();
  function get(id) {
    if (!controls.has(id)) controls.set(id, new Control());
    return controls.get(id);
  }
  const document = Object.assign(new Control(), {
    documentElement: { lang: 'zh-CN' }, getElementById: get, createElement: () => new Control(),
    hidden: false,
  });
  const state = {
    captures: 0, released: 0, cancelled: 0, utterances: [], requests: [], timers: new Map(),
    input: get('chat-message'), panel: get('voice-session'), follow: get('voice-follow'),
    click: id => get('voice-' + id).emit('click'), get, document,
  };
  const synthesis = Object.assign(new Control(), {
    getVoices: () => [{localService: local, lang: 'zh-CN'}],
    speak: utterance => state.utterances.push(utterance), cancel: () => state.cancelled++,
  });
  const window = Object.assign(new Control(), {
    isSecureContext: true, location: { hostname: '127.0.0.1' },
    speechSynthesis: synthesis, SpeechSynthesisUtterance: class {},
    setTimeout(fn, ms) { state.timers.set(ms, fn); return ms; },
    clearTimeout(ms) { state.timers.delete(ms); },
    AudioContext: class {
      audioWorklet = { addModule: async () => {} };
      createMediaStreamSource() { return { connect() {} }; }
      async resume() {}
      async close() {}
    },
    AudioWorkletNode: class {
      constructor(ctx, name, options) {
        state.detectPause = options.processorOptions.detectPause;
        state.port = this.port = { postMessage: () => {} };
      }
      connect() {}
      disconnect() {}
    },
  });
  const navigator = { mediaDevices: {
    async getUserMedia() {
      state.captures++;
      if (permission) await permission();
      const track = new Control();
      track.stop = () => state.released++;
      return { getTracks: () => [track], getAudioTracks: () => [track] };
    },
  }};
  async function apiFetch(url, options) {
    if (url === '/v1/voice/capabilities') return { local_transcription: installed };
    state.requests.push({url, options});
    return transcribe ? transcribe() : { text: 'hello' };
  }
  const sandbox = { document, window, navigator, apiFetch, AbortController, Event };
  state.voice = vm.runInNewContext(script('voice.js') + '\nchatVoice;', sandbox);
  state.voice.init();
  await tick();
  return state;
}

async function toDraft(s) {
  s.click('companion');
  assert.equal(s.captures, 0);
  assert.equal(s.follow.checked, false);
  s.input.value = '既有草稿';
  s.input.selectionEnd = 2;
  s.click('action');
  await tick();
  assert.equal(s.detectPause, true);
  await s.port.onmessage({ data: new Int16Array(160).buffer });
  assert.equal(s.released, 1);
  assert.equal(s.input.value, '既有hello草稿');
  assert.equal(s.requests.length, 1);
  assert.equal(s.requests[0].url, '/v1/voice/transcribe');
  assert.equal(s.panel.dataset.phase, 'draft');
}

function sendAndRead(s, text = '好。') {
  s.voice.beforeSend();
  s.input.value = '';
  s.voice.readAutomatically(text, s.voice.makeReadButton(text));
  assert.equal(s.utterances.at(-1).voice.localService, true);
  assert.equal(s.panel.dataset.phase, 'speaking');
}

test('companion needs local transcription and local Chinese playback', async () => {
  for (const opts of [{local: false}, {installed: false}, {}]) {
    const s = await client(opts);
    assert.equal(s.get('voice-companion').hidden, Object.keys(opts).length > 0);
    assert.equal(s.panel.hidden, true);
    assert.equal(s.captures, 0);
  }
});

test('voice draft, typed turn and history reading never implicitly opt in', async () => {
  const s = await client();
  await toDraft(s);
  sendAndRead(s);
  s.utterances.at(-1).onend();
  s.follow.checked = true;
  s.input.value = 'typed';
  sendAndRead(s);
  s.utterances.at(-1).onend();
  s.voice.makeReadButton('history').emit('click');
  s.utterances.at(-1).onend();
  assert.equal(s.captures, 1);
  assert.equal(s.timers.size, 0);
});

test('confirmed voice draft can resume only after the last chunk; exit closes capture', async () => {
  const s = await client();
  await toDraft(s);
  s.follow.checked = true;
  sendAndRead(s, '我在。继续说吧。');
  s.utterances.at(-1).onend();
  assert.equal(s.utterances.length, 2);
  assert.equal(s.timers.size, 0);
  assert.equal(s.captures, 1);
  s.utterances.at(-1).onend();
  s.timers.get(450)();
  await tick();
  assert.equal(s.captures, 2);
  s.click('exit');
  assert.equal(s.released, 2);
  assert.equal(s.follow.checked, false);
  assert.equal(s.panel.hidden, true);
});

test('interrupt cancels speech, ignores late events and releases the mic in background', async () => {
  const s = await client();
  await toDraft(s);
  s.follow.checked = true;
  sendAndRead(s);
  s.click('action');
  await tick();
  assert.equal(s.cancelled, 1);
  assert.equal(s.captures, 2);
  s.utterances[0].onend();
  assert.equal(s.panel.dataset.phase, 'recording');
  s.document.hidden = true;
  s.document.emit('visibilitychange');
  assert.equal(s.panel.hidden, true);
  assert.equal(s.released, 2);
  assert.equal(s.timers.size, 0);
});

test('uncheck, new text, exit or speech failure cancels automatic capture', async () => {
  for (const reason of ['uncheck', 'input', 'exit', 'error']) {
    const s = await client();
    await toDraft(s);
    s.follow.checked = true;
    sendAndRead(s);
    if (reason === 'error') s.utterances[0].onerror();
    else s.utterances[0].onend();
    if (reason === 'uncheck') {
      s.follow.checked = false;
      s.follow.emit('change');
    }
    if (reason === 'input') {
      s.input.value = 'editing';
      s.input.emit('input');
    }
    if (reason === 'exit') s.click('exit');
    assert.equal(s.timers.size, 0);
    assert.equal(s.captures, 1);
  }
});

test('permission denied or granted late never erases text or retains a stream', async () => {
  const denied = await client({ permission() { throw {name: 'NotAllowedError'}; } });
  denied.click('companion');
  denied.follow.checked = true;
  denied.input.value = 'draft';
  denied.click('action');
  await tick();
  assert.equal(denied.input.value, 'draft');
  assert.equal(denied.follow.checked, false);
  assert.match(denied.get('voice-status').textContent, /麦克风权限/);
  let resolve;
  const late = await client({permission: () => new Promise(r => { resolve = r; })});
  late.click('companion');
  late.click('action');
  late.click('exit');
  resolve();
  await tick();
  assert.equal(late.released, 1);
  assert.equal(late.port, undefined);
});

test('cancel aborts a pending upload and ignores its late transcription', async () => {
  let resolve;
  const s = await client({transcribe: () => new Promise(r => { resolve = r; })});
  s.click('companion');
  s.click('action');
  await tick();
  const upload = s.port.onmessage({data: new Int16Array(160).buffer});
  assert.equal(s.panel.dataset.phase, 'transcribing');
  assert.equal(s.released, 1);
  s.click('action');
  assert.equal(s.requests[0].options.signal.aborted, true);
  resolve({text: 'late'});
  await upload;
  assert.equal(s.input.value, '');
  assert.equal(s.timers.size, 0);
});

test('worklet ignores clicks, returns silence as empty, and ends after 1.3 seconds of quiet', () => {
  let Recorder;
  vm.runInNewContext(script('voice-recorder.js'), {
    sampleRate: 48000, AudioWorkletProcessor: class { port = {}; },
    registerProcessor(name, cls) { Recorder = cls; },
  });
  for (const [detectPause, activeFrames, frames] of [[true, 1, 0], [true, 7, 72], [false, 0, 1000]]) {
    const worklet = new Recorder({processorOptions: {detectPause}});
    const outputs = [];
    worklet.port.postMessage = buffer => outputs.push(buffer.byteLength);
    const frame = new Float32Array(960);
    for (let n = 0; n < 1001; n++) {
      frame.fill(n < activeFrames ? 0.5 : 0);
      if (!worklet.process([[frame]])) break;
    }
    assert.deepEqual(outputs, [frames * 320 * 2]);
  }
  const silent = new Recorder({processorOptions: {detectPause: true}});
  const output = [];
  silent.port.postMessage = buffer => output.push(buffer.byteLength);
  silent.process([[new Float32Array(960)]]);
  silent.port.onmessage({data: 'stop'});
  assert.deepEqual(output, [0]);
});
