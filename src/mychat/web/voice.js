'use strict';

const chatVoice = (function () {
  const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  const synthesis = window.speechSynthesis && window.SpeechSynthesisUtterance
    ? window.speechSynthesis : null;
  let input;
  let microphone;
  let status;
  let companion;
  let session;
  let action;
  let follow;
  let autoplay;
  let capture = null;
  let playback = null;
  let autoRead = false;
  let pendingRead = null;
  let hasTranscript = false;
  let followTimer = null;
  let localRecognition = false;
  let desktopRecognition = false;
  const localCaptureSupported = window.isSecureContext
    && ['127.0.0.1', 'localhost', '[::1]'].includes(window.location.hostname)
    && typeof navigator.mediaDevices?.getUserMedia === 'function'
    && typeof window.AudioContext === 'function'
    && typeof window.AudioWorkletNode === 'function';

  const CAPTURE_ERRORS = {
    'not-allowed': '浏览器未获得麦克风权限。',
    'service-not-allowed': '浏览器已禁用语音转写服务。',
    'audio-capture': '无法使用麦克风，请检查设备连接和系统输入设置。',
    network: '浏览器语音服务连接失败。',
    'language-not-supported': '浏览器语音服务暂不支持当前语言。',
    'no-speech': '这次没有听到语音，可以重试。',
  };

  function announce(text) {
    if (status) status.textContent = text;
  }

  function announceCapture(text) {
    // The session panel has its own live status next to the microphone.
    announce(inSession() ? '' : text);
  }

  function captureFailure(text) {
    if (inSession()) follow.checked = false;
    const platform = navigator.userAgentData?.platform || navigator.platform;
    const alternative = /win/i.test(platform) ? '也可以按 Win+H 使用系统语音输入。' : '可以继续打字。';
    announce(text + alternative);
    input.focus();
  }

  function label(button, text) {
    (button.querySelector('.tool-label') || button).textContent = text;
    button.setAttribute('aria-label', text);
  }

  function inSession() {
    return session && !session.hidden;
  }

  function setPhase(phase) {
    if (!inSession()) return;
    const states = {
      ready: ['开始说话', '本机转写和朗读，确认后才发送文字'],
      starting: ['取消录音', '正在申请麦克风权限'],
      recording: ['说完了', '本机录音中，停顿后转写，最长 20 秒'],
      stopping: ['取消录音', '正在结束录音'],
      transcribing: ['取消转写', '麦克风已关闭，正在本机转写'],
      draft: ['继续说话', '可编辑草稿，确认后再发送'],
      speaking: ['打断并说话', '正在本机朗读回复'],
      resuming: ['继续说话', '即将开启麦克风'],
      finished: ['继续说话', '麦克风已关闭'],
    };
    session.dataset.phase = phase;
    action.textContent = states[phase][0];
    document.getElementById('voice-hint').textContent = states[phase][1];
  }

  function setAutoRead(enabled) {
    autoRead = enabled;
    if (!autoplay) return;
    autoplay.setAttribute('aria-pressed', String(enabled));
    label(autoplay, enabled ? '关闭自动朗读' : '自动朗读');
  }

  function cancelFollow() {
    window.clearTimeout(followTimer);
    followTimer = null;
  }

  function exit() {
    pendingRead = null;
    hasTranscript = false;
    stopListening();
    stopReading();
    if (inSession()) {
      session.hidden = true;
      follow.checked = false;
      companion.setAttribute('aria-expanded', 'false');
      autoplay.disabled = false;
    }
    announce('');
  }

  function beforeSend() {
    stopListening();
    stopReading();
    // Only a confirmed voice draft can arm another capture. In particular,
    // typing, replaying history and opening the panel mid-turn cannot.
    pendingRead = inSession() || autoRead
      ? { follow: inSession() && follow.checked && hasTranscript && Boolean(input.value.trim()) }
      : null;
    hasTranscript = false;
    setPhase('finished');
    announce('');
  }

  function toggleSession() {
    if (inSession()) {
      exit();
      return;
    }
    exit();
    setAutoRead(false);
    autoplay.disabled = true;
    session.hidden = false;
    companion.setAttribute('aria-expanded', 'true');
    follow.checked = false;
    setPhase(input.value ? 'draft' : 'ready');
    action.focus();
  }

  function clearCapture() {
    capture = null;
    setPhase(input.value ? 'draft' : 'finished');
    if (microphone) {
      microphone.setAttribute('aria-pressed', 'false');
      label(microphone, '语音输入');
    }
  }

  function stopListening() {
    if (!capture) return;
    const active = capture;
    clearCapture();
    try {
      active.abort();
    } catch (error) {
      // A browser may already have ended the session.
    }
    announce('');
  }

  function addTranscript(text) {
    // A selection left in the editor must not erase an existing draft.
    const end = input.selectionEnd;
    const prefix = /[a-z0-9]$/i.test(input.value.slice(0, end)) && /^[a-z0-9]/i.test(text) ? ' ' : '';
    const suffix = /[a-z0-9]$/i.test(text) && /^[a-z0-9]/i.test(input.value.slice(end)) ? ' ' : '';
    input.setRangeText(prefix + text + suffix, end, end, 'end');
    input.dispatchEvent(new Event('input', { bubbles: true }));
    hasTranscript = inSession();
    input.focus();
    setPhase('draft');
    announceCapture('转写已加入草稿');
  }

  function encodeWave(samples) {
    const wave = new ArrayBuffer(44 + samples.byteLength);
    const view = new DataView(wave);
    for (const [position, marker] of [[0, 'RIFF'], [8, 'WAVEfmt '], [36, 'data']]) {
      for (let index = 0; index < marker.length; index += 1) {
        view.setUint8(position + index, marker.charCodeAt(index));
      }
    }
    view.setUint32(4, wave.byteLength - 8, true);
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, 16000, true);
    view.setUint32(28, 32000, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    view.setUint32(40, samples.byteLength, true);
    for (let index = 0; index < samples.length; index += 1) {
      view.setInt16(44 + 2 * index, samples[index], true);
    }
    return wave;
  }

  function setupErrorMessage(error) {
    if (['NotAllowedError', 'SecurityError'].includes(error.name)) return CAPTURE_ERRORS['not-allowed'];
    if (['NotFoundError', 'NotReadableError', 'OverconstrainedError'].includes(error.name)) {
      return CAPTURE_ERRORS['audio-capture'];
    }
    return '无法启动本机录音。';
  }

  async function listenOnDesktop() {
    const controller = new AbortController();
    let stream = null;
    let context = null;
    let node = null;
    let timer = null;
    let phase = 'starting';

    function releaseAudio() {
      window.clearTimeout(timer);
      if (node) {
        node.port.onmessage = null;
        node.disconnect();
        node = null;
      }
      if (stream) {
        stream.getTracks().forEach((track) => track.stop());
        stream = null;
      }
      if (context && context.state !== 'closed') context.close().catch(() => {});
      context = null;
    }

    function fail(message) {
      if (capture !== local) return;
      clearCapture();
      local.abort();
      captureFailure(message);
    }

    const local = {
      stop() {
        if (phase === 'starting' || phase === 'transcribing') {
          stopListening();
        } else if (phase === 'recording') {
          phase = 'stopping';
          setPhase('stopping');
          node.port.postMessage('stop');
          window.clearTimeout(timer);
          timer = window.setTimeout(() => fail('录音未能正常结束，可以重试。'), 3000);
          label(microphone, '取消本机转写');
          announceCapture('正在结束录音…');
        } else {
          stopListening();
        }
      },
      abort() {
        controller.abort();
        releaseAudio();
      },
    };
    capture = local;
    setPhase('starting');
    microphone.setAttribute('aria-pressed', 'true');
    label(microphone, '取消录音');
    announceCapture('正在打开麦克风…');
    timer = window.setTimeout(() => fail('打开麦克风超时，可以重试。'), 15000);

    try {
      // Resume within the click gesture so audio can start after permission.
      context = new window.AudioContext();
      const started = context.resume();
      const module = context.audioWorklet.addModule('/voice-recorder.js');
      const mic = navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      }).then((permissionStream) => {
        if (capture !== local) {
          permissionStream.getTracks().forEach((track) => track.stop());
        } else {
          stream = permissionStream;
        }
      });
      await Promise.all([started, module, mic]);
      if (capture !== local) return;
      window.clearTimeout(timer);
      node = new window.AudioWorkletNode(context, 'mychat-voice-recorder', {
        channelCount: 1,
        channelCountMode: 'explicit',
        processorOptions: { detectPause: inSession() },
      });
      node.onprocessorerror = () => fail('本机录音中断，可以重试。');
      node.port.onmessage = async function (event) {
        if (capture !== local) return;
        const samples = new Int16Array(event.data);
        releaseAudio();
        if (samples.length === 0) {
          fail(CAPTURE_ERRORS['no-speech']);
          return;
        }
        phase = 'transcribing';
        setPhase('transcribing');
        label(microphone, '取消本机转写');
        announceCapture('正在本机转写…');
        timer = window.setTimeout(() => fail('本机转写超时，可以重试。'), 30000);
        try {
          const result = await apiFetch('/v1/voice/transcribe', {
            method: 'POST',
            headers: { 'Content-Type': 'audio/wav' },
            signal: controller.signal,
            body: encodeWave(samples),
          });
          if (capture !== local) return;
          const text = typeof result.text === 'string' ? result.text.trim() : '';
          if (!text) {
            fail('这次没有转写出文字，可以重试。');
            return;
          }
          clearCapture();
          local.abort();
          addTranscript(text);
        } catch (error) {
          fail(error.status === 503 ? '本机转写服务暂不可用。' : '本机转写失败，可以重试。');
        }
      };
      const source = context.createMediaStreamSource(stream);
      source.connect(node);
      // The processor outputs silence. Connecting keeps the audio graph active.
      node.connect(context.destination);
      stream.getAudioTracks().forEach((track) => {
        track.addEventListener('ended', () => fail(CAPTURE_ERRORS['audio-capture']), { once: true });
      });
      phase = 'recording';
      setPhase('recording');
      label(microphone, '停止录音并转写');
      announceCapture('本机录音中 · 最长 20 秒');
      timer = window.setTimeout(() => local.stop(), 20000);
    } catch (error) {
      fail(setupErrorMessage(error));
    }
  }

  function listen() {
    if (document.hidden) return;
    if (capture) {
      announceCapture('正在完成转写…');
      try {
        capture.stop();
      } catch (error) {
        stopListening();
      }
      return;
    }
    pendingRead = null;
    stopReading();
    if (desktopRecognition) {
      listenOnDesktop();
      return;
    }
    if (!Recognition) {
      captureFailure('此浏览器不支持语音转写。');
      return;
    }
    if (!localRecognition && !window.confirm('本机转写不可用。浏览器语音服务可能会将这段录音发送到云端。继续录音吗？')) return;
    let recognition;
    try {
      recognition = new Recognition();
    } catch (error) {
      captureFailure('未能开始语音转写。');
      return;
    }
    recognition.lang = document.documentElement.lang || 'zh-CN';
    recognition.interimResults = false;
    if (localRecognition) recognition.processLocally = true;
    let heardSpeech = false;
    let transcribed = false;
    recognition.onspeechstart = function () { heardSpeech = true; };
    recognition.onresult = function (event) {
      if (capture !== recognition) return;
      const parts = Array.from(event.results).slice(event.resultIndex);
      const text = parts.filter((part) => part.isFinal).map((part) => part[0].transcript.trim()).join(' ');
      if (parts.length) heardSpeech = true;
      if (!text) return;
      transcribed = true;
      addTranscript(text);
    };
    recognition.onerror = function (event) {
      if (capture !== recognition) return;
      clearCapture();
      if (event.error === 'no-speech' && heardSpeech) {
        captureFailure('检测到声音，但这次没有转写出文字。');
      } else {
        captureFailure(CAPTURE_ERRORS[event.error] || '语音转写中断。');
      }
    };
    recognition.onend = function () {
      if (capture !== recognition) return;
      clearCapture();
      if (!transcribed) {
        captureFailure(heardSpeech ? '检测到声音，但这次没有转写出文字。' : CAPTURE_ERRORS['no-speech']);
      }
    };
    capture = recognition;
    try {
      recognition.start();
      microphone.setAttribute('aria-pressed', 'true');
      label(microphone, '停止录音');
      announce(localRecognition ? '正在听… 在本机转写' : '正在听… 由浏览器语音服务转写');
    } catch (error) {
      clearCapture();
      captureFailure(error.name === 'NotAllowedError' || error.name === 'SecurityError'
        ? CAPTURE_ERRORS['not-allowed'] : '未能开始语音转写。');
    }
  }

  function clearPlayback(current) {
    playback = null;
    setPhase(input.value ? 'draft' : 'finished');
    current.button.setAttribute('aria-pressed', 'false');
    label(current.button, '朗读');
  }

  function stopReading() {
    cancelFollow();
    if (!playback) return;
    clearPlayback(playback);
    synthesis.cancel();
    announce('');
  }

  function localVoice() {
    const language = (document.documentElement.lang || 'zh-CN').toLowerCase();
    const voices = synthesis?.getVoices().filter((item) => item.localService) || [];
    return voices.find((item) => item.lang.toLowerCase() === language)
      || voices.find((item) => item.lang.toLowerCase().split('-')[0] === language.split('-')[0]);
  }

  function canResume() {
    return inSession() && follow.checked && !document.hidden && !capture && !playback
      && !input.value && !document.querySelector('dialog[open]') && desktopRecognition && localVoice();
  }

  function resumeAfterPlayback() {
    if (!canResume()) return;
    setPhase('resuming');
    // Leave a short gap so the last syllable is not transcribed as speech.
    followTimer = window.setTimeout(function () {
      followTimer = null;
      if (canResume()) listen();
      else setPhase(input.value ? 'draft' : 'finished');
    }, 450);
  }

  function read(text, button, resume = false) {
    pendingRead = null;
    stopReading();
    stopListening();
    const voice = localVoice();
    if (inSession() && !voice) {
      exit();
      announce('本机中文朗读暂不可用，已退出语音陪伴。');
      return;
    }
    // Some browser engines stop early on long utterances.
    const chunks = Array.from(text.matchAll(/[^。！？!?；;\n]{1,160}[。！？!?；;\n]?|[。！？!?；;]+/gu), (match) => match[0]);
    if (!chunks.length) return;
    const current = { button, index: 0, utterance: null, resume };
    const lang = document.documentElement.lang || 'zh-CN';
    playback = current;
    setPhase('speaking');
    button.setAttribute('aria-pressed', 'true');
    label(button, '停止朗读');
    announceCapture('正在朗读回复');

    function readNextChunk() {
      if (playback !== current) return;
      if (current.index === chunks.length) {
        clearPlayback(current);
        announce('');
        if (current.resume) resumeAfterPlayback();
        return;
      }
      const utterance = new window.SpeechSynthesisUtterance(chunks[current.index++]);
      current.utterance = utterance;
      utterance.lang = lang;
      if (voice) utterance.voice = voice;
      utterance.onend = function () {
        if (current.utterance === utterance) readNextChunk();
      };
      utterance.onerror = function () {
        if (playback !== current || current.utterance !== utterance) return;
        clearPlayback(current);
        announce('朗读未完成，回复可直接阅读。');
      };
      try {
        synthesis.speak(utterance);
      } catch (error) {
        utterance.onerror();
      }
    }

    readNextChunk();
  }

  function makeReadButton(text) {
    if (!synthesis || !text.trim()) return null;
    const button = document.createElement('button');
    button.className = 'turn-read';
    button.type = 'button';
    button.title = '由浏览器语音服务朗读';
    button.setAttribute('aria-pressed', 'false');
    label(button, '朗读');
    button.addEventListener('click', function () {
      if (playback && playback.button === button) stopReading();
      else read(text, button);
    });
    return button;
  }

  function checkCompanion() {
    const available = desktopRecognition && Boolean(localVoice());
    if (!available && inSession()) {
      exit();
      announce('本机语音暂不可用，已退出语音陪伴。');
    }
    companion.hidden = !available;
  }

  function cancelResume() {
    if (pendingRead) pendingRead.follow = false;
    if (playback) playback.resume = false;
    if (followTimer !== null) {
      cancelFollow();
      setPhase(input.value ? 'draft' : 'finished');
    }
  }

  function init() {
    input = document.getElementById('chat-message');
    microphone = document.getElementById('voice-input');
    status = document.getElementById('voice-status');
    autoplay = document.getElementById('voice-playback');
    companion = document.getElementById('voice-companion');
    session = document.getElementById('voice-session');
    action = document.getElementById('voice-action');
    follow = document.getElementById('voice-follow');
    follow.checked = false;
    follow.title = '确认发送语音草稿后，读完本轮回复会重新开启麦克风';
    companion.addEventListener('click', toggleSession);
    action.addEventListener('click', listen);
    document.getElementById('voice-exit').addEventListener('click', function () {
      exit();
      companion.focus();
    });
    follow.addEventListener('change', function () {
      if (!follow.checked) cancelResume();
    });
    input.addEventListener('input', function () {
      if (!input.value.trim()) hasTranscript = false;
      if (!inSession()) return;
      cancelResume();
      if (!capture && !playback) setPhase(input.value ? 'draft' : 'finished');
    });
    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape' && inSession() && !event.isComposing &&
          !document.querySelector('dialog[open], .chat-options[open]')) {
        exit();
        companion.focus();
      }
    });
    synthesis?.addEventListener('voiceschanged', checkCompanion);
    checkCompanion();
    const windows = /win/i.test(navigator.userAgentData?.platform || navigator.platform);
    if ((localCaptureSupported || Recognition || windows) && microphone && input) {
      microphone.hidden = false;
      microphone.title = Recognition
        ? '由浏览器语音服务处理录音，服务可能联网。转写结果先加入草稿。'
        : '系统语音输入';
      microphone.setAttribute('aria-pressed', 'false');
      microphone.addEventListener('click', listen);
      if (localCaptureSupported) {
        microphone.disabled = true;
        const capabilityCheck = new AbortController();
        const deadline = window.setTimeout(() => capabilityCheck.abort(), 6000);
        apiFetch('/v1/voice/capabilities', { signal: capabilityCheck.signal })
          .then(function (capabilities) {
            desktopRecognition = capabilities.local_transcription === true;
            if (desktopRecognition) microphone.title = '由 MyChat 在本机转写，结果先加入草稿。';
            checkCompanion();
          }).catch(function () {
            // Older servers may not advertise a desktop recognizer.
          }).finally(function () {
            window.clearTimeout(deadline);
            microphone.disabled = false;
            microphone.hidden = !desktopRecognition && !Recognition && !windows;
          });
      }
      if (typeof Recognition?.available === 'function' && 'processLocally' in Recognition.prototype) {
        const lang = document.documentElement.lang || 'zh-CN';
        Promise.resolve().then(() => Recognition.available({ langs: [lang], processLocally: true }))
          .then(function (availability) {
            if (availability !== 'available') return;
            localRecognition = true;
            if (!desktopRecognition) microphone.title = '在本机转写，转写结果先加入草稿。';
          }).catch(function () {
            // The browser service remains available when local probing fails.
          });
      }
    }
    if (synthesis && autoplay) {
      autoplay.hidden = false;
      autoplay.addEventListener('click', function () {
        setAutoRead(!autoRead);
        if (!autoRead) {
          pendingRead = null;
          stopReading();
        }
      });
    }
    window.addEventListener('pagehide', exit);
    document.addEventListener('visibilitychange', function () {
      if (document.hidden) exit();
    });
  }

  function readAutomatically(text, button) {
    const request = pendingRead;
    pendingRead = null;
    if (request && !document.hidden && (inSession() || autoRead) && button && !capture && !playback) {
      read(text, button, request.follow);
    }
  }

  return { init, makeReadButton, readAutomatically, beforeSend, exit, stopListening, stopReading };
}());
