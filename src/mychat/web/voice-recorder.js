'use strict';

const OUTPUT_RATE = 16000;
const MAX_SECONDS = 20;
const FRAME_SAMPLES = OUTPUT_RATE / 50; // 20 ms

// Only the opt-in conversation uses endpoint detection. A few consecutive
// voiced frames reject isolated clicks, and short pauses stay in the draft.
class PauseDetector {
  constructor() {
    this.energy = 0;
    this.activeFrames = 0;
    this.silentFrames = 0;
    this.started = false;
  }

  check(sample, length) {
    this.energy += sample * sample;
    if (length % FRAME_SAMPLES !== 0) return false;
    const voiced = this.energy >= FRAME_SAMPLES * 0.01 ** 2;
    this.energy = 0;
    if (voiced) {
      this.silentFrames = 0;
      this.activeFrames++;
      if (this.activeFrames >= 5) this.started = true;
    } else {
      this.silentFrames++;
      this.activeFrames = 0;
    }
    return this.started ? this.silentFrames >= 65 : length >= OUTPUT_RATE * 8;
  }
}

class MyChatVoiceRecorder extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.pause = options?.processorOptions?.detectPause ? new PauseDetector() : null;
    this.samples = new Int16Array(OUTPUT_RATE * MAX_SECONDS);
    this.length = 0;
    this.finished = false;
    this.windowSize = sampleRate / OUTPUT_RATE;
    this.windowRemaining = this.windowSize;
    this.sampleSum = 0;
    this.port.onmessage = (event) => {
      if (event.data === 'stop') this.finish();
    };
  }

  finish() {
    if (this.finished) return;
    this.finished = true;
    // Apply the silence check to manual stops as well as automatic pauses.
    if (this.pause && !this.pause.started) this.length = 0;
    const pcm = this.samples.slice(0, this.length);
    this.port.postMessage(pcm.buffer, [pcm.buffer]);
  }

  process(inputs) {
    if (this.finished) return false;
    const input = inputs[0][0];
    if (!input) return true;
    // Average each output interval to downsample at the input device's rate.
    for (const value of input) {
      let remaining = 1;
      while (remaining >= this.windowRemaining) {
        this.sampleSum += value * this.windowRemaining;
        const sample = Math.max(-1, Math.min(1, this.sampleSum / this.windowSize));
        this.samples[this.length++] = Math.round(sample * (sample < 0 ? 32768 : 32767));
        if (this.pause?.check(sample, this.length)) {
          this.finish();
          return false;
        }
        if (this.length === this.samples.length) {
          this.finish();
          return false;
        }
        remaining -= this.windowRemaining;
        this.windowRemaining = this.windowSize;
        this.sampleSum = 0;
      }
      this.windowRemaining -= remaining;
      this.sampleSum += value * remaining;
    }
    return true;
  }
}

registerProcessor('mychat-voice-recorder', MyChatVoiceRecorder);
