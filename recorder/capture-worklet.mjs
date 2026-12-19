class CaptureProcessor extends AudioWorkletProcessor {
  constructor({ processorOptions: { maxFrames } }) {
    super();
    this.maxFrames = maxFrames;
    this.firstFrame = null;
    this.used = 0;
    this.buffer = new Float32Array(2048);
    this.done = false;
    this.port.onmessage = () => this.finish();
  }

  flush() {
    if (!this.used) return;
    const samples = this.buffer.slice(0, this.used);
    this.port.postMessage({ frame: this.bufferFrame, samples }, [samples.buffer]);
    this.used = 0;
  }

  finish(limitReached = false) {
    if (this.done) return;
    this.done = true;
    this.flush();
    this.port.postMessage({ done: true, limitReached });
  }

  process(inputs) {
    if (this.done) return false;
    const [channel] = inputs[0];
    if (!channel) return true;
    if (this.firstFrame === null) this.firstFrame = currentFrame;
    if (this.used && currentFrame !== this.bufferFrame + this.used) this.flush();
    const available = Math.min(channel.length, this.firstFrame + this.maxFrames - currentFrame);
    for (let i = 0; i < available; i++) {
      if (!this.used) this.bufferFrame = currentFrame + i;
      this.buffer[this.used++] = channel[i];
      if (this.used === this.buffer.length) this.flush();
    }
    if (currentFrame + channel.length >= this.firstFrame + this.maxFrames) this.finish(true);
    return !this.done;
  }
}

registerProcessor('keyveil-capture', CaptureProcessor);
