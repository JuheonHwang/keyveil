export function eventFrame(eventMs, nowMs, audioSeconds, sampleRate) {
  return Math.round((audioSeconds - Math.max(0, nowMs - eventMs) / 1000) * sampleRate);
}

export function encodeCapture(chunks, events, sampleRate, stopFrame, timing) {
  if (!chunks.length) return null;
  const firstFrame = chunks[0].frame;
  const last = chunks.at(-1);
  const endFrame = Math.min(stopFrame, last.frame + last.samples.length);
  const frames = endFrame - firstFrame;
  if (frames <= 0) return null;

  const wav = new DataView(new ArrayBuffer(44 + frames * 2));
  for (const [offset, label] of [[0, 'RIFF'], [8, 'WAVE'], [12, 'fmt '], [36, 'data']]) {
    for (let i = 0; i < label.length; i++) wav.setUint8(offset + i, label.charCodeAt(i));
  }
  wav.setUint32(4, wav.byteLength - 8, true);
  wav.setUint32(16, 16, true);
  wav.setUint16(20, 1, true);
  wav.setUint16(22, 1, true);
  wav.setUint32(24, sampleRate, true);
  wav.setUint32(28, sampleRate * 2, true);
  wav.setUint16(32, 2, true);
  wav.setUint16(34, 16, true);
  wav.setUint32(40, frames * 2, true);
  for (const { frame, samples } of chunks) {
    for (let i = 0; i < samples.length && frame + i < endFrame; i++) {
      const sample = Math.max(-1, Math.min(1, samples[i]));
      wav.setInt16(44 + 2 * (frame + i - firstFrame),
        Math.round(sample * (sample < 0 ? 32768 : 32767)), true);
    }
  }

  const aligned = values => values.filter(frame => frame >= firstFrame && frame < endFrame)
    .sort((a, b) => a - b)
    .map(frame => (frame - firstFrame) / sampleRate);

  return {
    wav: wav.buffer,
    truth: {
      version: 1,
      duration_s: frames / sampleRate,
      events_s: aligned(events),
      ...(timing && { releases_s: aligned(timing.releases), scenario: timing.scenario }),
    },
  };
}

export function wavSegment(wav, time) {
  const header = new DataView(wav);
  const rate = header.getUint32(24, true);
  const frames = header.getUint32(40, true) / 2;
  const start = Math.max(0, Math.floor((time - 0.2) * rate));
  const end = Math.min(frames, Math.ceil((time + 0.25) * rate));
  if (end <= start) return null;

  const pcm = wav.slice(44 + start * 2, 44 + end * 2);
  const segmentHeader = wav.slice(0, 44);
  const view = new DataView(segmentHeader);
  view.setUint32(4, 36 + pcm.byteLength, true);
  view.setUint32(40, pcm.byteLength, true);
  return new Blob([segmentHeader, pcm], { type: 'audio/wav' });
}
