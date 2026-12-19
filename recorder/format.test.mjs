import assert from 'node:assert/strict';
import test from 'node:test';
import { encodeCapture, eventFrame } from './format.mjs';

test('projects a delayed event onto the audio sample clock', () => {
  assert.equal(eventFrame(96, 100, 0.5, 48000), 23808);
});

test('writes a clipped mono PCM16 WAV and sorted, aligned JSON', () => {
  const { wav, truth } = encodeCapture([
    { frame: 100, samples: Float32Array.of(-2, -0.5, 0) },
    { frame: 104, samples: Float32Array.of(0.5, 2, 0.5) },
  ], [105, 99, 100, 106, 104], 48000, 106);

  const data = Buffer.from(wav);
  assert.equal(data.toString('ascii', 0, 4), 'RIFF');
  assert.equal(data.readUInt32LE(4), data.length - 8);
  assert.equal(data.toString('ascii', 8, 16), 'WAVEfmt ');
  assert.equal(data.readUInt16LE(20), 1);
  assert.equal(data.readUInt16LE(22), 1);
  assert.equal(data.readUInt32LE(24), 48000);
  assert.equal(data.readUInt16LE(34), 16);
  assert.equal(data.toString('ascii', 36, 40), 'data');
  assert.equal(data.readUInt32LE(40), 12);
  assert.deepEqual(Array.from({ length: 6 }, (_, i) => data.readInt16LE(44 + i * 2)),
    [-32768, -16384, 0, 0, 16384, 32767]);
  assert.deepEqual(truth, { version: 1, duration_s: 6 / 48000, events_s: [0, 4 / 48000, 5 / 48000] });
});

test('returns no export when no audio survived stopping', () => {
  assert.equal(encodeCapture([], [0], 48000, 100), null);
  assert.equal(encodeCapture([{ frame: 100, samples: Float32Array.of(1) }], [], 48000, 100), null);
});
