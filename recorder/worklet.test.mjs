import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { runInNewContext } from 'node:vm';

const script = await readFile(new URL('./capture-worklet.mjs', import.meta.url), 'utf8');

function processor(maxFrames) {
  let Processor;
  const messages = [];
  const scope = {
    AudioWorkletProcessor: class {
      port = { postMessage: message => messages.push(message) };
    },
    registerProcessor: (_name, implementation) => { Processor = implementation; },
  };
  runInNewContext(script, scope);
  const worklet = new Processor({ processorOptions: { maxFrames } });
  return {
    messages,
    record(frame, samples) {
      scope.currentFrame = frame;
      return worklet.process([[Float32Array.from(samples)]]);
    },
    recordChannels(frame, channels) {
      scope.currentFrame = frame;
      return worklet.process([channels.map(channel => Float32Array.from(channel))]);
    },
    stop: () => worklet.port.onmessage(),
  };
}

test('worklet stops at the sample limit and flushes its final block', () => {
  const capture = processor(5);
  assert.equal(capture.record(128, [1, 2, 3]), true);
  assert.equal(capture.record(131, [4, 5, 6]), false);
  const [audio, end] = capture.messages;
  assert.equal(audio.frame, 128);
  assert.deepEqual(Array.from(audio.samples), [1, 2, 3, 4, 5]);
  assert.equal(end.done, true);
  assert.equal(end.limitReached, true);
  capture.stop();
  assert.equal(capture.messages.length, 2);
});

test('worklet preserves absolute frames across gaps and manual stop', () => {
  const capture = processor(100);
  capture.record(128, [1, 2]);
  capture.record(132, [3, 4]);
  capture.stop();
  const [first, second, end] = capture.messages;
  assert.equal(first.frame, 128);
  assert.equal(second.frame, 132);
  assert.deepEqual(Array.from(second.samples), [3, 4]);
  assert.equal(end.done, true);
  assert.equal(end.limitReached, false);
});


test('selects an active channel without cancelling opposite phases', () => {
  const capture = processor(100);
  capture.recordChannels(0, [[0.5, -0.5], [-0.5, 0.5]]);
  capture.recordChannels(2, [[0, 0], [0.75, -0.75]]);
  capture.stop();
  assert.deepEqual(Array.from(capture.messages[0].samples), [0.5, -0.5, 0.75, -0.75]);
});

test('keeps a similar channel stable and switches when another is stronger', () => {
  const capture = processor(100);
  capture.recordChannels(0, [[0, 0], [1, 1]]);
  capture.recordChannels(2, [[1, 1], [-0.98, -0.98]]);
  capture.recordChannels(4, [[1, 1], [-0.5, -0.5]]);
  capture.stop();
  const samples = Array.from(capture.messages[0].samples);
  assert.deepEqual(samples.slice(0, 2), [1, 1]);
  assert.ok(samples[2] < -0.97 && samples[3] < -0.97);
  assert.deepEqual(samples.slice(4), [1, 1]);
});

test('handles absent channels and returns to mono after multichannel input', () => {
  const capture = processor(100);
  assert.equal(capture.recordChannels(0, []), true);
  capture.recordChannels(10, [[0], [1]]);
  capture.recordChannels(11, [[0.5]]);
  capture.stop();
  assert.equal(capture.messages[0].frame, 10);
  assert.deepEqual(Array.from(capture.messages[0].samples), [1, 0.5]);
});
