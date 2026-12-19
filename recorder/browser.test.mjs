import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import test from 'node:test';

const mime = {
  'index.html': 'text/html',
  'style.css': 'text/css',
  'recorder.mjs': 'text/javascript',
  'capture-worklet.mjs': 'text/javascript',
  'format.mjs': 'text/javascript',
};
const previewText = '한글 입력 미리보기';

async function until(check, label) {
  const deadline = Date.now() + 8000;
  while (Date.now() < deadline) {
    const result = await check();
    if (result) return result;
    await delay(30);
  }
  throw new Error(`Timed out waiting for ${label}`);
}

function download(profile, name) {
  return until(async () => {
    const bytes = await readFile(join(profile, name)).catch(() => null);
    if (!bytes) return;
    if (name.endsWith('.wav')) {
      if (bytes.length >= 44 && bytes.length === bytes.readUInt32LE(40) + 44) return bytes;
    } else if (bytes.at(-1) === 10) {
      return bytes.toString('utf8');
    }
  }, `${name} download`);
}

async function connect(url) {
  const socket = new WebSocket(url);
  await once(socket, 'open');
  let nextId = 0;
  const pending = new Map();
  socket.addEventListener('message', ({ data }) => {
    const { id, result, error } = JSON.parse(data);
    const request = pending.get(id);
    if (!request) return;
    pending.delete(id);
    if (error) request.reject(new Error(`${request.method}: ${error.message}`));
    else request.resolve(result);
  });
  return {
    close: () => socket.close(),
    send(method, params = {}) {
      const id = ++nextId;
      return new Promise((resolve, reject) => {
        pending.set(id, { method, resolve, reject });
        socket.send(JSON.stringify({ id, method, params }));
      });
    },
  };
}

async function openRecorder(t, { serverMode = false, onCapture, silent = false } = {}) {
  const profile = await mkdtemp(join(tmpdir(), 'keyveil-chrome-'));
  const server = createServer(async (request, response) => {
    if (request.url === '/api/captures' && onCapture) {
      const chunks = [];
      for await (const chunk of request) chunks.push(chunk);
      onCapture({ method: request.method, headers: request.headers,
        body: Buffer.concat(chunks).toString('utf8'), response });
      return;
    }
    const name = request.url.slice(1) || 'index.html';
    if (!Object.hasOwn(mime, name)) {
      response.writeHead(404).end();
      return;
    }
    let contents = await readFile(new URL(name, import.meta.url), 'utf8');
    if (name === 'index.html' && serverMode) {
      contents = contents.replace('<!--KEYVEIL_SERVER-->', '<meta name="keyveil-server" content="enabled">');
    }
    response.writeHead(200, { 'Content-Type': mime[name] }).end(contents);
  });
  server.listen(0, '127.0.0.1');
  t.after(() => server.close());
  await once(server, 'listening');

  const chrome = spawn(process.env.CHROME_BIN ??
    (process.platform === 'darwin' ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' : 'google-chrome'),
  ['--headless', '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--disable-background-networking',
    '--no-first-run', '--no-default-browser-check', '--disable-sync',
    '--proxy-server=http://127.0.0.1:9', '--proxy-bypass-list=127.0.0.1;localhost',
    '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE localhost',
    '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', 'about:blank'],
  { stdio: 'ignore' });
  const closed = once(chrome, 'close');
  closed.catch(() => {});
  t.after(async () => {
    chrome.kill();
    await closed.catch(() => {});
    await rm(profile, { recursive: true, force: true });
  });
  const port = await Promise.race([closed.then(() => { throw new Error('Chrome exited'); }),
    until(async () => {
      const info = await readFile(join(profile, 'DevToolsActivePort'), 'utf8').catch(() => '');
      return info.split('\n')[0];
    }, 'DevTools port')]);
  const tabs = await fetch(`http://127.0.0.1:${port}/json/list`).then(response => response.json());
  const cdp = await connect(tabs.find(tab => tab.type === 'page').webSocketDebuggerUrl);
  t.after(() => cdp.close());

  const evaluate = async (expression, userGesture = false) => {
    const result = await cdp.send('Runtime.evaluate', { expression, userGesture, returnByValue: true, awaitPromise: true });
    assert.ok(!result.exceptionDetails, result.exceptionDetails?.exception?.description);
    return result.result.value;
  };
  await cdp.send('Page.enable');
  await cdp.send('Page.addScriptToEvaluateOnNewDocument', { source: `
    window.micCalls = 0;
    window.micConstraints = [];
    window.tracks = [];
    window.silentMic = ${silent};
    navigator.mediaDevices.enumerateDevices = async () => [
      { kind: 'audioinput', deviceId: 'default', label: 'Fake default' },
      { kind: 'audioinput', deviceId: 'mic-a', label: 'Fake microphone A' },
      { kind: 'audioinput', deviceId: 'mic-b', label: 'Fake microphone B' },
      { kind: 'audiooutput', deviceId: 'speaker', label: 'Fake speaker' },
    ];
    navigator.mediaDevices.getUserMedia = async constraints => {
      window.micCalls++;
      window.micConstraints.push(constraints);
      const context = new AudioContext();
      await context.resume();
      const tone = context.createOscillator();
      const gain = context.createGain();
      gain.gain.value = window.silentMic ? 0 : 0.1;
      const output = context.createMediaStreamDestination();
      tone.connect(gain).connect(output);
      tone.start();
      const [track] = output.stream.getAudioTracks();
      Object.defineProperty(track, 'label', { value: 'Actual fake input' });
      const stop = track.stop.bind(track);
      track.stop = () => {
        stop();
        if (context.state !== 'closed') context.close().catch(() => {});
      };
      window.tracks.push(track);
      return output.stream;
    };
  ` });
  await cdp.send('Page.navigate', { url: `http://127.0.0.1:${server.address().port}/` });
  await until(() => evaluate('document.readyState === "complete" && !!document.querySelector("#start")'), 'page load');
  const text = id => evaluate(`document.getElementById(${JSON.stringify(id)}).textContent`);
  const click = id => evaluate(`document.getElementById(${JSON.stringify(id)}).click()`, true);
  const press = async (key, options = {}) => {
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', key, ...options });
    if (!options.autoRepeat) await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', key });
  };
  const preview = () => evaluate(`(() => {
    const pad = document.querySelector('#pad');
    return { value: pad.value, readOnly: pad.readOnly };
  })()`);
  const insert = text => cdp.send('Input.insertText', { text });
  const assertCleared = async () => assert.deepEqual(await preview(), { value: '', readOnly: true });

  return { cdp, click, evaluate, press, profile, text, preview, insert, assertCleared };
}

test('Chrome exports aligned fake-mic data and releases tracks on exit', { timeout: 45000 }, async t => {
  const requests = [];
  const { cdp, click, evaluate, press, profile, text, preview, insert, assertCleared } = await openRecorder(t, {
    onCapture: request => {
      requests.push(request);
      request.response.writeHead(500).end();
    },
  });
  assert.equal(await evaluate('document.querySelector("#server-notice").hidden'), true);
  await assertCleared();
  await press('a');
  assert.equal(await text('counter'), '누름 0 · 뗌 0');
  assert.equal(await evaluate('micCalls'), 0);
  await click('start');
  await until(async () => (await text('status')) === '녹음 중', 'fake microphone');
  assert.equal(await evaluate('document.activeElement.id'), 'pad');
  await delay(180);
  await press('a');
  await press('a', { autoRepeat: true });
  await press('b');
  assert.equal(await text('counter'), '누름 2 · 뗌 2');
  await insert(previewText);
  assert.deepEqual(await preview(), { value: previewText, readOnly: false });
  await delay(180);

  await press('Tab', { windowsVirtualKeyCode: 9, code: 'Tab' });
  await assertCleared();
  await until(() => evaluate('!document.querySelector("#downloads").hidden'), 'downloads after pad blur');
  assert.deepEqual(await evaluate('tracks.map(track => track.readyState)'), ['ended']);
  await cdp.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: profile });
  await click('wav');
  await click('json');
  const wav = await download(profile, 'capture.wav');
  const json = await download(profile, 'capture.json');
  assert.ok(!json.includes(previewText));
  const truth = JSON.parse(json);
  assert.equal(wav.toString('ascii', 0, 4), 'RIFF');
  assert.equal(wav.readUInt16LE(20), 1);
  assert.equal(wav.readUInt16LE(22), 1);
  assert.equal(wav.readUInt16LE(34), 16);
  const sampleRate = wav.readUInt32LE(24);
  assert.equal(wav.readUInt32LE(40), wav.length - 44);
  assert.ok(wav.subarray(44).some(byte => byte !== 0));
  assert.deepEqual(Object.keys(truth).sort(), ['duration_s', 'events_s', 'releases_s', 'scenario', 'version']);
  assert.equal(truth.version, 1);
  assert.equal(truth.scenario, 'B');
  assert.equal(truth.releases_s.length, 2);
  assert.ok(truth.releases_s.every((time, i, releases) =>
    time > 0 && time < truth.duration_s && (i === 0 || time >= releases[i - 1])));
  assert.equal(truth.duration_s, (wav.length - 44) / 2 / sampleRate);
  assert.ok(truth.events_s.length >= 2 && truth.events_s.length <= 3);
  assert.ok(truth.events_s[0] > 0);
  assert.ok(truth.events_s.every((time, i, events) =>
    time < truth.duration_s && (i === 0 || time >= events[i - 1])));

  await click('discard');
  assert.equal(await evaluate('document.querySelector("#downloads").hidden'), true);
  assert.equal(await evaluate('document.querySelector("#wav").hasAttribute("href")'), false);
  await click('start');
  await until(async () => (await text('status')) === '녹음 중', 'second recording');
  await insert(previewText);
  await delay(120);
  await evaluate('window.dispatchEvent(new Event("blur"))');
  await assertCleared();
  await until(() => evaluate('!document.querySelector("#downloads").hidden'), 'downloads after window blur');
  assert.deepEqual(await evaluate('tracks.map(track => track.readyState)'), ['ended', 'ended']);

  await click('discard');
  await click('start');
  await until(async () => (await text('status')) === '녹음 중', 'third recording');
  await insert(previewText);
  await delay(120);
  await evaluate(`Object.defineProperty(document, 'hidden', { value: true });
    document.dispatchEvent(new Event('visibilitychange'))`);
  await assertCleared();
  await until(() => evaluate('!document.querySelector("#downloads").hidden'), 'downloads after tab loss');
  assert.deepEqual(await evaluate('tracks.map(track => track.readyState)'), ['ended', 'ended', 'ended']);
  assert.deepEqual(requests, []);
});

test('Chrome saves only finished microphone captures and retries with the same downloads', { timeout: 45000 }, async t => {
  const requests = [];
  const { cdp, click, evaluate, press, profile, text, preview, insert, assertCleared } = await openRecorder(t, {
    serverMode: true,
    onCapture: request => requests.push(request),
  });
  assert.equal(await evaluate('document.title'), 'KeyVeil · 타이핑 녹음');
  assert.equal(await evaluate('document.querySelector("#server-notice").hidden'), false);
  assert.match(await text('server-notice'), /Mac mini에 녹음 종료 시 자동 저장/);
  await cdp.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: profile });

  await click('timing');
  await press('a');
  await insert(previewText);
  assert.deepEqual(await preview(), { value: previewText, readOnly: false });
  await click('stop');
  await assertCleared();
  assert.match(await text('status'), /시점 기록 완료/);
  assert.equal(await evaluate('document.querySelector("#json").download'), 'timing.json');
  await click('discard');
  await evaluate(`
    const getUserMedia = navigator.mediaDevices.getUserMedia;
    const permission = new Promise(resolve => { window.allowMic = resolve; });
    navigator.mediaDevices.getUserMedia = async constraints => {
      await permission;
      return getUserMedia(constraints);
    };
  `);
  await click('start');
  assert.equal(await text('status'), '마이크 연결 중');
  assert.equal(await evaluate('document.activeElement.id'), 'pad');
  await insert(previewText);
  await assertCleared();
  await evaluate('allowMic()');
  await until(async () => (await text('status')) === '녹음 중', 'fake microphone');
  await delay(180);
  await cdp.send('Input.imeSetComposition', { text: 'ㅎ', selectionStart: 1, selectionEnd: 1 });
  assert.deepEqual(await preview(), { value: 'ㅎ', readOnly: false });
  await cdp.send('Input.imeSetComposition', { text: '한', selectionStart: 1, selectionEnd: 1 });
  assert.deepEqual(await preview(), { value: '한', readOnly: false });
  await insert('한');
  await insert('x');
  await press('Backspace', { windowsVirtualKeyCode: 8, code: 'Backspace' });
  assert.deepEqual(await preview(), { value: '한', readOnly: false });
  await press('Enter', { windowsVirtualKeyCode: 13, code: 'Enter', text: '\r' });
  await insert(previewText);
  assert.deepEqual(await preview(), { value: `한\n${previewText}`, readOnly: false });
  await delay(500);
  assert.equal(requests.length, 0);

  await click('stop');
  await assertCleared();
  const first = await until(() => requests[0], 'automatic POST');
  assert.ok(!first.body.includes(previewText));
  assert.equal(first.method, 'POST');
  assert.equal(first.headers['content-type'], 'application/json');
  assert.equal(first.headers['x-keyveil'], '1');
  assert.equal(await evaluate('document.querySelector("#discard").disabled && document.querySelector("#start").disabled'), true);
  assert.equal(await evaluate('window.dispatchEvent(new Event("beforeunload", { cancelable: true }))'), false);
  await click('wav');
  await click('json');
  const wav = await download(profile, 'capture.wav');
  const json = await download(profile, 'capture.json');
  assert.ok(!json.includes(previewText));
  const truth = JSON.parse(json);
  assert.deepEqual(Object.keys(truth).sort(), ['duration_s', 'events_s', 'releases_s', 'scenario', 'version']);
  assert.deepEqual(JSON.parse(first.body), { wav_base64: wav.toString('base64'), truth });
  assert.ok(truth.events_s.length > 0);

  first.response.writeHead(503).end();
  await until(async () => /저장을 확인할 수 없습니다/.test(await text('save-status')), 'failed save status');
  assert.equal(await evaluate('document.querySelector("#retry").hidden'), false);
  assert.equal(await evaluate('document.querySelector("#downloads").hidden'), false);
  await click('retry');
  const second = await until(() => requests[1], 'retry POST');
  assert.equal(second.body, first.body);
  const entry = {
    metrics: { precision: 0.5, recall: 0.5, f1: 0.5, median_abs_error_ms: 12, tp: 1, fp: 2, fn: 1 },
    fp_s: [0.24, 0.32], fn_s: [0.18], release_s: [0.32],
  };
  const empty = {
    metrics: { precision: null, recall: 0, f1: null, median_abs_error_ms: null, tp: 0, fp: 0, fn: 1 },
    fp_s: [], fn_s: [0.18], release_s: [],
  };
  second.response.writeHead(201, { 'Content-Type': 'application/json' }).end(JSON.stringify({
    id: 'mock-capture',
    analysis: { offset_ms: 8, offset_reliable: true, detectors: {
      baseline: entry, flux: empty, adaptive: entry, neural: entry,
    } },
  }));
  await until(async () => /저장 완료 · ID mock-capture/.test(await text('save-status')), 'success status');
  assert.equal(await evaluate('document.querySelector("#retry").hidden && !document.querySelector("#discard").disabled'), true);
  assert.equal(await evaluate('window.dispatchEvent(new Event("beforeunload", { cancelable: true }))'), true);
  assert.equal(await evaluate('document.querySelector("#benchmark").hidden'), false);
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: 360, height: 740, deviceScaleFactor: 1, mobile: true });
  assert.equal(await evaluate('document.documentElement.scrollWidth <= innerWidth'), true);
  assert.match(await text('benchmark-offset'), /이번 녹음에서 추정한 보정값 8.0 ms/);
  assert.match(await text('metrics'), /정밀도0.50/);
  assert.match(await text('event-kind'), /키를 뗀 소리 가능성 · 1/);
  assert.match(await text('event-time'), /1 \/ 2 · 0.240초/);
  assert.equal(await evaluate('document.querySelector("#previous-event").disabled'), true);
  await click('next-event');
  assert.match(await text('event-time'), /2 \/ 2 · 0.320초/);
  await click('previous-event');
  await evaluate(`window.selectResult = (id, value) => {
    const select = document.getElementById(id);
    select.value = value;
    select.dispatchEvent(new Event('change'));
  }; void 0;`);
  await evaluate('selectResult("event-kind", "fn_s")');
  assert.match(await text('event-time'), /1 \/ 1 · 0.180초/);
  await evaluate('selectResult("event-kind", "release_s")');
  await click('play-event');
  const clipUrl = await evaluate('document.querySelector("#segment").src');
  assert.match(clipUrl, /^blob:/);
  await until(() => evaluate(`(() => {
    const audio = document.querySelector('#segment');
    return audio.currentTime > 0 && audio.duration > .44 && audio.duration < .46;
  })()`), 'local event segment');
  await until(() => evaluate('!document.querySelector("#segment").hasAttribute("src")'), 'clip ended and cleared');
  await evaluate('selectResult("detector", "flux")');
  assert.match(await text('metrics'), /정밀도—/);
  assert.match(await text('event-time'), /이 유형의 이벤트가 없습니다/);
  assert.equal(await evaluate('document.querySelector("#play-event").disabled'), true);
  await evaluate('selectResult("detector", "neural")');
  await click('play-event');
  await evaluate('selectResult("event-kind", "fp_s")');
  assert.equal(await evaluate('!document.querySelector("#segment").hasAttribute("src")'), true);
  await click('play-event');
  await click('discard');
  assert.equal(await evaluate(`document.querySelector('#benchmark').hidden &&
    document.querySelector('#segment').paused && !document.querySelector('#segment').hasAttribute('src') &&
    !document.querySelector('#playback').hasAttribute('src')`), true);
  assert.equal(await evaluate(`performance.getEntriesByType('resource')
    .filter(entry => entry.initiatorType === 'fetch').length`), 2);
  assert.equal(requests.length, 2);
});

test('Chrome blocks silent WAV upload and records again from a different input', { timeout: 45000 }, async t => {
  const requests = [];
  const { cdp, click, evaluate, press, profile, text, insert, assertCleared } = await openRecorder(t, {
    serverMode: true,
    silent: true,
    onCapture: request => {
      requests.push(request);
      request.response.writeHead(201, { 'Content-Type': 'application/json' }).end('{"id":"audible"}');
    },
  });
  assert.equal(await evaluate('micCalls'), 0);
  await press('a');
  await click('refresh');
  await until(async () => /새로고침했습니다/.test(await text('device-status')), 'microphone refresh');
  assert.deepEqual(await evaluate('tracks.map(track => track.readyState)'), ['ended']);
  assert.deepEqual(await evaluate('Array.from(document.querySelector("#device").options, option => option.value)'),
    ['', 'mic-a', 'mic-b']);

  await evaluate('document.querySelector("#device").value = "mic-a"; document.querySelector("#processing").value = "raw"');
  await click('start');
  await until(async () => (await text('status')) === '녹음 중', 'silent fake microphone');
  assert.equal(await text('track-label'), 'Actual fake input');
  await until(() => evaluate('!document.querySelector("#no-signal").hidden'), 'one second without signal');
  assert.equal(await text('level'), '−∞ dBFS');
  await delay(150);
  await insert(previewText);
  await click('stop');
  await assertCleared();
  await until(async () => /무음 녹음/.test(await text('status')), 'silent WAV rejection');
  assert.equal(await evaluate('document.querySelector("#retry").hidden'), true);
  assert.equal(await evaluate('document.querySelector("#rerecord").disabled'), false);
  await until(() => evaluate('document.querySelector("#playback").readyState >= 2'), 'blob audio playback');
  await evaluate('document.querySelector("#playback").play()', true);
  await until(() => evaluate('document.querySelector("#playback").currentTime > 0'), 'audio playback progress');
  await cdp.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: profile });
  await click('wav');
  await click('json');
  const wav = await download(profile, 'capture.wav');
  assert.ok(wav.subarray(44).every(byte => byte === 0));
  const silentTruth = JSON.parse(await download(profile, 'capture.json'));
  assert.ok(silentTruth.duration_s >= 1);
  assert.deepEqual(requests, []);

  const previousUrl = await evaluate('document.querySelector("#playback").src');
  await evaluate('silentMic = false; document.querySelector("#device").value = "mic-b"; document.querySelector("#processing").value = "default"');
  await click('rerecord');
  await until(async () => (await text('status')) === '녹음 중', 'audible fake microphone');
  await until(async () => /^-\d+\.\d dBFS$/.test(await text('level')), 'PCM level');
  assert.equal(await evaluate(`(() => {
    const canvas = document.querySelector('#waveform');
    return canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data.some(byte => byte !== 0);
  })()`), true);
  assert.equal(await evaluate('document.querySelector("#no-signal").hidden'), true);
  await evaluate('Object.defineProperty(tracks.at(-1), "muted", { value: true, configurable: true }); tracks.at(-1).dispatchEvent(new Event("mute"))');
  assert.equal(await evaluate('document.querySelector("#no-signal").hidden'), false);
  await evaluate('delete tracks.at(-1).muted; tracks.at(-1).dispatchEvent(new Event("unmute"))');
  await until(() => evaluate('document.querySelector("#no-signal").hidden'), 'unmuted signal');
  await click('stop');
  await until(async () => /저장 완료 · ID audible/.test(await text('save-status')), 'audible WAV upload');
  assert.deepEqual(await evaluate('micConstraints'), [
    { audio: true, video: false },
    { audio: { deviceId: { exact: 'mic-a' }, echoCancellation: false, noiseSuppression: false, autoGainControl: false }, video: false },
    { audio: { deviceId: { exact: 'mic-b' } }, video: false },
  ]);
  assert.deepEqual(await evaluate('tracks.map(track => track.readyState)'), ['ended', 'ended', 'ended']);
  assert.notEqual(await evaluate('document.querySelector("#playback").src'), previousUrl);
  assert.equal(requests.length, 1);
  assert.equal(await evaluate('document.querySelector("#benchmark").hidden'), true);
  const { wav_base64, truth, ...extra } = JSON.parse(requests[0].body);
  assert.deepEqual(extra, {});
  assert.deepEqual(Object.keys(truth).sort(), ['duration_s', 'events_s', 'releases_s', 'scenario', 'version']);
  assert.ok(Buffer.from(wav_base64, 'base64').subarray(44).some(byte => byte !== 0));
});

test('Chrome explains microphone failures and exports timing without audio APIs', { timeout: 45000 }, async t => {
  const { cdp, click, evaluate, press, profile, text, preview, insert, assertCleared } = await openRecorder(t);
  await cdp.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: profile });
  await press('a');
  await evaluate(`
    window.syntheticMic = navigator.mediaDevices.getUserMedia;
    navigator.mediaDevices.getUserMedia = async () => {
      micCalls++;
      throw new DOMException('Test device error', window.micErrorName);
    };
    void 0;
  `);
  for (const [name, message] of [
    ['NotFoundError', /마이크 입력 장치가 없습니다/],
    ['NotAllowedError', /마이크 권한이 거부되었습니다/],
    ['NotReadableError', /다른 앱이나 탭을 닫고/],
  ]) {
    await evaluate(`window.micErrorName = ${JSON.stringify(name)}`);
    await click('start');
    await until(async () => message.test(await text('status')), name);
    assert.equal(await evaluate('document.querySelector("#downloads").hidden'), true);
  }

  await evaluate(`
    const NativeContext = AudioContext;
    navigator.mediaDevices.getUserMedia = syntheticMic;
    window.AudioContext = class extends NativeContext {
      get audioWorklet() {
        return { addModule: async () => { throw new Error('Test module failure'); } };
      }
    };
    void 0;
  `);
  await click('start');
  await until(async () => /AudioWorklet을 시작할 수 없습니다/.test(await text('status')), 'worklet failure');
  assert.deepEqual(await evaluate('tracks.map(track => track.readyState)'), ['ended']);

  await evaluate(`
    window.audioCalls = 0;
    window.AudioContext = class {
      constructor() { audioCalls++; throw new Error('Unexpected AudioContext'); }
    };
    navigator.mediaDevices.getUserMedia = async () => {
      audioCalls++;
      throw new Error('Unexpected getUserMedia');
    };
    for (const field of ['key', 'code', 'keyCode']) {
      Object.defineProperty(KeyboardEvent.prototype, field, {
        get() { throw new Error('Unexpected key value read'); },
      });
    }
    void 0;
  `);
  assert.deepEqual(await evaluate('Array.from(document.querySelector("#scenario").options, x => x.value)'),
    ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I']);
  await evaluate('document.querySelector("#scenario").value = "D"');
  await click('timing');
  assert.equal(await evaluate('document.querySelector("#scenario").disabled'), true);
  assert.equal(await text('status'), '시점 기록 중');
  assert.equal(await evaluate('document.activeElement.id'), 'pad');
  await evaluate('document.body.dispatchEvent(new KeyboardEvent("keydown", { bubbles: true }))');
  assert.equal(await text('counter'), '누름 0 · 뗌 0');
  await delay(40);
  await press('a');
  await press('a', { autoRepeat: true });
  await delay(40);
  await press('b');
  assert.equal(await text('counter'), '누름 2 · 뗌 2');
  await insert(previewText);
  assert.deepEqual(await preview(), { value: previewText, readOnly: false });
  await evaluate('document.querySelector("#stop").focus()');
  await assertCleared();
  assert.match(await text('status'), /시점 기록 완료/);
  assert.equal(await evaluate('!document.querySelector("#downloads").hidden && document.querySelector("#wav").hidden && !document.querySelector("#wav").hasAttribute("href")'), true);
  await click('json');
  const raw = await download(profile, 'timing.json');
  assert.ok(!raw.includes(previewText));
  const timing = JSON.parse(raw);
  assert.deepEqual(Object.keys(timing).sort(), ['duration_s', 'events_s', 'releases_s', 'scenario', 'source', 'version']);
  assert.equal(timing.version, 1);
  assert.equal(timing.source, 'external');
  assert.equal(timing.scenario, 'D');
  assert.equal(timing.releases_s.length, 2);
  assert.ok(timing.releases_s[0] <= timing.releases_s[1] && timing.releases_s[1] <= timing.duration_s);
  assert.equal(timing.events_s.length, 2);
  assert.ok(0 < timing.events_s[0] && timing.events_s[0] < timing.events_s[1] &&
    timing.events_s[1] <= timing.duration_s && timing.duration_s <= 30);
  assert.equal(await evaluate('audioCalls'), 0);
  assert.equal(await evaluate('document.querySelector("#scenario").disabled'), false);
  await click('discard');
  assert.equal(await evaluate('document.querySelector("#downloads").hidden && !document.querySelector("#json").hasAttribute("href")'), true);
  await click('timing');
  await insert(previewText);
  await click('discard');
  await assertCleared();
  await evaluate(`
    const schedule = window.setTimeout;
    window.setTimeout = (callback, duration) => {
      if (duration === 30000) window.expireRecording = callback;
      return schedule(callback, duration);
    };
  `);
  await click('timing');
  await insert(previewText);
  await evaluate('expireRecording()');
  await assertCleared();
  assert.match(await text('status'), /30초 제한/);
  await click('discard');
  await click('timing');
  await insert(previewText);
  await evaluate('window.dispatchEvent(new Event("pagehide"))');
  await assertCleared();
  assert.equal(await evaluate('document.querySelector("#downloads").hidden && !document.querySelector("#json").hasAttribute("href")'), true);
  assert.equal(await evaluate('audioCalls'), 0);
});

test('Chrome guides G–I without disrupting anonymous timing or synthetic microphone capture', { timeout: 45000 }, async t => {
  const { cdp, click, evaluate, press, profile, text, assertCleared } = await openRecorder(t);
  await cdp.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: profile });
  const select = scenario => evaluate(`(() => {
    const select = document.querySelector('#scenario');
    select.value = ${JSON.stringify(scenario)};
    select.dispatchEvent(new Event('change'));
  })()`);
  const hidden = id => evaluate(`document.getElementById(${JSON.stringify(id)}).hidden`);
  await evaluate(`
    for (const field of ['key', 'code', 'keyCode']) {
      Object.defineProperty(KeyboardEvent.prototype, field, {
        get() { throw new Error('Unexpected key value read'); },
      });
    }
    const schedule = window.setTimeout;
    window.setTimeout = (callback, duration) => {
      if (duration === 30000) window.expireRecording = callback;
      return schedule(callback, duration);
    };
  `);

  await select('G');
  assert.match(await text('scenario-guide'), /약 1초.*약 0.5초.*10회/);
  assert.match(await text('external-alignment'), /첫 실험 키/);
  await click('timing');
  assert.match(await text('scenario-progress'), /첫 키를 누르세요/);
  await cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'a' });
  await press('a', { autoRepeat: true });
  assert.match(await text('scenario-progress'), /누른 상태를 유지/);
  await until(async () => /이제 키를 떼세요/.test(await text('scenario-progress')), 'hold elapsed');
  await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'a' });
  assert.match(await text('scenario-progress'), /1 \/ 10회 완료 · 잠깐 쉬세요/);
  await until(async () => /다시 누르세요/.test(await text('scenario-progress')), 'pause elapsed');
  assert.equal(await evaluate('document.activeElement.id'), 'pad');
  await click('stop');
  await assertCleared();
  assert.equal(await hidden('scenario-progress'), true);
  assert.match(await text('scenario-warning'), /각각 10회/);
  await click('json');
  const timing = JSON.parse(await download(profile, 'timing.json'));
  assert.deepEqual(Object.keys(timing).sort(), ['duration_s', 'events_s', 'releases_s', 'scenario', 'source', 'version']);
  assert.equal(timing.scenario, 'G');
  assert.equal(timing.events_s.length, 1);
  assert.equal(timing.releases_s.length, 1);
  assert.equal(await evaluate('micCalls'), 0);
  await click('discard');
  assert.equal(await hidden('scenario-warning'), true);

  await click('timing');
  for (let i = 0; i < 10; i++) await press('a');
  assert.match(await text('scenario-progress'), /10회 완료 · 기록을 종료/);
  await press('a');
  assert.match(await text('scenario-progress'), /목표 10회를 초과/);
  assert.equal(await evaluate('document.activeElement.id'), 'pad');
  await click('stop');
  assert.match(await text('scenario-warning'), /각각 10회/);
  await click('discard');

  await select('H');
  assert.match(await text('scenario-guide'), /약하게 10회, 보통 세기로 10회, 강하게 10회/);
  await click('start');
  await until(async () => (await text('status')) === '녹음 중', 'guided fake microphone');
  await until(async () => /^-\d+\.\d dBFS$/.test(await text('level')), 'synthetic microphone signal before typing');
  for (const stage of ['약하게', '보통 세기로', '강하게']) {
    assert.equal(await text('scenario-progress'), `${stage} 누르기 · 0 / 10회`);
    for (let i = 0; i < 10; i++) await press('a');
  }
  assert.match(await text('scenario-progress'), /30회 완료/);
  assert.equal(await evaluate('document.activeElement.id'), 'pad');
  assert.equal(await evaluate('document.querySelector("#stop").disabled'), false);
  await delay(100);
  await click('stop');
  await until(async () => !await hidden('downloads'), 'guided microphone downloads');
  assert.equal(await hidden('scenario-warning'), true);
  await click('json');
  const capture = JSON.parse(await download(profile, 'capture.json'));
  assert.deepEqual(Object.keys(capture).sort(), ['duration_s', 'events_s', 'releases_s', 'scenario', 'version']);
  assert.equal(capture.scenario, 'H');
  assert.equal(capture.events_s.length, 30);
  assert.equal(capture.releases_s.length, 30);
  await click('discard');

  await select('I');
  assert.match(await text('scenario-guide'), /말하면서 30초/);
  for (const mode of ['timing', 'start']) {
    await click(mode);
    await until(async () => !await hidden('scenario-progress'), 'countdown start');
    assert.match(await text('scenario-progress'), /남은 시간 30초/);
    await press('a');
    await until(async () => /남은 시간 29초/.test(await text('scenario-progress')), 'countdown tick');
    assert.equal(await evaluate('document.activeElement.id'), 'pad');
    await evaluate('expireRecording()');
    await until(async () => !await hidden('downloads'), 'timeout downloads');
    assert.match(await text('status'), /제한으로/);
    assert.equal(await hidden('scenario-progress'), true);
    assert.equal(await hidden('scenario-warning'), true);
    await assertCleared();
    await click('discard');
  }

  await select('A');
  assert.equal(await hidden('scenario-guide'), true);
  assert.match(await text('external-alignment'), /2초 뒤/);
});

test('Chrome shows unreliable zero offset and preserves a save when analysis fails', { timeout: 45000 }, async t => {
  const noEvents = {
    metrics: { precision: null, recall: null, f1: null, median_abs_error_ms: null, tp: 0, fp: 0, fn: 0 },
    fp_s: [], fn_s: [], release_s: [],
  };
  const responses = [
    { id: 'unreliable', analysis: {
      offset_ms: 0, offset_reliable: false,
      detectors: { baseline: noEvents, flux: noEvents, adaptive: noEvents, neural: noEvents },
    } },
    { id: 'saved', analysis: null },
  ];
  const { click, evaluate, press, text } = await openRecorder(t, {
    serverMode: true,
    onCapture: ({ response, body }) => {
      const { truth } = JSON.parse(body);
      assert.equal(truth.scenario, 'E');
      assert.deepEqual(truth.events_s, []);
      assert.deepEqual(truth.releases_s, []);
      response.writeHead(201, { 'Content-Type': 'application/json' }).end(JSON.stringify(responses.shift()));
    },
  });
  await press('a');
  await evaluate('document.querySelector("#scenario").value = "E"');
  for (const id of ['unreliable', 'saved']) {
    await click('start');
    await until(async () => (await text('status')) === '녹음 중', `speech-only capture ${id}`).catch(async error => {
      throw new Error(`${error.message} (status: ${await text('status')})`);
    });
    await until(async () => /^-\d+\.\d dBFS$/.test(await text('level')), 'synthetic microphone signal');
    await click('stop');
    await until(async () => /저장 완료/.test(await text('save-status')), 'saved capture');
    if (id === 'unreliable') {
      assert.match(await text('benchmark-offset'), /보정값 0 ms 적용.*신뢰할 만한 값을 추정하지 못했습니다/);
      assert.equal(await evaluate('document.querySelector("#play-event").disabled'), true);
      await click('discard');
    }
  }
  assert.match(await text('save-status'), /저장 완료 · ID saved · 벤치마크를 완료하지 못했습니다/);
  assert.equal(await evaluate('document.querySelector("#benchmark").hidden && document.querySelector("#retry").hidden'), true);
});
