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

async function until(check, label) {
  const deadline = Date.now() + 8000;
  while (Date.now() < deadline) {
    const result = await check();
    if (result) return result;
    await delay(30);
  }
  throw new Error(`Timed out waiting for ${label}`);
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
    if (error) request.reject(new Error(error.message));
    else request.resolve(result);
  });
  return {
    close: () => socket.close(),
    send(method, params = {}) {
      const id = ++nextId;
      return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject });
        socket.send(JSON.stringify({ id, method, params }));
      });
    },
  };
}

test('Chrome exports aligned fake-mic data and releases the microphone on exit', { timeout: 45000 }, async t => {
  const profile = await mkdtemp(join(tmpdir(), 'keyveil-chrome-'));
  const server = createServer(async (request, response) => {
    const name = request.url.slice(1) || 'index.html';
    if (!Object.hasOwn(mime, name)) {
      response.writeHead(404).end();
      return;
    }
    response.writeHead(200, { 'Content-Type': mime[name] })
      .end(await readFile(new URL(name, import.meta.url)));
  });
  server.listen(0, '127.0.0.1');
  t.after(() => server.close());
  await once(server, 'listening');

  const chrome = spawn(process.env.CHROME_BIN ??
    (process.platform === 'darwin' ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' : 'google-chrome'),
  ['--headless', '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--disable-background-networking',
    '--no-first-run', '--no-default-browser-check', '--disable-sync',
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

  const evaluate = async expression => {
    const result = await cdp.send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    assert.ok(!result.exceptionDetails, result.exceptionDetails?.exception?.description);
    return result.result.value;
  };
  await cdp.send('Page.enable');
  await cdp.send('Page.addScriptToEvaluateOnNewDocument', { source: `
    window.micCalls = 0;
    window.tracks = [];
    navigator.mediaDevices.getUserMedia = async () => {
      window.micCalls++;
      const context = new AudioContext();
      await context.resume();
      const tone = context.createOscillator();
      const output = context.createMediaStreamDestination();
      tone.connect(output);
      tone.start();
      const [track] = output.stream.getAudioTracks();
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
  const click = id => evaluate(`document.getElementById(${JSON.stringify(id)}).click()`);
  const press = async (key, options = {}) => {
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', key, ...options });
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', key });
  };

  await press('a');
  assert.equal(await text('counter'), '0회');
  assert.equal(await evaluate('micCalls'), 0);
  await click('start');
  await until(async () => (await text('status')) === '녹음 중', 'fake microphone');
  assert.equal(await evaluate('document.activeElement.id'), 'pad');
  await delay(180);
  await press('a');
  await press('a', { autoRepeat: true });
  await press('b');
  assert.equal(await text('counter'), '2회');
  assert.equal(await evaluate('document.querySelector("#pad").isContentEditable'), false);
  await delay(180);

  await press('Tab', { windowsVirtualKeyCode: 9, code: 'Tab' });
  await until(() => evaluate('!document.querySelector("#downloads").hidden'), 'downloads after pad blur');
  assert.deepEqual(await evaluate('tracks.map(track => track.readyState)'), ['ended']);
  await cdp.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: profile });
  await click('wav');
  await click('json');
  const wav = await until(() => readFile(join(profile, 'capture.wav')).catch(() => null), 'WAV download');
  const json = await until(() => readFile(join(profile, 'capture.json'), 'utf8').catch(() => null), 'JSON download');
  const truth = JSON.parse(json);
  assert.equal(wav.toString('ascii', 0, 4), 'RIFF');
  assert.equal(wav.readUInt16LE(20), 1);
  assert.equal(wav.readUInt16LE(22), 1);
  assert.equal(wav.readUInt16LE(34), 16);
  const sampleRate = wav.readUInt32LE(24);
  assert.equal(wav.readUInt32LE(40), wav.length - 44);
  assert.ok(wav.subarray(44).some(byte => byte !== 0));
  assert.deepEqual(Object.keys(truth).sort(), ['duration_s', 'events_s', 'version']);
  assert.equal(truth.version, 1);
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
  await delay(120);
  await evaluate('window.dispatchEvent(new Event("blur"))');
  await until(() => evaluate('!document.querySelector("#downloads").hidden'), 'downloads after window blur');
  assert.deepEqual(await evaluate('tracks.map(track => track.readyState)'), ['ended', 'ended']);

  await click('discard');
  await click('start');
  await until(async () => (await text('status')) === '녹음 중', 'third recording');
  await delay(120);
  await evaluate(`Object.defineProperty(document, 'hidden', { value: true });
    document.dispatchEvent(new Event('visibilitychange'))`);
  await until(() => evaluate('!document.querySelector("#downloads").hidden'), 'downloads after tab loss');
  assert.deepEqual(await evaluate('tracks.map(track => track.readyState)'), ['ended', 'ended', 'ended']);
});
