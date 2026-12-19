import { encodeCapture, eventFrame } from './format.mjs';

const limitSeconds = 30;
const signalThreshold = 1 / 65536;
const serverEnabled = Boolean(document.querySelector('meta[name="keyveil-server"][content="enabled"]'));
const timingLimitMessage = '30초 제한으로 시점 기록 종료 · 휴대폰 녹음을 종료하세요.';
const elements = Object.fromEntries(
  ['start', 'timing', 'stop', 'discard', 'pad', 'status', 'counter', 'downloads', 'wav', 'json',
    'server-notice', 'save-status', 'retry', 'device', 'processing', 'refresh', 'device-status',
    'monitor', 'track-label', 'level', 'waveform', 'no-signal', 'playback', 'rerecord']
    .map(id => [id, document.getElementById(id)]),
);
let session;
let urls = [];
let pendingCapture;
let saving = false;
let refreshing = false;
let deviceListRevision = 0;
const media = navigator.mediaDevices;
elements['server-notice'].hidden = !serverEnabled;

function updateControls() {
  const busy = Boolean(session || refreshing);
  elements.device.disabled = busy;
  elements.processing.disabled = busy;
  elements.refresh.disabled = busy || !media?.enumerateDevices || !media?.getUserMedia;
  elements.start.disabled = busy || Boolean(urls.length);
  elements.timing.disabled = elements.start.disabled;
  elements.stop.disabled = !session || session.stopping;
  elements.discard.disabled = saving || (!session && !urls.length);
  elements.rerecord.disabled = busy || saving;
  elements.downloads.hidden = !urls.length;
}

function display(message, count = 0) {
  elements.status.textContent = message;
  elements.counter.textContent = `${count}회`;
  updateControls();
}

async function listDevices() {
  if (!media?.enumerateDevices) return;
  const revision = ++deviceListRevision;
  const devices = await media.enumerateDevices();
  if (revision !== deviceListRevision) return;
  const selected = elements.device.value;
  const options = devices.filter(device => device.kind === 'audioinput' && device.deviceId && device.deviceId !== 'default');
  elements.device.replaceChildren(
    new Option('브라우저 기본 장치', ''),
    ...options.map((device, index) => new Option(device.label || `마이크 ${index + 1}`, device.deviceId)),
  );
  if (options.some(device => device.deviceId === selected)) elements.device.value = selected;
}

async function refreshDevices() {
  if (session || refreshing) return;
  refreshing = true;
  updateControls();
  elements['device-status'].textContent = '마이크 권한 확인 중';
  try {
    const stream = await media.getUserMedia({ audio: true, video: false });
    stream.getTracks().forEach(track => track.stop());
  } catch (error) {
    elements['device-status'].textContent = micError(error);
    refreshing = false;
    updateControls();
    return;
  }
  try {
    await listDevices();
    elements['device-status'].textContent = '마이크 목록을 새로고침했습니다.';
  } catch {
    elements['device-status'].textContent = '마이크 목록을 불러올 수 없습니다.';
  } finally {
    refreshing = false;
    updateControls();
  }
}

function drawWaveform(samples) {
  const canvas = elements.waveform;
  const ctx = canvas.getContext('2d');
  const { width, height } = canvas;
  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = '#7be9ce';
  ctx.beginPath();
  const bins = Math.min(width, samples.length);
  for (let bin = 0; bin < bins; bin++) {
    let min = 1;
    let max = -1;
    const end = Math.floor((bin + 1) * samples.length / bins);
    for (let i = Math.floor(bin * samples.length / bins); i < end; i++) {
      min = Math.min(min, samples[i]);
      max = Math.max(max, samples[i]);
    }
    const x = (bin + 0.5) * width / bins;
    ctx.moveTo(x, (1 - max) * height / 2);
    ctx.lineTo(x, Math.max((1 - min) * height / 2, (1 - max) * height / 2 + 1));
  }
  ctx.stroke();
}

function updateMonitor(active) {
  const idle = performance.now() - active.lastSignalAt >= 1000;
  elements['no-signal'].hidden = !active.track.muted && !idle;
  if (active.track.muted || idle) {
    elements.level.textContent = '−∞ dBFS';
    drawWaveform([]);
  }
}

function monitorChunk(active, samples) {
  let peak = 0;
  for (const sample of samples) peak = Math.max(peak, Math.abs(sample));
  if (peak >= signalThreshold && !active.track.muted) active.lastSignalAt = performance.now();
  elements.level.textContent = peak ? `${(20 * Math.log10(Math.min(1, peak))).toFixed(1)} dBFS` : '−∞ dBFS';
  drawWaveform(samples);
  updateMonitor(active);
}

function confirmLeaving(event) {
  event.preventDefault();
  event.returnValue = '';
}

async function saveCapture() {
  if (!pendingCapture || saving) return;
  saving = true;
  updateControls();
  elements.retry.hidden = true;
  elements['save-status'].textContent = 'Mac mini에 저장 중 · 이 페이지를 열어 두세요.';
  window.addEventListener('beforeunload', confirmLeaving);
  try {
    const { wav, truth } = pendingCapture;
    const wavBase64 = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result.split(',', 2)[1]);
      reader.onerror = () => reject(reader.error);
      reader.readAsDataURL(new Blob([wav], { type: 'audio/wav' }));
    });
    const response = await fetch('/api/captures', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-KeyVeil': '1' },
      body: JSON.stringify({ wav_base64: wavBase64, truth }),
      redirect: 'error',
      signal: AbortSignal.timeout(30000),
    });
    if (response.status !== 201) throw new Error(`HTTP ${response.status}`);
    const { id } = await response.json();
    if (typeof id !== 'string' || !id.trim()) throw new Error('Missing capture ID');
    pendingCapture = undefined;
    elements['save-status'].textContent = `Mac mini 저장 완료 · ID ${id}`;
  } catch {
    elements['save-status'].textContent = 'Mac mini 저장을 확인할 수 없습니다. 다시 시도하거나 파일을 다운로드하세요.';
    elements.retry.hidden = false;
  } finally {
    saving = false;
    updateControls();
    window.removeEventListener('beforeunload', confirmLeaving);
  }
}

function clearPreview() {
  elements.pad.readOnly = true;
  elements.pad.value = '';
}

function release(active) {
  clearPreview();
  session = undefined;
  clearTimeout(active.timeout);
  clearTimeout(active.flushTimeout);
  clearInterval(active.monitorTimer);
  elements.monitor.hidden = true;
  elements['track-label'].textContent = '';
  active.stream?.getTracks().forEach(track => track.stop());
  if (active.node) {
    active.source?.disconnect();
    active.node.disconnect();
    active.node.port.onmessage = null;
    active.node.port.close();
  }
  active.context?.close().catch(() => {});
}

function offerDownloads(truth, message, wav) {
  elements.wav.hidden = !wav;
  if (wav) {
    elements.wav.href = URL.createObjectURL(new Blob([wav], { type: 'audio/wav' }));
    urls.push(elements.wav.href);
    elements.playback.src = elements.wav.href;
    elements.playback.hidden = false;
    elements.rerecord.hidden = false;
  }
  elements.json.download = wav ? 'capture.json' : 'timing.json';
  elements.json.textContent = `${elements.json.download} 다운로드`;
  elements.json.href = URL.createObjectURL(new Blob([JSON.stringify(truth, null, 2) + '\n'], { type: 'application/json' }));
  urls.push(elements.json.href);
  display(message, truth.events_s.length);
}

function finish(active, message) {
  if (session !== active) return;
  release(active);
  if (active.startedAt !== undefined) {
    const duration = Math.min(limitSeconds, (performance.now() - active.startedAt) / 1000);
    offerDownloads({
      version: 1,
      duration_s: duration,
      events_s: active.events.filter(time => time <= duration),
      source: 'external',
    }, message ?? '시점 기록 완료 · 휴대폰 녹음을 종료하세요.');
    return;
  }
  const capture = encodeCapture(active.chunks, active.events, active.context.sampleRate, active.stopFrame);
  if (!capture) {
    display(message ?? '저장할 오디오가 없습니다.');
    return;
  }
  const silent = !new Uint8Array(capture.wav, 44).some(byte => byte !== 0);
  if (silent) {
    const warning = serverEnabled ? '무음 녹음이라 Mac mini에 보내지 않았습니다.' : '녹음된 소리가 없습니다.';
    offerDownloads(capture.truth, `${warning} 마이크를 확인하고 다시 녹음하세요.`, capture.wav);
  } else {
    offerDownloads(capture.truth, message ?? '녹음 완료', capture.wav);
  }
  if (serverEnabled && !silent) {
    pendingCapture = capture;
    void saveCapture();
  }
}

function stop(message) {
  const active = session;
  if (!active || active.stopping) return;
  active.stopping = true;
  clearPreview();
  if (active.startedAt !== undefined) {
    finish(active, message);
    return;
  }
  active.stopFrame = Math.round(active.context.currentTime * active.context.sampleRate);
  clearTimeout(active.timeout);
  if (!active.node) {
    finish(active, '녹음 시작이 취소되었습니다.');
    return;
  }
  active.stream.getTracks().forEach(track => track.stop());
  active.stopMessage = message;
  active.node.port.postMessage('stop');
  display('녹음 정리 중', active.events.length);
  active.flushTimeout = setTimeout(() => finish(active, active.stopMessage ?? '녹음이 중단되었습니다. 수집된 구간만 저장할 수 있습니다.'), 500);
}

function discard() {
  if (saving) return;
  if (session) release(session);
  if (!elements.playback.hidden) {
    elements.playback.removeAttribute('src');
    elements.playback.load();
    elements.playback.hidden = true;
  }
  urls.forEach(url => URL.revokeObjectURL(url));
  urls = [];
  pendingCapture = undefined;
  elements.retry.hidden = true;
  elements.rerecord.hidden = true;
  elements['save-status'].textContent = '';
  elements.wav.removeAttribute('href');
  elements.json.removeAttribute('href');
  display('기록이 폐기되었습니다.');
}

function micError(error) {
  switch (error.name) {
    case 'NotFoundError':
    case 'DevicesNotFoundError':
    case 'OverconstrainedError':
      return '사용할 수 있는 마이크 입력 장치가 없습니다. 마이크를 연결하거나 시점만 기록을 사용하세요.';
    case 'NotAllowedError':
    case 'SecurityError':
    case 'PermissionDeniedError':
      return '마이크 권한이 거부되었습니다. 브라우저 사이트 설정과 운영체제의 마이크 권한을 확인하세요.';
    case 'NotReadableError':
    case 'TrackStartError':
    case 'AbortError':
      return '마이크를 열 수 없습니다. 마이크를 사용하는 다른 앱이나 탭을 닫고 운영체제의 입력 장치 설정을 확인하세요.';
    default:
      return '마이크 연결에 실패했습니다. 운영체제에서 입력 장치를 확인하고 다시 시도하세요.';
  }
}

elements.timing.addEventListener('click', () => {
  if (session || urls.length || refreshing) return;
  elements.pad.focus();
  session = { startedAt: performance.now(), events: [] };
  elements.pad.readOnly = false;
  session.timeout = setTimeout(() => stop(timingLimitMessage), limitSeconds * 1000);
  display('시점 기록 중');
});

async function startRecording() {
  if (session || urls.length || refreshing) return;
  if (!window.isSecureContext) {
    display('마이크를 사용하려면 localhost 또는 HTTPS 주소로 열어 주세요.');
    return;
  }
  if (!media?.getUserMedia || !window.AudioContext) {
    display('이 브라우저는 마이크 녹음을 지원하지 않습니다. Chrome에서 열거나 시점만 기록을 사용하세요.');
    return;
  }

  let active;
  let failureMessage = '브라우저에서 오디오를 시작할 수 없습니다. 페이지를 새로고침하거나 시점만 기록을 사용하세요.';
  try {
    const context = new AudioContext({ latencyHint: 'interactive' });
    active = { context, chunks: [], events: [], stopFrame: Infinity, stopping: false };
    session = active;
    const deviceId = elements.device.value;
    const audio = deviceId ? { deviceId: { exact: deviceId } } : {};
    if (elements.processing.value === 'raw') {
      Object.assign(audio, { echoCancellation: false, noiseSuppression: false, autoGainControl: false });
    }
    elements.pad.focus();
    display('마이크 연결 중');
    active.timeout = setTimeout(() => stop(), limitSeconds * 1000);
    await Promise.all([
      context.resume(),
      media.getUserMedia({ audio, video: false }).catch(error => {
        failureMessage = micError(error);
        throw error;
      }).then(stream => {
        if (session === active) active.stream = stream;
        else stream.getTracks().forEach(track => track.stop());
      }),
    ]);
    if (session !== active) return;
    [active.track] = active.stream.getAudioTracks();
    void listDevices().catch(() => {});
    failureMessage = 'AudioWorklet을 시작할 수 없습니다. localhost 정적 서버와 capture-worklet.mjs 파일을 확인하거나 시점만 기록을 사용하세요.';
    await context.audioWorklet.addModule('./capture-worklet.mjs');
    if (session !== active) return;
    if (document.hidden || !document.hasFocus() || document.activeElement !== elements.pad) {
      stop();
      return;
    }

    const node = new AudioWorkletNode(context, 'keyveil-capture', {
      channelCountMode: 'max',
      processorOptions: { maxFrames: limitSeconds * context.sampleRate },
    });
    active.node = node;
    node.port.onmessage = ({ data }) => {
      if (session !== active) return;
      if (data.done) finish(active, active.stopMessage ?? (data.limitReached ? '시간 제한으로 녹음 종료' : undefined));
      else {
        active.chunks.push(data);
        if (!active.stopping) monitorChunk(active, data.samples);
      }
    };
    node.onprocessorerror = () => {
      if (session === active) stop('AudioWorklet 오디오 처리가 중단되었습니다. 페이지를 새로고침한 뒤 다시 시도하세요.');
    };
    active.stream.getTracks().forEach(track => {
      track.addEventListener('ended', () => {
        if (session === active) stop('마이크 연결이 종료되었습니다.');
      });
    });
    active.source = context.createMediaStreamSource(active.stream);
    active.source.connect(node);
    // The processor writes no output samples, so this connection stays silent.
    node.connect(context.destination);
    active.lastSignalAt = performance.now();
    elements['track-label'].textContent = active.track.label || '장치 이름을 확인할 수 없음';
    elements.level.textContent = '−∞ dBFS';
    drawWaveform([]);
    updateMonitor(active);
    elements.monitor.hidden = false;
    active.track.addEventListener('mute', () => {
      if (session === active && !active.stopping) updateMonitor(active);
    });
    active.track.addEventListener('unmute', () => {
      if (session === active && !active.stopping) updateMonitor(active);
    });
    active.monitorTimer = setInterval(() => {
      if (!active.stopping) updateMonitor(active);
    }, 100);
    clearTimeout(active.timeout);
    active.timeout = setTimeout(() => stop('시간 제한으로 녹음 종료'), limitSeconds * 1000);
    elements.pad.readOnly = false;
    display('녹음 중');
  } catch {
    if (active && session !== active) return;
    if (active) release(active);
    display(failureMessage);
  }
}

elements.pad.addEventListener('keydown', event => {
  if (event.repeat || !session || session.stopping ||
      document.activeElement !== elements.pad || document.hidden || !document.hasFocus()) return;
  const { context, events, startedAt, node } = session;
  const now = performance.now();
  if (startedAt !== undefined) {
    const elapsed = (now - startedAt) / 1000;
    if (elapsed >= limitSeconds) {
      stop(timingLimitMessage);
      return;
    }
    events.push(elapsed);
  } else if (node) {
    events.push(eventFrame(event.timeStamp, now, context.currentTime, context.sampleRate));
  }
  elements.counter.textContent = `${events.length}회`;
});

elements.stop.addEventListener('click', () => stop());
elements.start.addEventListener('click', startRecording);
elements.refresh.addEventListener('click', refreshDevices);
elements.rerecord.addEventListener('click', () => {
  if (elements.rerecord.disabled || elements.rerecord.hidden) return;
  discard();
  void startRecording();
});
elements.discard.addEventListener('click', discard);
elements.retry.addEventListener('click', saveCapture);
elements.pad.addEventListener('blur', () => stop());
window.addEventListener('blur', () => stop());
document.addEventListener('visibilitychange', () => {
  if (document.hidden) stop();
});
window.addEventListener('pagehide', discard);
media?.addEventListener('devicechange', () => void listDevices().catch(() => {}));
void listDevices().catch(() => {});
updateControls();
