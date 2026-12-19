import { encodeCapture, eventFrame } from './format.mjs';

const limitSeconds = 30;
const serverEnabled = Boolean(document.querySelector('meta[name="keyveil-server"][content="enabled"]'));
const timingLimitMessage = '30초 제한으로 시점 기록 종료 · 휴대폰 녹음을 종료하세요.';
const elements = Object.fromEntries(
  ['start', 'timing', 'stop', 'discard', 'pad', 'status', 'counter', 'downloads', 'wav', 'json',
    'server-notice', 'save-status', 'retry']
    .map(id => [id, document.getElementById(id)]),
);
let session;
let urls = [];
let pendingCapture;
let saving = false;
elements['server-notice'].hidden = !serverEnabled;

function display(message, count = 0) {
  elements.status.textContent = message;
  elements.counter.textContent = `${count}회`;
  elements.start.disabled = Boolean(session || urls.length);
  elements.timing.disabled = elements.start.disabled;
  elements.stop.disabled = !session || session.stopping;
  elements.discard.disabled = saving || (!session && !urls.length);
  elements.downloads.hidden = !urls.length;
}

function confirmLeaving(event) {
  event.preventDefault();
  event.returnValue = '';
}

async function saveCapture() {
  if (!pendingCapture || saving) return;
  saving = true;
  elements.discard.disabled = true;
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
    elements.discard.disabled = false;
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
  offerDownloads(capture.truth, message ?? '녹음 완료', capture.wav);
  if (serverEnabled) {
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
  urls.forEach(url => URL.revokeObjectURL(url));
  urls = [];
  pendingCapture = undefined;
  elements.retry.hidden = true;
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
  if (session || urls.length) return;
  elements.pad.focus();
  session = { startedAt: performance.now(), events: [] };
  elements.pad.readOnly = false;
  session.timeout = setTimeout(() => stop(timingLimitMessage), limitSeconds * 1000);
  display('시점 기록 중');
});

elements.start.addEventListener('click', async () => {
  if (session || urls.length) return;
  if (!window.isSecureContext) {
    display('마이크를 사용하려면 localhost 또는 HTTPS 주소로 열어 주세요.');
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia || !window.AudioContext) {
    display('이 브라우저는 마이크 녹음을 지원하지 않습니다. Chrome에서 열거나 시점만 기록을 사용하세요.');
    return;
  }

  let active;
  let failureMessage = '브라우저에서 오디오를 시작할 수 없습니다. 페이지를 새로고침하거나 시점만 기록을 사용하세요.';
  try {
    const context = new AudioContext({ latencyHint: 'interactive' });
    active = { context, chunks: [], events: [], stopFrame: Infinity, stopping: false };
    session = active;
    elements.pad.focus();
    display('마이크 연결 중');
    active.timeout = setTimeout(() => stop(), limitSeconds * 1000);
    await Promise.all([
      context.resume(),
      navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
        video: false,
      }).catch(error => {
        failureMessage = micError(error);
        throw error;
      }).then(stream => {
        if (session === active) active.stream = stream;
        else stream.getTracks().forEach(track => track.stop());
      }),
    ]);
    if (session !== active) return;
    failureMessage = 'AudioWorklet을 시작할 수 없습니다. localhost 정적 서버와 capture-worklet.mjs 파일을 확인하거나 시점만 기록을 사용하세요.';
    await context.audioWorklet.addModule('./capture-worklet.mjs');
    if (session !== active) return;
    if (document.hidden || !document.hasFocus() || document.activeElement !== elements.pad) {
      stop();
      return;
    }

    const node = new AudioWorkletNode(context, 'keyveil-capture', {
      channelCount: 1,
      channelCountMode: 'explicit',
      processorOptions: { maxFrames: limitSeconds * context.sampleRate },
    });
    active.node = node;
    node.port.onmessage = ({ data }) => {
      if (session !== active) return;
      if (data.done) finish(active, active.stopMessage ?? (data.limitReached ? '시간 제한으로 녹음 종료' : undefined));
      else active.chunks.push(data);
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
    clearTimeout(active.timeout);
    active.timeout = setTimeout(() => stop('시간 제한으로 녹음 종료'), limitSeconds * 1000);
    elements.pad.readOnly = false;
    display('녹음 중');
  } catch {
    if (active && session !== active) return;
    if (active) release(active);
    display(failureMessage);
  }
});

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
elements.discard.addEventListener('click', discard);
elements.retry.addEventListener('click', saveCapture);
elements.pad.addEventListener('blur', () => stop());
window.addEventListener('blur', () => stop());
document.addEventListener('visibilitychange', () => {
  if (document.hidden) stop();
});
window.addEventListener('pagehide', discard);
