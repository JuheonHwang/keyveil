import { encodeCapture, eventFrame } from './format.mjs';

const limitSeconds = 30;
const elements = Object.fromEntries(
  ['start', 'stop', 'discard', 'pad', 'status', 'counter', 'downloads', 'wav', 'json']
    .map(id => [id, document.getElementById(id)]),
);
let session;
let urls = [];

function display(message, count = 0) {
  elements.status.textContent = message;
  elements.counter.textContent = `${count}회`;
  elements.start.disabled = Boolean(session || urls.length);
  elements.stop.disabled = !session || session.stopping;
  elements.discard.disabled = !session && !urls.length;
  elements.downloads.hidden = !urls.length;
}

function release(active) {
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
  active.context.close().catch(() => {});
}

function finish(active, message) {
  if (session !== active) return;
  release(active);
  const capture = encodeCapture(active.chunks, active.events, active.context.sampleRate, active.stopFrame);
  if (!capture) {
    display(message ?? '저장할 오디오가 없습니다.');
    return;
  }
  urls = [
    URL.createObjectURL(new Blob([capture.wav], { type: 'audio/wav' })),
    URL.createObjectURL(new Blob([JSON.stringify(capture.truth, null, 2) + '\n'], { type: 'application/json' })),
  ];
  [elements.wav.href, elements.json.href] = urls;
  display(message ?? '녹음 완료', capture.truth.events_s.length);
}

function stop(message) {
  const active = session;
  if (!active || active.stopping) return;
  active.stopping = true;
  active.stopFrame = Math.round(active.context.currentTime * active.context.sampleRate);
  clearTimeout(active.timeout);
  if (!active.node) {
    finish(active, '녹음 시작이 취소되었습니다.');
    return;
  }
  active.stream.getTracks().forEach(track => track.stop());
  active.node.port.postMessage('stop');
  display('녹음 정리 중', active.events.length);
  active.flushTimeout = setTimeout(() => finish(active, '녹음이 중단되었습니다. 수집된 구간만 저장할 수 있습니다.'), 500);
  active.stopMessage = message;
}

function discard() {
  if (session) release(session);
  urls.forEach(url => URL.revokeObjectURL(url));
  urls = [];
  elements.wav.removeAttribute('href');
  elements.json.removeAttribute('href');
  display('녹음이 폐기되었습니다.');
}

elements.start.addEventListener('click', async () => {
  if (session || urls.length) return;
  if (!navigator.mediaDevices?.getUserMedia || !window.AudioContext) {
    display('마이크를 사용할 수 없습니다. localhost에서 지원 브라우저로 열어 주세요.');
    return;
  }

  let active;
  try {
    const context = new AudioContext({ latencyHint: 'interactive' });
    active = { context, chunks: [], events: [], stopFrame: Infinity, stopping: false };
    session = active;
    elements.pad.focus();
    display('마이크 연결 중');
    active.timeout = setTimeout(() => stop(), limitSeconds * 1000);
    await Promise.all([
      context.resume(),
      context.audioWorklet.addModule('./capture-worklet.mjs'),
      navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
        video: false,
      }).then(stream => {
        if (session === active) active.stream = stream;
        else stream.getTracks().forEach(track => track.stop());
      }),
    ]);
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
    node.onprocessorerror = () => stop('오디오 처리가 중단되었습니다.');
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
    display('녹음 중');
  } catch {
    if (active && session !== active) return;
    if (active) release(active);
    display('녹음을 시작할 수 없습니다. 마이크 권한과 브라우저를 확인해 주세요.');
  }
});

elements.pad.addEventListener('beforeinput', event => event.preventDefault());

elements.pad.addEventListener('keydown', event => {
  if (event.repeat || !session?.node || session.stopping ||
      document.activeElement !== elements.pad || document.hidden || !document.hasFocus()) return;
  const { context, events } = session;
  events.push(eventFrame(event.timeStamp, performance.now(), context.currentTime, context.sampleRate));
  elements.counter.textContent = `${events.length}회`;
});

elements.stop.addEventListener('click', () => stop());
elements.discard.addEventListener('click', discard);
elements.pad.addEventListener('blur', () => stop());
window.addEventListener('blur', () => stop());
document.addEventListener('visibilitychange', () => {
  if (document.hidden) stop();
});
window.addEventListener('pagehide', discard);
