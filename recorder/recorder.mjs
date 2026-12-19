import { encodeCapture, eventFrame, wavSegment } from './format.mjs';

const limitSeconds = 30;
const signalThreshold = 1 / 65536;
const serverEnabled = Boolean(document.querySelector('meta[name="keyveil-server"][content="enabled"]'));
const timingLimitMessage = '30초 제한으로 시점 기록 종료 · 휴대폰 녹음을 종료하세요.';
const holdMs = 1000;
const pauseMs = 500;
const repetitions = 10;
const strengthStages = ['약하게', '보통 세기로', '강하게'];
const targetCounts = { G: repetitions, H: repetitions * strengthStages.length };
const scenarioGuides = {
  G: '글자 키 하나를 골라 약 1초 누른 뒤 떼고, 약 0.5초 쉬세요. 같은 키로 10회 반복하세요.',
  H: '글자 키 하나를 골라 약하게 10회, 보통 세기로 10회, 강하게 10회 누르세요. 한 번씩 완전히 뗀 뒤 다시 누르고, 화면의 단계 안내를 따라가세요.',
  I: '기록이 시작되면 평소 목소리로 말하면서 30초 동안 계속 타이핑하세요. 화면에 남은 시간이 표시됩니다.',
};
const elements = Object.fromEntries(
  ['start', 'timing', 'stop', 'discard', 'pad', 'status', 'counter', 'downloads', 'wav', 'json',
    'server-notice', 'save-status', 'retry', 'device', 'processing', 'refresh', 'device-status',
    'monitor', 'track-label', 'level', 'waveform', 'no-signal', 'playback', 'rerecord', 'scenario',
    'benchmark', 'benchmark-offset', 'detector', 'metrics', 'event-kind', 'event-time',
    'previous-event', 'next-event', 'play-event', 'segment', 'segment-status',
    'scenario-guide', 'scenario-progress', 'scenario-warning', 'external-alignment']
    .map(id => [id, document.getElementById(id)]),
);
let session;
let urls = [];
let pendingCapture;
let localWav;
let analysis;
let segmentUrl;
let eventTimes = [];
let eventIndex = 0;

const eventKinds = [
  ['fp_s', '오탐 (FP)'], ['fn_s', '미탐 (FN)'], ['release_s', '키를 뗀 소리 가능성'],
];
const metricLabels = [
  ['precision', '정밀도'], ['recall', '재현율'], ['f1', 'F1'],
  ['median_abs_error_ms', '절대 오차 중앙값'], ['tp', '정탐 (TP)'], ['fp', '오탐 (FP)'], ['fn', '미탐 (FN)'],
];
let saving = false;
let refreshing = false;
let deviceListRevision = 0;
const media = navigator.mediaDevices;
elements['server-notice'].hidden = !serverEnabled;

function updateControls() {
  const busy = Boolean(session || refreshing);
  elements.scenario.disabled = busy;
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

function updateCount(downs, ups) {
  elements.counter.textContent = `누름 ${downs} · 뗌 ${ups}`;
}

function updateScenarioGuide() {
  const guide = scenarioGuides[elements.scenario.value];
  elements['scenario-guide'].textContent = guide ?? '';
  elements['scenario-guide'].hidden = !guide;
  elements['external-alignment'].textContent = guide
    ? '첫 실험 키의 소리를 정렬 기준으로 사용하세요. 시작 전에 기준 키를 따로 누르지 마세요.'
    : '타이핑 시나리오에서는 키 하나를 한 번 눌렀다 떼고 2초 뒤 타이핑하세요.';
}

function scenarioProgress(active, now) {
  const downs = active.events.length;
  const ups = active.releases.length;
  const completed = Math.min(downs, ups);
  if (active.scenario === 'I') {
    const remaining = Math.max(0, Math.ceil(limitSeconds - (now - active.guideStartedAt) / 1000));
    return `남은 시간 ${remaining}초 · 말하면서 계속 타이핑하세요.`;
  }
  const target = targetCounts[active.scenario];
  if (downs > target || ups > target) return `목표 ${target}회를 초과했습니다. 기록을 종료하고 횟수를 확인하세요.`;
  if (active.scenario === 'H') {
    const stage = Math.floor(completed / repetitions);
    if (completed === target) return `${target}회 완료 · 기록을 종료하세요.`;
    return `${strengthStages[stage]} 누르기 · ${completed % repetitions} / ${repetitions}회`;
  }
  if (completed === target) return `${target}회 완료 · 기록을 종료하세요.`;
  if (downs === 0 && ups === 0) return '0 / 10회 완료 · 첫 키를 누르세요.';
  const prefix = `${completed} / ${repetitions}회 완료 · `;
  if (downs > ups) {
    return prefix + (now - active.lastDownAt < holdMs ? '약 1초간 누른 상태를 유지하세요.' : '이제 키를 떼세요.');
  }
  return prefix + (now - active.lastUpAt < pauseMs ? '잠깐 쉬세요.' : '같은 키를 다시 누르세요.');
}

function updateScenarioProgress(active) {
  if (active.guideStartedAt === undefined || active.stopping) return;
  const progress = elements['scenario-progress'];
  const message = scenarioProgress(active, performance.now());
  if (progress.textContent !== message) progress.textContent = message;
}

function startScenarioProgress(active) {
  if (!scenarioGuides[active.scenario]) return;
  active.guideStartedAt = active.startedAt ?? performance.now();
  active.lastDownAt = active.lastUpAt = -Infinity;
  const progress = elements['scenario-progress'];
  progress.setAttribute('aria-live', active.scenario === 'I' ? 'off' : 'polite');
  updateScenarioProgress(active);
  progress.hidden = false;
  if (active.scenario !== 'H') {
    active.guideTimer = setInterval(() => updateScenarioProgress(active), 100);
  }
}

function showScenarioWarning(truth) {
  const { scenario, events_s: events, releases_s: releases } = truth;
  const target = targetCounts[scenario];
  const warning = elements['scenario-warning'];
  let message = '';
  if (target && (events.length !== target || releases.length !== target)) {
    message = `${scenario} 시나리오는 누름과 뗌이 각각 ${target}회 필요합니다. 기록된 횟수를 확인하고 다시 시도하세요.`;
  } else if (scenario === 'I' && (!events.length || events.length !== releases.length)) {
    message = '타이핑 기록이 없거나 누름과 뗌 횟수가 다릅니다. 횟수를 확인하세요.';
  }
  warning.textContent = message;
  warning.hidden = !warning.textContent;
}

function display(message, downs = 0, ups = 0) {
  elements.status.textContent = message;
  updateCount(downs, ups);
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
  elements['save-status'].textContent = 'Mac mini 저장 및 분석 중 · 이 페이지를 열어 두세요.';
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
    const { id, analysis: result } = await response.json();
    if (typeof id !== 'string' || !id.trim()) throw new Error('Missing capture ID');
    pendingCapture = undefined;
    elements['save-status'].textContent = `Mac mini 저장 완료 · ID ${id}`;
    if (result !== undefined) renderAnalysis(result);
  } catch {
    elements['save-status'].textContent = 'Mac mini 저장을 확인할 수 없습니다. 다시 시도하거나 파일을 다운로드하세요.';
    elements.retry.hidden = false;
  } finally {
    saving = false;
    updateControls();
    window.removeEventListener('beforeunload', confirmLeaving);
  }
}

function renderAnalysis(result) {
  try {
    if (result) {
      showBenchmark(result);
      return;
    }
  } catch {
    analysis = undefined;
  }
  elements['save-status'].textContent += ' · 벤치마크를 완료하지 못했습니다.';
}

function showBenchmark(result) {
  analysis = result;
  elements['benchmark-offset'].textContent = result.offset_reliable
    ? `이번 녹음에서 추정한 보정값 ${result.offset_ms.toFixed(1)} ms`
    : '보정값 0 ms 적용 · 이번 녹음에서 신뢰할 만한 값을 추정하지 못했습니다.';
  elements['benchmark-offset'].classList.toggle('warning', !result.offset_reliable);
  elements.detector.value = 'baseline';
  updateDetector();
  elements.benchmark.hidden = false;
}

function updateDetector() {
  const entry = analysis.detectors[elements.detector.value];
  elements.metrics.replaceChildren(...metricLabels.map(([key, label]) => {
    const cell = document.createElement('div');
    const term = document.createElement('dt');
    const value = document.createElement('dd');
    const number = entry.metrics[key];
    term.textContent = label;
    value.textContent = number == null ? '—' :
      key.endsWith('_ms') ? `${number.toFixed(1)} ms` :
      ['precision', 'recall', 'f1'].includes(key) ? number.toFixed(2) : String(number);
    cell.append(term, value);
    return cell;
  }));
  const selected = elements['event-kind'].value || 'fp_s';
  elements['event-kind'].replaceChildren(...eventKinds.map(([key, label]) =>
    new Option(`${label} · ${entry[key].length}`, key)));
  elements['event-kind'].value = selected;
  updateEventKind();
}

function updateEventKind() {
  eventTimes = analysis.detectors[elements.detector.value][elements['event-kind'].value];
  eventIndex = 0;
  updateEvent();
}

function stopSegment() {
  elements.segment.pause();
  elements.segment.removeAttribute('src');
  elements.segment.load();
  if (segmentUrl) URL.revokeObjectURL(segmentUrl);
  segmentUrl = undefined;
  elements['play-event'].textContent = '이 구간 재생';
  elements['segment-status'].textContent = '';
}

function updateEvent() {
  stopSegment();
  elements['event-time'].textContent = eventTimes.length
    ? `${eventIndex + 1} / ${eventTimes.length} · ${eventTimes[eventIndex].toFixed(3)}초`
    : '이 유형의 이벤트가 없습니다.';
  elements['previous-event'].disabled = eventIndex === 0;
  elements['next-event'].disabled = eventIndex + 1 >= eventTimes.length;
  elements['play-event'].disabled = !eventTimes.length;
}

async function playEvent() {
  if (segmentUrl) {
    stopSegment();
    return;
  }
  if (!localWav || !eventTimes.length) return;
  const clip = wavSegment(localWav, eventTimes[eventIndex]);
  if (!clip) {
    elements['segment-status'].textContent = '재생할 수 있는 오디오 구간이 없습니다.';
    return;
  }
  elements.playback.pause();
  const url = URL.createObjectURL(clip);
  segmentUrl = url;
  elements.segment.src = url;
  elements['play-event'].textContent = '구간 재생 중지';
  elements['segment-status'].textContent = '구간 재생 중';
  try {
    await elements.segment.play();
  } catch {
    if (segmentUrl !== url) return;
    stopSegment();
    elements['segment-status'].textContent = '구간을 재생할 수 없습니다.';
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
  clearInterval(active.guideTimer);
  elements['scenario-progress'].hidden = true;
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
    localWav = wav;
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
  display(message, truth.events_s.length, truth.releases_s.length);
  showScenarioWarning(truth);
}

function finish(active, message) {
  if (session !== active) return;
  release(active);
  if (active.startedAt !== undefined) {
    const duration = Math.min(limitSeconds, (performance.now() - active.startedAt) / 1000);
    offerDownloads({
      version: 1,
      duration_s: duration,
      events_s: active.events.filter(time => time <= duration).sort((a, b) => a - b),
      releases_s: active.releases.filter(time => time <= duration).sort((a, b) => a - b),
      scenario: active.scenario,
      source: 'external',
    }, message ?? '시점 기록 완료 · 휴대폰 녹음을 종료하세요.');
    return;
  }
  const capture = encodeCapture(active.chunks, active.events, active.context.sampleRate, active.stopFrame, active);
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
  elements['scenario-progress'].hidden = true;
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
  display('녹음 정리 중', active.events.length, active.releases.length);
  active.flushTimeout = setTimeout(() => finish(active, active.stopMessage ?? '녹음이 중단되었습니다. 수집된 구간만 저장할 수 있습니다.'), 500);
}

function discard() {
  if (saving) return;
  if (session) release(session);
  stopSegment();
  analysis = undefined;
  localWav = undefined;
  eventTimes = [];
  elements.benchmark.hidden = true;
  elements.metrics.replaceChildren();
  elements['event-kind'].replaceChildren();
  elements['event-time'].textContent = '';
  elements['benchmark-offset'].textContent = '';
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
  elements['scenario-warning'].hidden = true;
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
  session = { startedAt: performance.now(), events: [], releases: [], scenario: elements.scenario.value };
  elements.pad.readOnly = false;
  session.timeout = setTimeout(() => stop(timingLimitMessage), limitSeconds * 1000);
  display('시점 기록 중');
  startScenarioProgress(session);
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
    active = {
      context, chunks: [], events: [], releases: [], scenario: elements.scenario.value,
      stopFrame: Infinity, stopping: false,
    };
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
    startScenarioProgress(active);
  } catch {
    if (active && session !== active) return;
    if (active) release(active);
    display(failureMessage);
  }
}

function recordTiming(event) {
  const active = session;
  if (event.repeat || !active || active.stopping || elements.pad.readOnly ||
      document.activeElement !== elements.pad || document.hidden || !document.hasFocus()) return;
  const { context, events, releases, startedAt } = active;
  const times = event.type === 'keydown' ? events : releases;
  const now = performance.now();
  if (startedAt !== undefined) {
    if (now - startedAt >= limitSeconds * 1000) {
      stop(timingLimitMessage);
      return;
    }
    const elapsed = (Math.min(event.timeStamp, now) - startedAt) / 1000;
    if (elapsed < 0) return;
    times.push(elapsed);
  } else {
    times.push(eventFrame(event.timeStamp, now, context.currentTime, context.sampleRate));
  }
  if (active.scenario === 'G') {
    const lastEvent = event.type === 'keydown' ? 'lastDownAt' : 'lastUpAt';
    active[lastEvent] = Math.min(event.timeStamp, now);
  }
  updateCount(events.length, releases.length);
  updateScenarioProgress(active);
}

elements.pad.addEventListener('keydown', recordTiming);
elements.pad.addEventListener('keyup', recordTiming);
elements.scenario.addEventListener('change', updateScenarioGuide);
elements.detector.addEventListener('change', updateDetector);
elements['event-kind'].addEventListener('change', updateEventKind);
elements['previous-event'].addEventListener('click', () => {
  eventIndex--;
  updateEvent();
});
elements['next-event'].addEventListener('click', () => {
  eventIndex++;
  updateEvent();
});
elements['play-event'].addEventListener('click', playEvent);
elements.segment.addEventListener('ended', stopSegment);
elements.playback.addEventListener('play', stopSegment);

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
window.addEventListener('pagehide', () => {
  if (saving) stopSegment();
  else discard();
});
media?.addEventListener('devicechange', () => void listDevices().catch(() => {}));
void listDevices().catch(() => {});
updateScenarioGuide();
updateControls();
