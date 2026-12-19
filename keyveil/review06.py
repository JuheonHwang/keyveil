"""Build the standalone Phase 0.6 audio audit review."""

import argparse
import base64
import io
import json
import math
import tempfile
import wave
from pathlib import Path

SCENARIOS = "ABCDEFGHI"
REQUIRED = set("ABCDEF")
KINDS = ("down", "up")
GROUPS = ("weak", "normal", "strong")


def _number(value, name, *, nullable=False):
    if nullable and value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name}: 유한한 숫자가 필요합니다.")
    return value


def _boolean(value, name):
    if type(value) is not bool:
        raise ValueError(f"{name}: 불리언이 필요합니다.")
    return value


def _sessions(raw):
    rows = raw["sessions"]
    if not isinstance(rows, list):
        raise ValueError("audit.json: sessions 배열이 필요합니다.")
    sessions = {}
    for row in rows:
        scenario = row["scenario"]
        if scenario not in tuple(SCENARIOS) or scenario in sessions:
            raise ValueError("audit.json: 잘못되었거나 중복된 시나리오입니다.")
        if not isinstance(row["events"], list):
            raise ValueError(f"{scenario}: events 배열이 필요합니다.")
        events = []
        for event in row["events"]:
            kind, group = event["kind"], event["group"]
            if kind not in KINDS or (group is not None and (scenario != "H" or group not in GROUPS)):
                raise ValueError(f"{scenario}: 잘못된 이벤트 유형 또는 강도입니다.")
            high = _number(event["high_fraction"], "high_fraction", nullable=True)
            if high is not None and not 0 <= high <= 1:
                raise ValueError(f"{scenario}: high_fraction은 0–1 범위여야 합니다.")
            events.append({
                "time_s": _number(event["time_s"], "time_s"),
                "kind": kind,
                "matched": _boolean(event["matched"], "matched"),
                "lag_ms": _number(event["lag_ms"], "lag_ms", nullable=True),
                "rms_dbfs": _number(event["rms_dbfs"], "rms_dbfs", nullable=True),
                "high_fraction": high,
                "group": group,
            })
        sessions[scenario] = {
            "scenario": scenario,
            "offset_ms": _number(row["offset_ms"], "offset_ms"),
            "offset_reliable": _boolean(row["offset_reliable"], "offset_reliable"),
            "events": sorted(events, key=lambda event: event["time_s"]),
        }
    if not REQUIRED <= sessions.keys():
        raise ValueError("audit.json: A–F 세션이 모두 필요합니다.")
    return [sessions[key] for key in sorted(sessions)]


def generate(directory):
    directory = Path(directory)
    sessions = _sessions(json.loads((directory / "audit.json").read_text(encoding="utf-8")))
    target = directory / "index.html"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(HEAD)
            for session in sessions:
                scenario = session["scenario"]
                path = directory / f"{scenario}.wav"
                data = path.read_bytes()
                try:
                    with wave.open(io.BytesIO(data), "rb") as wav:
                        frames = wav.getnframes()
                        frame_size = wav.getnchannels() * wav.getsampwidth()
                        if not frames or len(wav.readframes(frames)) != frames * frame_size:
                            raise ValueError("비어 있거나 잘린 PCM WAV입니다.")
                        session["duration_s"] = frames / wav.getframerate()
                except (wave.Error, EOFError, ValueError) as exc:
                    raise ValueError(f"{path.name}: {exc}") from exc
                output.write(f'<script type="application/octet-stream" id="wav-{scenario}">')
                output.write(base64.b64encode(data).decode("ascii"))
                output.write("</script>\n")
            output.write('<script type="application/json" id="audit-data">')
            output.write(json.dumps(sessions, allow_nan=False))
            output.write("</script>\n")
            output.write(PLAYER)
            output.close()
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description="KeyVeil 오프라인 오디오 감사 리포트를 생성합니다.")
    parser.add_argument("directory", type=Path, metavar="NEW_DIR")
    args = parser.parse_args(argv)
    try:
        print(generate(args.directory))
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.exit(1, f"keyveil.review06: {exc}\n")


HEAD = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>KeyVeil 0.6 · 오디오 품질 감사</title>
<style>
:root { color-scheme: dark; color: #edf3f7; background: #111923; font: 16px/1.55 system-ui,sans-serif;
  --muted: #b3c2cf; --line: #364a5b; --surface: #192633; --label: #94ead7; --peak: #ffcd8a; }
* { box-sizing: border-box; }
body { margin: 0; }
main { max-width: 1140px; margin: auto; padding: clamp(16px,4vw,48px); }
header { margin-bottom: 1.4rem; }
h1 { font-size: clamp(1.85rem,5vw,3rem); line-height: 1.2; margin: .2rem 0; }
h2 { font-size: 1.25rem; margin: 0 0 .7rem; }
p { margin: .5rem 0; }
.brand, .label { color: var(--label); }
.peak, .warning { color: var(--peak); }
.muted, footer { color: var(--muted); }
section { background: var(--surface); border: 1px solid var(--line); border-radius: 16px;
  padding: clamp(14px,3vw,25px); margin-bottom: 1rem; }
.filters, .bar { display: flex; flex-wrap: wrap; gap: .65rem; align-items: end; }
.filters label { display: grid; gap: .25rem; flex: 1 1 125px; color: var(--muted); }
button, select { min-height: 42px; max-width: 100%; font: inherit; color: inherit; background: #233749;
  border: 1px solid #577085; border-radius: 8px; padding: .35rem .65rem; }
button, select, input[type=range] { cursor: pointer; }
:disabled { opacity: .55; cursor: default; }
#play { background: var(--label); color: #132b2c; border-color: var(--label); font-weight: 700; }
:focus-visible { outline: 2px solid var(--peak); outline-offset: 3px; }
#event { flex: 1 1 170px; min-width: 0; }
#timeline { position: relative; height: 3.25rem; border-radius: 8px; background: #101b25; margin-top: .75rem; }
#timeline::before { content: ""; position: absolute; top: 50%; right: 0; left: 0; border-top: 1px solid #597183; }
.marker { position: absolute; width: 0; border-left: 3px solid currentColor; transform: translateX(-50%); }
#label-mark { top: 13%; height: 74%; }
#peak-mark { top: 36%; height: 52%; border-left-style: dashed; }
#cursor-mark { top: 0; height: 100%; border-left: 1px solid white; }
#seek { width: 100%; margin: .65rem 0 0; accent-color: var(--label); }
#clock { margin-inline-start: auto; }
output, table { font-variant-numeric: tabular-nums; }
#status { min-height: 1.55em; }
.table-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; white-space: nowrap; font-size: .9rem; }
th, td { text-align: left; padding: .52rem .75rem; border-bottom: 1px solid var(--line); }
tbody tr:first-child { background: #213648; }
footer { font-size: .9rem; }
</style>
</head>
<body>
<main>
<header>
  <div class="brand">KeyVeil 0.6 · 오프라인 리포트</div>
  <h1>오디오 품질 감사</h1>
  <p class="muted">정렬된 이벤트와 주변 원음을 비교해 적중과 미검출을 검토합니다.</p>
</header>
<section aria-labelledby="event-heading">
  <h2 id="event-heading">이벤트 청취</h2>
  <div class="filters">
    <label>시나리오 <select id="scenario"><option value="">전체</option></select></label>
    <label>검출 <select id="match"><option value="">전체</option><option value="matched">적중</option><option value="missed" selected>미검출</option></select></label>
    <label>유형 <select id="kind"><option value="">전체</option><option value="down">Down</option><option value="up">Up</option></select></label>
    <label>H 입력 강도 <select id="group"><option value="">전체</option><option value="weak">약하게</option><option value="normal">보통</option><option value="strong">강하게</option></select></label>
  </div>
  <p id="results" class="muted" aria-live="polite"></p>
  <div class="bar">
    <button id="prev">이전</button><button id="next">다음</button>
    <select id="event" aria-label="개별 이벤트 선택"></select>
  </div>
  <p id="event-info" aria-live="polite"></p>
  <p id="offset" class="muted"></p>
  <div id="timeline" aria-hidden="true">
    <span id="label-mark" class="marker label" hidden></span>
    <span id="peak-mark" class="marker peak" hidden></span>
    <span id="cursor-mark" class="marker" hidden></span>
  </div>
  <input id="seek" type="range" min="0" max="0" step="any" value="0" aria-label="재생 위치">
  <div class="bar">
    <button id="play">재생</button><button id="replay">처음부터 재생</button>
    <output id="clock" for="seek"></output>
  </div>
  <p id="markers" class="muted"></p>
  <p id="status" class="warning" role="status"></p>
</section>
<section aria-labelledby="summary-heading">
  <h2 id="summary-heading">전체 및 시나리오별 분포</h2>
  <p class="muted">전체 이벤트 기준입니다. Down·Up은 적중/전체 수입니다. 지표는 유효 표본 수와 최소 / 중앙값 / 90백분위 / 최대를 표시합니다.</p>
  <div class="table-wrap" tabindex="0" role="region" aria-labelledby="summary-heading">
    <table>
      <thead><tr><th scope="col">시나리오</th><th scope="col">Down</th><th scope="col">Up</th>
      <th scope="col">지연 (ms)</th><th scope="col">RMS (dBFS)</th><th scope="col">1.8 kHz 초과 에너지 (%)</th>
      <th scope="col">정렬 오프셋</th></tr></thead>
      <tbody id="summary"></tbody>
    </table>
  </div>
</section>
<footer>
  <p>지연은 인접 음향 피크 시각에서 정렬 라벨 시각을 뺀 값입니다. 주변 피크와 RMS·고역 비율에는 배경음, 음성, 다른 입력 소리가 섞일 수 있습니다. 정렬 신뢰도가 낮으면 라벨과 피크의 시간차를 주의해서 해석하세요.</p>
  <p>이 파일에는 원본 오디오가 포함됩니다. 재생과 분석은 브라우저에서 처리되며 데이터는 전송되지 않습니다.</p>
</footer>
</main>
"""

PLAYER = """<script>
"use strict";
const get = id => document.getElementById(id);
const sessions = JSON.parse(get("audit-data").textContent);
const all = sessions.flatMap(session => session.events.map(event => ({ session, event })));
const scenario = get("scenario"), match = get("match"), kind = get("kind"), group = get("group");
const menu = get("event"), seek = get("seek"), play = get("play"), replay = get("replay");
const previous = get("prev"), next = get("next"), status = get("status");
const groups = { weak: "약하게", normal: "보통", strong: "강하게" };
const fixed = (value, digits = 1) => value.toFixed(digits);
const metric = (value, unit, scale = 1) => value === null ? "—" : fixed(value * scale) + unit;
const offsetText = session => metric(session.offset_ms, " ms") +
  (session.offset_reliable ? "" : " · 정렬 신뢰도 낮음");
const timeText = value => fixed(value, 3) + "초";
let filtered = [], index = -1, clip, cursor = 0, startedAt = 0;
let context, decodedSession, decoding, buffer, source, request = 0, loading = false;

function summaryRow(label, events, offset) {
  const count = kind => {
    const typed = events.filter(event => event.kind === kind);
    return typed.filter(event => event.matched).length + " / " + typed.length;
  };
  const distribution = (key, scale = 1) => {
    const values = events.map(event => event[key]).filter(value => value !== null).sort((a, b) => a - b);
    if (!values.length) return "—";
    const quantile = p => {
      const i = (values.length - 1) * p;
      const fraction = i % 1;
      return values[Math.floor(i)] * (1 - fraction) + values[Math.ceil(i)] * fraction;
    };
    return "n=" + values.length + " · " + [0, .5, .9, 1].map(p => fixed(quantile(p) * scale)).join(" / ");
  };
  const row = get("summary").insertRow();
  const head = document.createElement("th");
  head.scope = "row";
  head.textContent = label;
  row.append(head);
  for (const cell of [count("down"), count("up"), distribution("lag_ms"),
    distribution("rms_dbfs"), distribution("high_fraction", 100), offset]) {
    row.insertCell().textContent = cell;
  }
}

function position() {
  return source ? Math.min(clip.end, cursor + Math.max(0, context.currentTime - startedAt)) : cursor;
}

function mark(id, time) {
  const marker = get(id);
  marker.hidden = !clip || time === null || time < clip.start || time > clip.end;
  if (!marker.hidden) marker.style.left = 100 * (time - clip.start) / (clip.end - clip.start) + "%";
}

function showPosition() {
  const time = position();
  seek.value = time;
  seek.setAttribute("aria-valuetext", timeText(time));
  get("clock").textContent = clip ? timeText(time) + " / " + timeText(clip.end) : "—";
  mark("cursor-mark", time);
}

function showTransport() {
  play.textContent = loading ? "불러오기 취소" : source ? "일시정지" : "재생";
  play.disabled = replay.disabled = seek.disabled = !clip;
  showPosition();
}

function stop() {
  cursor = position();
  if (!source) return;
  source.onended = null;
  source.stop();
  source.disconnect();
  source = null;
}

function cancel() {
  ++request;
  stop();
  loading = false;
  status.textContent = "";
}

function selectEvent(selected) {
  cancel();
  index = selected;
  menu.value = String(index);
  previous.disabled = index <= 0;
  next.disabled = index < 0 || index + 1 >= filtered.length;
  menu.disabled = index < 0;
  clip = null;
  cursor = 0;
  const selectedEvent = filtered[index];
  get("event-info").textContent = "";
  get("offset").textContent = "";
  get("markers").textContent = "";
  if (selectedEvent) {
    const {event, session} = selectedEvent;
    const label = event.time_s;
    const peak = event.lag_ms === null ? null : label + event.lag_ms / 1000;
    const inAudio = time => time !== null && time >= 0 && time <= session.duration_s;
    const markers = [label, peak].filter(inAudio);
    if (markers.length) {
      clip = {
        session,
        start: Math.max(0, Math.min(...markers) - .65),
        end: Math.min(session.duration_s, Math.max(...markers) + .85),
      };
      cursor = clip.start;
    } else {
      status.textContent = "라벨과 인접 피크가 오디오 범위 밖에 있습니다.";
    }
    get("event-info").textContent = (event.matched ? "적중" : "미검출") +
      " · 지연 " + metric(event.lag_ms, " ms") + " · RMS " + metric(event.rms_dbfs, " dBFS") +
      " · 고역 " + metric(event.high_fraction, "%", 100);
    get("offset").textContent = "정렬 오프셋 " + offsetText(session);
    get("offset").classList.toggle("warning", !session.offset_reliable);
    const markerText = time => time === null ? "없음" : timeText(time) + (inAudio(time) ? "" : " (범위 밖)");
    get("markers").textContent = "민트 실선 · 라벨 " + markerText(label) +
      " / 주황 점선 · 인접 피크 " + markerText(peak);
    mark("label-mark", label);
    mark("peak-mark", peak);
  } else {
    mark("label-mark", null);
    mark("peak-mark", null);
  }
  seek.min = clip?.start ?? 0;
  seek.max = clip?.end ?? 0;
  showTransport();
}

function filter() {
  group.disabled = !sessions.some(session => session.scenario === "H") ||
    Boolean(scenario.value && scenario.value !== "H");
  if (group.disabled) group.value = "";
  filtered = all.filter(({session, event}) => (!scenario.value || session.scenario === scenario.value) &&
    (!match.value || event.matched === (match.value === "matched")) &&
    (!kind.value || event.kind === kind.value) && (!group.value || event.group === group.value));
  menu.replaceChildren(...filtered.map(({session, event}, i) => {
    const strength = event.group === null ? "" : " · " + groups[event.group];
    return new Option((i + 1) + ". " + session.scenario + " · " + event.kind +
      " · " + timeText(event.time_s) + strength, i);
  }));
  get("results").textContent = filtered.length ? filtered.length + "개 이벤트" : "조건에 맞는 이벤트가 없습니다.";
  selectEvent(filtered.length ? 0 : -1);
}

function start() {
  if (cursor >= clip.end || cursor >= buffer.duration) cursor = clip.start;
  const duration = Math.min(clip.end, buffer.duration) - cursor;
  if (duration <= 0) throw new Error("Empty audio clip");
  const track = context.createBufferSource();
  track.buffer = buffer;
  track.connect(context.destination);
  track.onended = () => {
    track.disconnect();
    source = null;
    cursor = clip.end;
    showTransport();
  };
  startedAt = context.currentTime;
  track.start(startedAt, cursor, duration);
  source = track;
}

function decode(session) {
  if (decodedSession !== session) {
    const binary = atob(get("wav-" + session.scenario).textContent);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    decoding = context.decodeAudioData(bytes.buffer).catch(error => {
      if (decodedSession === session) decodedSession = null;
      throw error;
    });
    decodedSession = session;
  }
  return decoding;
}

async function listen() {
  const token = ++request;
  loading = true;
  status.textContent = "오디오를 불러오는 중…";
  showTransport();
  try {
    context ??= new AudioContext();
    await context.resume();
    if (token !== request) return;
    const decoded = await decode(clip.session);
    if (token !== request) return;
    buffer = decoded;
    start();
    status.textContent = "";
  } catch {
    if (token === request) status.textContent = "오디오를 재생할 수 없습니다.";
  } finally {
    if (token === request) {
      loading = false;
      showTransport();
    }
  }
}

play.onclick = () => {
  if (!source && !loading) return listen();
  cancel();
  showTransport();
};
replay.onclick = () => {
  cancel();
  cursor = clip.start;
  return listen();
};
seek.oninput = () => {
  const time = Number(seek.value);
  const playing = Boolean(source);
  stop();
  cursor = time;
  if (playing && cursor < Math.min(clip.end, buffer.duration)) start();
  showTransport();
};
previous.onclick = () => selectEvent(index - 1);
next.onclick = () => selectEvent(index + 1);
menu.onchange = () => selectEvent(Number(menu.value));
for (const select of [scenario, match, kind, group]) select.onchange = filter;
summaryRow("통합", all.map(({event}) => event), "—");
for (const session of sessions) {
  scenario.add(new Option(session.scenario, session.scenario));
  summaryRow(session.scenario, session.events, offsetText(session));
}
scenario.value = "D";
filter();
function tick() {
  if (source) showPosition();
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
