"""Build a self-contained local listening report from an experiment directory."""

import argparse
import base64
import json
import math
import tempfile
import wave
from pathlib import Path

SCENARIOS = "ABCDEF"
VARIANTS = ("original", "baseline", "add", "model")
METRICS = (
    "tp", "fp", "fn", "down_hits", "up_hits", "precision", "recall", "f1",
    "changed_pct", "delta_rms", "highband_db",
)


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("summary.json의 지표는 유한한 숫자여야 합니다.")
    return value


def _sessions(raw):
    rows = raw["sessions"]
    by_scenario = {row["scenario"]: row for row in rows}
    if len(rows) != len(SCENARIOS) or set(by_scenario) != set(SCENARIOS):
        raise ValueError("summary.json에 A–F 세션이 하나씩 있어야 합니다.")
    sessions = []
    for scenario in SCENARIOS:
        row = by_scenario[scenario]
        session = {"scenario": scenario}
        for key in ("duration_s", "downs", "ups", "offset_ms"):
            session[key] = _number(row[key])
        for variant in ("baseline", "model"):
            session[variant] = {
                key: None if row[variant][key] is None else _number(row[variant][key])
                for key in METRICS
            }
        sessions.append(session)
    return sessions


def generate(directory):
    directory = Path(directory)
    sessions = _sessions(json.loads((directory / "summary.json").read_text(encoding="utf-8")))
    target = directory / "index.html"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=directory, delete=False,
    ) as output:
        temporary = Path(output.name)
        try:
            output.write(HEAD)
            output.write('<script type="application/json" id="sessions">')
            output.write(json.dumps(sessions, allow_nan=False))
            output.write("</script>\n")
            for scenario in SCENARIOS:
                expected = None
                for variant in VARIANTS:
                    path = directory / scenario / f"{variant}.wav"
                    with wave.open(str(path), "rb") as wav:
                        shape = (wav.getnchannels(), wav.getframerate(), wav.getnframes())
                        if wav.getsampwidth() != 2 or not shape[2]:
                            raise ValueError(f"{scenario}/{variant}.wav: 비어 있지 않은 PCM16 필요")
                    if expected is not None and shape != expected:
                        raise ValueError(f"{scenario}/{variant}.wav: 원본과 WAV 형식 또는 길이가 다릅니다.")
                    expected = shape
                    output.write(f'<script type="application/octet-stream" id="{scenario}-{variant}">')
                    output.write(base64.b64encode(path.read_bytes()).decode("ascii"))
                    output.write("</script>\n")
            output.write(PLAYER)
            output.close()
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description="실험 결과로 오프라인 청취 리포트를 생성합니다.")
    parser.add_argument("directory", type=Path, metavar="NEW_DIR")
    args = parser.parse_args(argv)
    try:
        print(generate(args.directory))
    except (OSError, ValueError, TypeError, KeyError, EOFError, wave.Error) as exc:
        parser.exit(1, f"keyveil.listen: {exc}\n")


HEAD = """<!doctype html>
<html lang="ko">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>KeyVeil 0.3 · 비공개 청취 리포트</title>
<style>
:root { color-scheme: dark; color: #edf5f1; background: #111915; font: 16px/1.55 system-ui, sans-serif; }
* { box-sizing: border-box; }
body { margin: 0; }
main { max-width: 850px; padding: clamp(18px, 5vw, 48px); margin: auto; }
header { border-bottom: 1px solid #385047; margin-bottom: 1.3rem; padding-bottom: .7rem; }
.kicker { color: #a8dfbf; font-weight: 650; }
h1 { font-size: clamp(1.65rem, 6vw, 2.55rem); line-height: 1.2; margin: .2em 0; }
h2 { font-size: 1.15rem; margin: 0 0 .5rem; }
p { margin: .55rem 0; }
.muted, footer { color: #bbcfc4; }
.panel { background: #1a2721; border: 1px solid #385047; border-radius: 16px; padding: clamp(12px, 3vw, 22px); margin-bottom: 1rem; }
.buttons { display: flex; flex-wrap: wrap; gap: .45rem; }
button { border: 1px solid #637e70; border-radius: 8px; color: inherit; background: #24372c; font: inherit; padding: .4em .7em; min-height: 42px; cursor: pointer; }
button[aria-pressed="true"], #play { background: #b7f0cc; color: #14281b; border-color: #b7f0cc; font-weight: 680; }
button:focus-visible, input:focus-visible { outline: 2px solid #f9cb75; outline-offset: 3px; }
#sessions-nav button { min-width: 2.5rem; }
#seek { width: 100%; accent-color: #b7f0cc; margin: 1rem 0 .25rem; }
.transport { display: flex; align-items: center; flex-wrap: wrap; gap: .55rem; }
#clock { margin-inline-start: auto; font-variant-numeric: tabular-nums; }
#status { min-height: 1.55em; color: #f9cb75; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { padding: .45rem .25rem; border-bottom: 1px solid #385047; }
th:first-child { text-align: left; }
td { text-align: center; }
tbody th { font-weight: 500; }
footer { font-size: .87rem; }
</style>
<main>
<header>
  <div class="kicker">KeyVeil 0.3 · 오프라인 실험</div>
  <h1>비공개 청취 리포트</h1>
  <p class="muted">같은 구간에서 원본과 세 가지 처리음을 비교합니다.</p>
</header>
<section class="panel" aria-labelledby="session-heading">
  <h2 id="session-heading">세션</h2>
  <div id="sessions-nav" class="buttons" role="group" aria-label="세션 선택">
    <button>A</button><button>B</button><button>C</button><button>D</button><button>E</button><button>F</button>
  </div>
  <p id="session-info" class="muted"></p>
</section>
<section class="panel" aria-labelledby="listen-heading">
  <h2 id="listen-heading">청취 비교</h2>
  <div id="variants" class="buttons" role="group" aria-label="청취 버전">
    <button>원본</button><button>기존 대체</button><button>탭 추가</button><button>감쇠 + 탭</button>
  </div>
  <input id="seek" type="range" min="0" max="0" value="0" step="0.001" aria-label="재생 위치">
  <div class="transport">
    <button id="play">재생</button>
    <button id="loop" aria-pressed="false" aria-label="현재 위치부터 최대 2초 반복">2초 반복</button>
    <output id="clock"></output>
  </div>
  <p id="status" role="status"></p>
  <p class="muted">탭 추가와 감쇠 + 탭은 같은 검출 시점과 합성 탭을 사용합니다.</p>
</section>
<section class="panel" aria-labelledby="metrics-heading">
  <h2 id="metrics-heading">기존 대체와 모델 비교</h2>
  <table aria-labelledby="metrics-heading">
    <thead><tr><th scope="col">지표</th><th scope="col">기존 대체</th><th scope="col">모델</th></tr></thead>
    <tbody id="metrics"></tbody>
  </table>
  <p id="control-note" class="muted" hidden>라벨 이벤트가 없는 대조군입니다. 오탐과 신호 변화를 확인하세요.</p>
</section>
<footer>
  <p>매칭은 down·up을 합쳐 1:1로 계산합니다. 유형별 적중은 예측 유형과 무관하게 해당 라벨을 맞힌 수입니다.</p>
  <p>고역 변화는 라벨 구간에서 원본 대비 감쇠만 적용했을 때의 에너지 차이입니다. 음수 dB는 합성 탭을 더하기 전의 감쇠를 뜻합니다.</p>
  <p>이 실험은 소리 유형과 처리 영향을 비교합니다. 키 식별·텍스트 복원은 측정 범위 밖이며, 프라이버시 점수는 제공하지 않습니다. 이 HTML은 원본 음성을 포함합니다.</p>
</footer>
</main>
"""

PLAYER = """<script>
"use strict";
const get = id => document.getElementById(id);
const sessions = JSON.parse(get("sessions").textContent);
const variants = ["original", "baseline", "add", "model"];
const sessionButtons = [...get("sessions-nav").children];
const variantButtons = [...get("variants").children];
const seek = get("seek");
const play = get("play");
const loopButton = get("loop");
const status = get("status");

let context, buffers, decoding, tracks, startedAt, repeat;
let session, version = 0, cursor = 0, duration = 0, request = 0;
let loading = false;

const fixed = (n, digits = 1) => n.toFixed(digits);
const rows = [
  ["tp", "적중"], ["fp", "오탐"], ["fn", "미검출"],
  ["down_hits", "Down 라벨 적중"], ["up_hits", "Up 라벨 적중"],
  ["precision", "정밀도", n => fixed(n * 100) + "%"],
  ["recall", "재현율", n => fixed(n * 100) + "%"],
  ["f1", "F1", n => fixed(n * 100) + "%"],
  ["changed_pct", "변경 프레임", n => fixed(n, 2) + "%"],
  ["delta_rms", "차이 RMS", n => fixed(n, 6)],
  ["highband_db", "고역 변화", n => fixed(n) + " dB"],
];

function renderMetrics() {
  const noTruth = session.downs + session.ups === 0;
  get("control-note").hidden = !noTruth;
  const body = get("metrics");
  body.replaceChildren();
  for (const [key, label, format = String] of rows) {
    const row = body.insertRow();
    const heading = document.createElement("th");
    heading.scope = "row";
    heading.textContent = label;
    row.append(heading);
    for (const variant of ["baseline", "model"]) {
      const value = session[variant][key];
      const undefinedForControl = noTruth && ["recall", "f1", "highband_db"].includes(key);
      row.insertCell().textContent = value === null || undefinedForControl ? "—" : format(value);
    }
  }
}

function position() {
  if (!tracks) return cursor;
  const now = cursor + Math.max(0, context.currentTime - startedAt);
  if (repeat && now >= repeat.end) {
    return repeat.start + (now - repeat.start) % (repeat.end - repeat.start);
  }
  return Math.min(duration, now);
}

function showPosition() {
  const time = position();
  seek.value = time;
  seek.setAttribute("aria-valuetext", fixed(time, 2) + "초");
  get("clock").textContent = fixed(time, 2) + " / " + fixed(duration, 2) + "초";
}

function showTransport() {
  play.textContent = loading ? "불러오기 취소" : tracks ? "일시정지" : "재생";
  loopButton.setAttribute("aria-pressed", Boolean(repeat));
  loopButton.textContent = repeat
    ? fixed(repeat.start, 2) + "–" + fixed(repeat.end, 2) + "초 반복"
    : "2초 반복";
  showPosition();
}

function stop() {
  cursor = position();
  if (!tracks) return;
  const previous = tracks;
  tracks = null;
  for (const {source, gain} of previous) {
    source.onended = null;
    source.stop();
    source.disconnect();
    gain.disconnect();
  }
}

function start() {
  if (cursor >= duration) cursor = repeat ? repeat.start : 0;
  startedAt = context.currentTime + 0.025;
  tracks = buffers.map((buffer, i) => {
    const source = context.createBufferSource();
    const gain = context.createGain();
    source.buffer = buffer;
    if (repeat) {
      source.loop = true;
      source.loopStart = repeat.start;
      source.loopEnd = repeat.end;
    }
    gain.gain.value = Number(i === version);
    source.connect(gain).connect(context.destination);
    return {source, gain};
  });
  tracks[0].source.onended = () => {
    stop();
    cursor = duration;
    showTransport();
  };
  for (const {source} of tracks) source.start(startedAt, cursor);
}

function chooseVersion(index) {
  version = index;
  variantButtons.forEach((button, i) => button.setAttribute("aria-pressed", i === index));
  tracks?.forEach(({gain}, i) => {
    gain.gain.setTargetAtTime(Number(i === index), context.currentTime, 0.003);
  });
}

function chooseSession(index) {
  ++request;
  stop();
  loading = false;
  buffers = decoding = repeat = null;
  session = sessions[index];
  cursor = 0;
  duration = session.duration_s;
  seek.max = duration;
  status.textContent = "";
  sessionButtons.forEach((button, i) => button.setAttribute("aria-pressed", i === index));
  get("session-info").textContent = fixed(duration, 2) + "초 · Down " + session.downs
    + " · Up " + session.ups + " · 정렬 오프셋 " + fixed(session.offset_ms, 2) + " ms";
  renderMetrics();
  showTransport();
}

function decode(scenario) {
  return Promise.all(variants.map(variant => {
    const payload = get(scenario + "-" + variant).textContent;
    const bytes = Uint8Array.from(atob(payload), char => char.charCodeAt(0));
    return context.decodeAudioData(bytes.buffer);
  }));
}

play.onclick = async () => {
  const token = ++request;
  if (tracks || loading) {
    stop();
    loading = false;
    status.textContent = "";
    showTransport();
    return;
  }
  loading = true;
  status.textContent = "오디오를 불러오는 중…";
  showTransport();
  try {
    context ??= new AudioContext();
    await context.resume();
    if (token !== request) return;
    decoding ??= decode(session.scenario);
    const decoded = await decoding;
    if (token !== request) return;
    buffers = decoded;
    duration = decoded[0].duration;
    seek.max = duration;
    if (repeat) repeat.end = Math.min(repeat.end, duration);
    if (repeat && repeat.start >= repeat.end) repeat = null;
    start();
    status.textContent = "";
  } catch {
    if (token !== request) return;
    decoding = null;
    status.textContent = "오디오를 재생할 수 없습니다.";
  } finally {
    if (token === request) {
      loading = false;
      showTransport();
    }
  }
};

seek.oninput = () => {
  const next = Number(seek.value);
  const playing = Boolean(tracks);
  stop();
  cursor = next;
  if (repeat && (next < repeat.start || next >= repeat.end)) repeat = null;
  if (playing && cursor < duration) start();
  showTransport();
};

loopButton.onclick = () => {
  const playing = Boolean(tracks);
  stop();
  if (repeat) {
    repeat = null;
  } else if (duration > 0) {
    if (cursor >= duration) cursor = Math.max(0, duration - 2);
    repeat = {start: cursor, end: Math.min(duration, cursor + 2)};
  }
  if (playing) start();
  showTransport();
};

sessionButtons.forEach((button, i) => button.onclick = () => {
  if (session !== sessions[i]) chooseSession(i);
});
variantButtons.forEach((button, i) => button.onclick = () => chooseVersion(i));
chooseSession(0);
chooseVersion(0);
function tick() {
  if (tracks) showPosition();
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
</script>
"""


if __name__ == "__main__":
    main()
