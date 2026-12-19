"""Build a standalone Korean blind listening page from a strength sweep."""

import argparse
import base64
import io
import json
import os
import random
import re
import tempfile
import uuid
import wave
from pathlib import Path

from .listen import SCENARIOS, _number

STRENGTHS = {"g00": 0.0, "g50": 0.5, "g80": 0.8, "g97": 0.97, "g100": 1.0}
METRICS = ("highband_db", "matched_db", "missed_db", "pattern_corr", "outside_delta_dbfs")
AUDIO_BLOCK = re.compile(
    rb'<script type="application/octet-stream" id="([A-F]-[0-5])">[A-Za-z0-9+/]+={0,2}</script>\n'
)
DATA_BLOCK = re.compile(rb'<script type="application/json" id="blind-data">([^<]+)</script>\n')


def _sessions(raw):
    rows = raw["sessions"]
    by_scenario = {row["scenario"]: row for row in rows}
    if len(rows) != len(SCENARIOS) or set(by_scenario) != set(SCENARIOS):
        raise ValueError("summary.json에 A–F 세션이 하나씩 있어야 합니다.")
    rng = random.SystemRandom()
    sessions = []
    for scenario in SCENARIOS:
        row = by_scenario[scenario]
        duration = _number(row["duration_s"])
        if duration <= 0:
            raise ValueError(f"{scenario}: 세션 길이는 0보다 커야 합니다.")
        codes = list(STRENGTHS)
        rng.shuffle(codes)
        variants = []
        for code in codes:
            scores = row["variants"][code]
            strength = _number(scores["strength"])
            if strength != STRENGTHS[code]:
                raise ValueError(f"{scenario}/{code}: summary.json의 강도가 버전과 다릅니다.")
            variants.append({
                "code": code,
                "strength": strength,
                **{key: None if scores[key] is None else _number(scores[key]) for key in METRICS},
            })
        sessions.append({"scenario": scenario, "duration_s": duration, "variants": variants})
    return sessions


def _embed_audio(output, directory, session):
    scenario = session["scenario"]
    expected = None
    for index, code in enumerate(["original", *(entry["code"] for entry in session["variants"])]):
        path = directory / scenario / f"{code}.wav"
        payload = path.read_bytes()
        with wave.open(io.BytesIO(payload), "rb") as wav:
            shape = (wav.getframerate(), wav.getnframes())
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or not shape[1]:
                raise ValueError(f"{scenario}/{code}.wav: 비어 있지 않은 모노 PCM16 필요")
            if len(wav.readframes(shape[1])) != 2 * shape[1]:
                raise ValueError(f"{scenario}/{code}.wav: WAV 데이터가 잘렸습니다.")
        if expected is not None and shape != expected:
            raise ValueError(f"{scenario}/{code}.wav: 원본과 샘플레이트 또는 길이가 다릅니다.")
        expected = shape
        encoded = base64.b64encode(payload).decode("ascii")
        output.write(f'<script type="application/octet-stream" id="{scenario}-{index}">{encoded}</script>\n')


def generate(directory):
    directory = Path(directory)
    sessions = _sessions(json.loads((directory / "summary.json").read_text(encoding="utf-8")))
    target = directory / "index.html"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(HEAD)
            for session in sessions:
                _embed_audio(output, directory, session)
            output.write('<script type="application/json" id="blind-data">')
            output.write(json.dumps({"id": uuid.uuid4().hex, "sessions": sessions}, allow_nan=False))
            output.write("</script>\n")
            output.write(PLAYER)
            output.close()
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return target


def upgrade(source, target):
    source, target = Path(source), Path(target)
    html = source.read_bytes()
    for head, player in ((_LEGACY_HEAD, _LEGACY_PLAYER), (HEAD, PLAYER)):
        prefix, suffix = head.encode("utf-8"), player.encode("utf-8")
        if html.startswith(prefix) and html.endswith(suffix):
            break
    else:
        raise ValueError("지원하는 블라인드 청취 보고서 형식이 아닙니다.")

    start = offset = len(prefix)
    end = len(html) - len(suffix)
    for scenario in SCENARIOS:
        for index in range(6):
            block = AUDIO_BLOCK.match(html, offset, end)
            if block is None or block[1] != f"{scenario}-{index}".encode("ascii"):
                raise ValueError("보고서의 오디오 블록 형식이 올바르지 않습니다.")
            offset = block.end()
    data = DATA_BLOCK.fullmatch(html, offset, end)
    if data is None:
        raise ValueError("보고서의 데이터 블록 형식이 올바르지 않습니다.")
    json.loads(data[1])

    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(HEAD.encode("utf-8"))
            output.write(memoryview(html)[start:end])
            output.write(PLAYER.encode("utf-8"))
            output.close()
            os.link(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description="강도별 결과로 오프라인 블라인드 청취 페이지를 생성합니다.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("directory", type=Path, nargs="?", metavar="DIR")
    mode.add_argument("--upgrade", type=Path, nargs=2, metavar=("OLD.html", "NEW.html"),
                      help="기존 보고서의 데이터와 오디오를 유지하고 화면을 업데이트합니다.")
    args = parser.parse_args(argv)
    try:
        print(upgrade(*args.upgrade) if args.upgrade else generate(args.directory))
    except (OSError, ValueError, TypeError, KeyError, EOFError, wave.Error) as exc:
        parser.exit(1, f"keyveil.blind: {exc}\n")


_LEGACY_HEAD = """<!doctype html>
<html lang="ko">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>KeyVeil 0.4 · 블라인드 청취</title>
<style>
:root { color-scheme: dark; color: #f3f0ed; background: #17171b; font: 16px/1.55 system-ui, sans-serif; }
* { box-sizing: border-box; }
body { margin: 0; }
main { max-width: 860px; margin: auto; padding: clamp(16px, 5vw, 48px); }
h1 { font-size: clamp(1.7rem, 6vw, 2.5rem); margin: 0; }
h2 { font-size: 1.12rem; margin: 0 0 .65rem; }
p { margin: .55rem 0; }
section { background: #212126; border: 1px solid #49454f; border-radius: 12px; padding: 1rem; margin: 1rem 0; }
.controls { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem; }
button, select { color: inherit; background: #302d38; border: 1px solid #81798f; border-radius: 7px; font: inherit; min-height: 42px; padding: .3em .65em; }
button, select, summary { cursor: pointer; }
button[aria-pressed="true"], #play { background: #e4ceff; border-color: #e4ceff; color: #271a37; }
:is(button, input, select, summary):focus-visible { outline: 2px solid #fbc786; outline-offset: 3px; }
#seek { display: block; width: 100%; accent-color: #e4ceff; margin: 1rem 0 .65rem; }
#clock { margin-inline-start: auto; font-variant-numeric: tabular-nums; }
#status, #rating-status { color: #fbc786; }
#results { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { text-align: right; padding: .4em .6em; border-bottom: 1px solid #49454f; }
th:first-child { text-align: left; }
</style>
<main>
<header>
  <h1>KeyVeil 0.4 · 블라인드 청취</h1>
  <p>세션마다 순서를 섞은 다섯 버전을 원본과 같은 위치에서 들어 보세요.</p>
</header>
<section aria-labelledby="session-heading">
  <h2 id="session-heading">세션</h2>
  <div id="sessions-nav" class="controls" role="group" aria-label="세션 선택">
    <button>A</button><button>B</button><button>C</button><button>D</button><button>E</button><button>F</button>
  </div>
</section>
<section aria-labelledby="listen-heading">
  <h2 id="listen-heading">청취</h2>
  <div id="variants" class="controls" role="group" aria-label="청취 버전">
    <button>원본</button><button>버전 1</button><button>버전 2</button><button>버전 3</button><button>버전 4</button><button>버전 5</button>
  </div>
  <input id="seek" type="range" min="0" max="0" step="0.001" value="0" aria-label="재생 위치">
  <div class="controls">
    <button id="play">재생</button>
    <button id="loop" aria-pressed="false" aria-label="현재 위치부터 최대 2초 반복">2초 반복</button>
    <output id="clock" for="seek" aria-live="off"></output>
  </div>
  <p id="status" role="status"></p>
</section>
<section aria-labelledby="rating-heading">
  <h2 id="rating-heading">선택한 버전 평가 (선택 사항)</h2>
  <p id="rating-version"></p>
  <div class="controls">
    <label for="naturalness">소리의 자연스러움</label><select id="naturalness"></select>
    <label for="voice">음성 선명도</label><select id="voice"></select>
  </div>
  <p>1점은 가장 낮고 5점은 가장 높습니다. 평가는 이 브라우저에 저장됩니다.</p>
  <p id="rating-status" role="status"></p>
</section>
<section>
  <details id="reveal">
    <summary>이 세션의 버전 매핑과 지표 공개</summary>
    <div id="results">
      <table aria-label="현재 세션의 버전 매핑과 지표">
        <thead><tr><th scope="col">버전</th><th scope="col">처리</th><th scope="col">강도</th>
          <th scope="col">전체 고역 (dB)</th><th scope="col">적중 고역 (dB)</th><th scope="col">미검출 고역 (dB)</th>
          <th scope="col">패턴 상관</th><th scope="col">이벤트 밖 차이 (dBFS)</th></tr></thead>
        <tbody id="metrics"></tbody>
      </table>
    </div>
    <p>고역 변화는 합성 탭을 더하기 전 원본 대비 값입니다. 적중과 미검출은 down·up을 합쳐 ±20 ms에서 1:1 매칭한 결과입니다.</p>
    <p>패턴 상관은 원본과 최종 처리음에서 이벤트 사이의 스펙트럼 유사도 구조를 비교합니다. 이벤트 밖 차이는 라벨 ±25 ms 바깥의 원본과 최종 처리음의 차이 RMS입니다. 대시(—)는 값이 없음을 뜻합니다.</p>
  </details>
</section>
</main>
"""

_LEGACY_PLAYER = """<script>
"use strict";
const get = id => document.getElementById(id);
const report = JSON.parse(get("blind-data").textContent);
const sessions = report.sessions;
const storageKey = "keyveil.blind." + report.id;
let ratings = {};
try {
  ratings = JSON.parse(localStorage.getItem(storageKey)) ?? {};
} catch {
  // Playback and in-page ratings also work when storage is unavailable.
}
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
const ratingInputs = ["naturalness", "voice"].map(get);
const ratingKey = () => session.scenario + "-" + version;

for (const input of ratingInputs) {
  input.add(new Option("미평가", ""));
  for (let score = 1; score <= 5; score++) input.add(new Option(score, score));
  input.onchange = () => {
    ratings[ratingKey()] = Object.fromEntries(ratingInputs.map(field => [field.id, field.value]));
    try {
      localStorage.setItem(storageKey, JSON.stringify(ratings));
      get("rating-status").textContent = "";
    } catch {
      get("rating-status").textContent = "브라우저 저장소를 사용할 수 없어 이 페이지를 열어 둔 동안만 평가가 유지됩니다.";
    }
  };
}

function showRatings() {
  get("rating-version").textContent = session.scenario + " · " + variantButtons[version].textContent;
  for (const input of ratingInputs) input.value = ratings[ratingKey()]?.[input.id] ?? "";
}

function renderMetrics() {
  const body = get("metrics");
  body.replaceChildren();
  if (!get("reveal").open) return;
  session.variants.forEach((entry, index) => {
    const row = body.insertRow();
    const heading = document.createElement("th");
    heading.scope = "row";
    heading.textContent = variantButtons[index + 1].textContent;
    row.append(heading);
    const {code, strength, highband_db, matched_db, missed_db, pattern_corr, outside_delta_dbfs} = entry;
    row.insertCell().textContent = code;
    row.insertCell().textContent = String(strength);
    for (const value of [highband_db, matched_db, missed_db, pattern_corr, outside_delta_dbfs]) {
      row.insertCell().textContent = value === null ? "—" : fixed(value, 3);
    }
  });
}
get("reveal").ontoggle = renderMetrics;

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
    const now = context.currentTime;
    gain.gain.cancelAndHoldAtTime(now);
    gain.gain.linearRampToValueAtTime(Number(i === index), now + 0.005);
  });
  showRatings();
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
  get("reveal").open = false;
  renderMetrics();
  chooseVersion(0);
  showTransport();
}

function decode(scenario) {
  return Promise.all(variantButtons.map((_, index) => {
    const payload = atob(get(scenario + "-" + index).textContent);
    const bytes = new Uint8Array(payload.length);
    for (let i = 0; i < payload.length; i++) bytes[i] = payload.charCodeAt(i);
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
function tick() {
  if (tracks) showPosition();
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
</script>
"""


COPY_STYLES = """#copy-ratings { margin-top: .55rem; background: #e4ceff; border-color: #e4ceff; color: #271a37; font-weight: 700; }
#copy-status { color: #fbc786; }
#ratings-text { display: block; width: 100%; margin-top: .4rem; font: inherit; }
#ratings-text:focus-visible { outline: 2px solid #fbc786; outline-offset: 3px; }
"""

COPY_UI = """  <button type="button" id="copy-ratings">평가 복사</button>
  <p id="copy-status" role="status">아직 입력한 평가가 없습니다.</p>
  <div id="copy-fallback" hidden>
    <label for="ratings-text">평가 텍스트</label>
    <textarea id="ratings-text" rows="5" readonly></textarea>
  </div>
"""

COPY_SCRIPT = """const copyStatus = get("copy-status");
const copyFallback = get("copy-fallback");
const ratingsText = get("ratings-text");
const emptyRatings = "아직 입력한 평가가 없습니다.";
const scores = ["1", "2", "3", "4", "5"];

function scoredRows() {
  return sessions.flatMap(({scenario}) => variantButtons.flatMap((button, index) => {
    const rating = ratings[scenario + "-" + index];
    const naturalness = scores.includes(rating?.naturalness) ? rating.naturalness : "—";
    const voice = scores.includes(rating?.voice) ? rating.voice : "—";
    if (naturalness === "—" && voice === "—") return [];
    return [[scenario, button.textContent, naturalness, voice].join("\\t")];
  }));
}

function resetCopy() {
  copyFallback.hidden = true;
  copyStatus.textContent = scoredRows().length ? "" : emptyRatings;
}

for (const input of ratingInputs) input.addEventListener("change", resetCopy);

get("copy-ratings").onclick = async () => {
  const rows = scoredRows();
  if (!rows.length) {
    resetCopy();
    return;
  }
  const text = ["세션\\t버전\\t자연스러움\\t음성 선명도", ...rows].join("\\n");
  ratingsText.value = text;
  copyFallback.hidden = false;
  copyStatus.textContent = "아래 텍스트를 선택해 복사할 수 있습니다.";
  try {
    await navigator.clipboard.writeText(text);
    if (!copyFallback.hidden && ratingsText.value === text) copyStatus.textContent = "평가를 복사했습니다.";
  } catch {
    if (copyFallback.hidden || ratingsText.value !== text) return;
    ratingsText.focus();
    ratingsText.select();
  }
};
resetCopy();

"""

HEAD = _LEGACY_HEAD.replace("</style>", COPY_STYLES + "</style>").replace("</header>", COPY_UI + "</header>")
PLAYER = _LEGACY_PLAYER.replace("function showRatings()", COPY_SCRIPT + "function showRatings()")


if __name__ == "__main__":
    main()
