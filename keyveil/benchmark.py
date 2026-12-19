"""Phase 0.1 transient-timing benchmark.

Only *timing* of acoustic transients is evaluated. No key identity or text is
read, produced or stored.  Usage::

    python -m keyveil.benchmark input.wav [--truth capture.json] [--offset-ms 45] \\
        [--calibration-wav cal.wav --calibration-truth cal.json] --out NEW_DIR

Writes ``index.html`` (standalone, offline Korean report with embedded audio)
and ``results.json`` into a directory that must not exist yet.
"""
import argparse
import base64
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.io import wavfile
from scipy.optimize import linear_sum_assignment

DETECTORS = ("adaptive", "baseline", "flux", "neural")
CALIBRATED = "calibrated"  # optional 5th detector, needs a separate calibration session
DEFAULT_TOLERANCE_MS = 30.0
DURATION_SLACK_S = 0.05
RESULTS_VERSION = 1


# --------------------------------------------------------------------------
# Input loading / validation
# --------------------------------------------------------------------------
def read_wav(path):
    """Read PCM8/16/24/32 or float WAV -> (float32 (frames, channels), rate)."""
    try:
        rate, data = wavfile.read(str(path))
    except Exception as exc:  # scipy raises a variety of types
        raise ValueError(f"WAV 파일을 읽을 수 없습니다 ({path}): {exc}") from exc
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError("WAV 오디오가 비어 있습니다")
    if rate <= 0:
        raise ValueError("샘플레이트가 올바르지 않습니다")
    kind = data.dtype
    if kind == np.uint8:
        audio = (data.astype(np.float32) - 128.0) / 128.0
    elif kind == np.int16:
        audio = data.astype(np.float32) / 32768.0
    elif kind == np.int32:
        audio = (data.astype(np.float64) / 2147483648.0).astype(np.float32)
    elif kind in (np.float32, np.float64):
        audio = data.astype(np.float32)
    else:
        raise ValueError(f"지원하지 않는 WAV 형식입니다: {kind}")
    if not np.all(np.isfinite(audio)):
        raise ValueError("오디오에 NaN/Inf 가 포함되어 있습니다")
    return np.ascontiguousarray(audio), int(rate)


def _clean_times(values, name, duration_s, slack):
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{name}: 시간 목록(list)이어야 합니다")
    out = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name}: 숫자가 아닌 시간 값 {v!r}")
        v = float(v)
        if not math.isfinite(v):
            raise ValueError(f"{name}: 유한하지 않은 시간 값 {v!r}")
        if v < 0 or v > duration_s + slack:
            raise ValueError(f"{name}: 시간 {v}s 가 [0, {duration_s:.6f}]s 범위를 벗어났습니다")
        out.append(v)
    return out


def load_truth(path, audio_duration_s):
    """Validate capture.json and return sorted ground-truth event seconds."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"truth JSON 을 읽을 수 없습니다: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError("truth JSON 최상위는 객체여야 합니다")
    if doc.get("version") != 1 or isinstance(doc.get("version"), bool):
        raise ValueError("truth JSON version 은 1 이어야 합니다")
    duration = doc.get("duration_s")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise ValueError("truth JSON duration_s 는 숫자여야 합니다")
    duration = float(duration)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("truth JSON duration_s 는 0 보다 큰 유한한 값이어야 합니다")
    if abs(duration - audio_duration_s) > DURATION_SLACK_S:
        raise ValueError(
            f"truth duration_s={duration:.3f}s 와 오디오 길이 {audio_duration_s:.3f}s 가 "
            f"{DURATION_SLACK_S}s 이상 다릅니다"
        )
    if "events_s" not in doc:
        raise ValueError("truth JSON 에 events_s 가 없습니다")
    events = _clean_times(doc["events_s"], "events_s", duration, 0.0)
    return sorted(events), duration


def validate_offset_ms(offset_ms):
    if isinstance(offset_ms, bool) or not isinstance(offset_ms, (int, float)) or not math.isfinite(offset_ms):
        raise ValueError("offset_ms 는 유한한 숫자여야 합니다")
    return float(offset_ms)


def apply_offset(events, offset_ms, duration_s, name):
    """Return a new list with every keydown time shifted by +offset_ms.

    The input list is never modified. Shifted times must stay in
    [0, duration_s]; otherwise the whole run is rejected.
    """
    shift = validate_offset_ms(offset_ms) / 1000.0
    out = []
    for t in events:
        shifted = t + shift
        if not (0.0 <= shifted <= duration_s):
            raise ValueError(
                f"{name}: 시간 {t}s 에 오프셋 {offset_ms:+g} ms 를 적용한 {shifted:.6f}s 가 "
                f"[0, {duration_s:.6f}]s 범위를 벗어났습니다"
            )
        out.append(shifted)
    return out


def validate_calibrated(raw, duration_s, sample_rate):
    """Check the detect_calibrated contract; return a sorted list[float]."""
    try:
        values = list(raw)
    except TypeError as exc:
        raise ValueError("detect_calibrated 는 시간 목록을 반환해야 합니다") from exc
    times = _clean_times(values, f"detector {CALIBRATED}", duration_s, 1.0 / sample_rate)
    if any(b < a for a, b in zip(times, times[1:])):
        raise ValueError(f"detector {CALIBRATED}: 시간이 정렬되어 있지 않습니다")
    return times


def validate_detections(raw, duration_s, sample_rate):
    """Check the detect_all contract; return {name: list[float]}."""
    if not isinstance(raw, dict):
        raise ValueError("detect_all 은 dict 를 반환해야 합니다")
    if set(raw) != set(DETECTORS):
        raise ValueError(f"detect_all 키가 {sorted(DETECTORS)} 와 달라요: {sorted(raw)}")
    result = {}
    for name in sorted(raw):
        times = _clean_times(list(raw[name]), f"detector {name}", duration_s, 1.0 / sample_rate)
        if any(b < a for a, b in zip(times, times[1:])):
            raise ValueError(f"detector {name}: 시간이 정렬되어 있지 않습니다")
        result[name] = times
    return result


# --------------------------------------------------------------------------
# Matching / metrics
# --------------------------------------------------------------------------
def match_events(truth, pred, tolerance_s):
    """One-to-one matching within +-tolerance_s.

    Maximises the number of matches first, then minimises total absolute
    timing error. Returns (matches[(truth, pred, signed_error)], fp, fn).
    """
    truth = np.sort(np.asarray(truth, dtype=np.float64))
    pred = np.sort(np.asarray(pred, dtype=np.float64))
    eps = 1e-12
    lo = np.searchsorted(pred, truth - tolerance_s - eps, side="left")
    hi = np.searchsorted(pred, truth + tolerance_s + eps, side="right")
    matched_t, matched_p = [], []
    i = 0
    n = len(truth)
    while i < n:
        if hi[i] <= lo[i]:
            i += 1
            continue
        # Candidate graph in 1-D is contiguous: grow the connected component.
        j, p_hi = i, hi[i]
        while j + 1 < n and hi[j + 1] > lo[j + 1] and lo[j + 1] < p_hi:
            j += 1
            p_hi = max(p_hi, hi[j])
        p_lo = min(lo[i : j + 1])
        ts, ps = truth[i : j + 1], pred[p_lo:p_hi]
        err = np.abs(ps[None, :] - ts[:, None])
        valid = err <= tolerance_s + eps
        big = (len(ts) + 1) * (tolerance_s + 1.0)
        cost = np.where(valid, err - big, 0.0)
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols):
            if valid[r, c]:
                matched_t.append(i + r)
                matched_p.append(p_lo + c)
        i = j + 1
    matches = [
        (float(truth[a]), float(pred[b]), float(pred[b] - truth[a]))
        for a, b in zip(matched_t, matched_p)
    ]
    fp = np.delete(pred, matched_p).tolist() if len(pred) else []
    fn = np.delete(truth, matched_t).tolist() if len(truth) else []
    return matches, [float(x) for x in fp], [float(x) for x in fn]


def fp_rate_per_min(n_fp, duration_s):
    return float(n_fp) * 60.0 / duration_s


def _ratio(num, den):
    return None if den == 0 else num / den


def score(matches, fp, fn):
    tp = len(matches)
    precision = _ratio(tp, tp + len(fp))
    recall = _ratio(tp, tp + len(fn))
    f1 = _ratio(2 * tp, 2 * tp + len(fp) + len(fn))
    errors = [abs(m[2]) for m in matches]
    return {
        "tp": tp,
        "fp": len(fp),
        "fn": len(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "median_abs_error_ms": float(np.median(errors) * 1000.0) if errors else None,
    }


# --------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------
def default_detect_all(audio, sample_rate):
    from keyveil.detectors import detect_all  # lazy: provided by another worker

    return detect_all(audio, sample_rate)


def default_detect_calibrated(audio, sample_rate, calibration_audio, calibration_rate, calibration_events_s):
    from keyveil.calibrated import detect_calibrated  # lazy: provided by another worker

    return detect_calibrated(
        audio, sample_rate, calibration_audio, calibration_rate, calibration_events_s
    )


def same_audio(a, rate_a, b, rate_b):
    return rate_a == rate_b and a.shape == b.shape and bool(np.array_equal(a, b))


def encode_mono_pcm16(audio):
    mono = audio.astype(np.float64).mean(axis=1)
    pcm = np.round(np.clip(mono, -1.0, 1.0) * 32767.0).astype("<i2")
    return pcm


def pcm16_wav_bytes(pcm, sample_rate):
    data = pcm.astype("<i2").tobytes()
    header = (
        b"RIFF" + (36 + len(data)).to_bytes(4, "little") + b"WAVEfmt "
        + (16).to_bytes(4, "little") + (1).to_bytes(2, "little") + (1).to_bytes(2, "little")
        + int(sample_rate).to_bytes(4, "little") + int(sample_rate * 2).to_bytes(4, "little")
        + (2).to_bytes(2, "little") + (16).to_bytes(2, "little")
        + b"data" + len(data).to_bytes(4, "little")
    )
    assert len(header) == 44
    return header + data


def _load_labels(truth_path, duration, offset_ms, name):
    """-> (shifted sorted events, original sorted events, truth duration)."""
    original, truth_duration = load_truth(truth_path, duration)
    return apply_offset(original, offset_ms, duration, name), original, truth_duration


def run_benchmark(
    wav_path,
    truth_path=None,
    tolerance_ms=DEFAULT_TOLERANCE_MS,
    detect_fn=None,
    offset_ms=0.0,
    calibration_wav=None,
    calibration_truth=None,
    calibrated_fn=None,
):
    """Return (results dict, mono PCM16 samples).

    ``offset_ms`` is added to every labelled keydown time (input truth and
    calibration truth alike); the unshifted originals are kept in the results.
    ``calibration_wav``/``calibration_truth`` (a separate session, both or
    neither) enable the optional ``calibrated`` detector.
    """
    if not (isinstance(tolerance_ms, (int, float)) and math.isfinite(tolerance_ms) and tolerance_ms > 0):
        raise ValueError("tolerance_ms 는 0 보다 큰 유한한 값이어야 합니다")
    offset_ms = validate_offset_ms(offset_ms)
    if (calibration_wav is None) != (calibration_truth is None):
        raise ValueError("--calibration-wav 와 --calibration-truth 는 함께 지정해야 합니다")
    calibrating = calibration_wav is not None
    if offset_ms != 0 and truth_path is None and not calibrating:
        raise ValueError("--offset-ms 는 라벨(--truth 또는 --calibration-truth)이 있을 때만 사용할 수 있습니다")
    audio, rate = read_wav(wav_path)
    duration = audio.shape[0] / rate
    truth = original_truth = truth_duration = None
    if truth_path is not None:
        truth, original_truth, truth_duration = _load_labels(truth_path, duration, offset_ms, "events_s")

    cal = None
    if calibrating:
        cal_audio, cal_rate = read_wav(calibration_wav)
        if same_audio(audio, rate, cal_audio, cal_rate) or _same_file(wav_path, calibration_wav):
            raise ValueError("보정(calibration) 오디오는 평가 입력과 다른 세션이어야 합니다 (동일/복사본 거부)")
        cal_duration = cal_audio.shape[0] / cal_rate
        cal_events, cal_original, _ = _load_labels(
            calibration_truth, cal_duration, offset_ms, "calibration events_s"
        )
        cal = (cal_audio, cal_rate, cal_duration, cal_events, cal_original)

    detections = validate_detections((detect_fn or default_detect_all)(audio, rate), duration, rate)
    if cal is not None:
        raw = (calibrated_fn or default_detect_calibrated)(audio, rate, cal[0], cal[1], list(cal[3]))
        detections[CALIBRATED] = validate_calibrated(raw, duration, rate)

    tol = tolerance_ms / 1000.0
    detectors = {}
    for name in sorted(n for n in detections if n != CALIBRATED) + (
        [CALIBRATED] if CALIBRATED in detections else []
    ):
        events = detections[name]
        entry = {"n_events": len(events), "events_s": events}
        if truth is None:
            entry["metrics"] = None
        else:
            matches, fp, fn = match_events(truth, events, tol)
            entry["metrics"] = score(matches, fp, fn)
            entry["metrics"]["fp_per_min"] = fp_rate_per_min(len(fp), duration)
            entry["matches"] = [
                {"truth_s": t, "pred_s": p, "error_s": e} for t, p, e in matches
            ]
            entry["fp_s"] = fp
            entry["fn_s"] = fn
        detectors[name] = entry
    results = {
        "version": RESULTS_VERSION,
        "input": {
            "file": Path(wav_path).name,
            "sample_rate": rate,
            "channels": int(audio.shape[1]),
            "frames": int(audio.shape[0]),
            "duration_s": duration,
        },
        "tolerance_ms": float(tolerance_ms),
        "offset_ms": offset_ms,
        "truth": None
        if truth is None
        else {
            "duration_s": truth_duration,
            "n_events": len(truth),
            "events_s": truth,
            "original_events_s": original_truth,
            "speech_only": len(truth) == 0,
        },
        "calibration": None
        if cal is None
        else {
            "file": Path(calibration_wav).name,
            "sample_rate": cal[1],
            "channels": int(cal[0].shape[1]),
            "duration_s": cal[2],
            "n_events": len(cal[3]),
            "events_s": cal[3],
            "original_events_s": cal[4],
        },
        "detectors": detectors,
    }
    return results, encode_mono_pcm16(audio)


def _same_file(a, b):
    try:
        return Path(a).samefile(b)
    except OSError:
        return False


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def render_html(results, pcm):
    rate = results["input"]["sample_rate"]
    b64 = base64.b64encode(pcm16_wav_bytes(pcm, rate)).decode("ascii")
    payload = json.dumps(results, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c").replace("&", "\\u0026")
    return (
        HTML_TEMPLATE.replace("__DATA__", payload)
        .replace("__N_SAMPLES__", str(len(pcm)))
        .replace("__WAV_B64__", b64)
    )


def write_report(out_dir, results, pcm):
    """Create out_dir (must not exist) and write index.html + results.json."""
    out_dir = Path(out_dir)
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(f"출력 디렉터리가 이미 존재합니다 (덮어쓰기 금지): {out_dir}")
    html = render_html(results, pcm)
    out_dir.mkdir(parents=True, exist_ok=False)
    try:
        (out_dir / "results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (out_dir / "index.html").write_text(html, encoding="utf-8")
    except BaseException:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
    return out_dir


def build_parser():
    p = argparse.ArgumentParser(
        prog="python -m keyveil.benchmark",
        description="타건 '시점'(transient timing)만 평가하는 오프라인 벤치마크 (키/텍스트 정보 없음)",
    )
    p.add_argument("input", help="입력 WAV (PCM 또는 float)")
    p.add_argument("--truth", help="정답 capture.json (선택)")
    p.add_argument("--out", required=True, help="새로 만들 출력 디렉터리 (이미 있으면 실패)")
    p.add_argument("--tolerance-ms", type=float, default=DEFAULT_TOLERANCE_MS,
                   help="매칭 허용 오차 ±ms (기본 30)")
    p.add_argument("--offset-ms", type=float, default=0.0,
                   help="정답/보정 라벨의 keydown 시각에 더할 ms (기본 0, 원본 라벨은 보존)")
    p.add_argument("--calibration-wav", help="보정용 별도 세션 WAV (--calibration-truth 와 함께)")
    p.add_argument("--calibration-truth", help="보정 세션의 정답 capture.json")
    return p


def main(argv=None, detect_fn=None, calibrated_fn=None):
    args = build_parser().parse_args(argv)
    try:
        if Path(args.out).exists():
            raise FileExistsError(f"출력 디렉터리가 이미 존재합니다 (덮어쓰기 금지): {args.out}")
        results, pcm = run_benchmark(
            args.input, args.truth, args.tolerance_ms, detect_fn,
            offset_ms=args.offset_ms,
            calibration_wav=args.calibration_wav,
            calibration_truth=args.calibration_truth,
            calibrated_fn=calibrated_fn,
        )
        out = write_report(args.out, results, pcm)
    except (ValueError, OSError, ImportError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    print(f"완료: {out / 'index.html'}")
    print(f"      {out / 'results.json'}")
    return 0


# --------------------------------------------------------------------------
# Standalone HTML (no network, no external assets)
# --------------------------------------------------------------------------
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>KeyVeil Phase 0.1 · 타건 시점 벤치마크</title>
<style>
:root{--bg:#0e1117;--panel:#161b24;--panel2:#1c2330;--line:#2a3344;--fg:#e6eaf2;--mute:#8b96ab;
--tp:#3ddc97;--fp:#ff5d6c;--fn:#ffb547;--gt:#d7dce8;--acc:#6ea8ff;--play:#fff}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo","Malgun Gothic","Noto Sans KR",sans-serif}
main{max-width:1280px;margin:0 auto;padding:24px 20px 60px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:15px;margin:0 0 12px;color:var(--acc);letter-spacing:.2px}
.sub{color:var(--mute);margin-bottom:14px}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:18px}
.chip{background:var(--panel);border:1px solid var(--line);border-radius:999px;padding:3px 12px;color:var(--mute);font-size:12.5px}
.chip b{color:var(--fg);font-weight:600}
section{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:16px 18px;margin-bottom:18px}
.notice{background:#2a2412;border:1px solid #5a4a1c;color:#ffd98a;border-radius:10px;padding:8px 12px;margin-bottom:12px;font-size:13px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:8px 10px;text-align:right;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
th{color:var(--mute);font-weight:500;font-size:12.5px}
tr:last-child td{border-bottom:0}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:8px;vertical-align:baseline}
.best{color:var(--tp);font-weight:700}.na{color:var(--mute)}
.bar{display:inline-block;height:6px;border-radius:3px;background:var(--acc);vertical-align:middle;margin-left:8px;opacity:.8}
.toolbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:12px}
button,select{background:var(--panel2);color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:5px 12px;font:inherit;cursor:pointer}
button:hover{border-color:var(--acc)}
label.opt{color:var(--mute);display:inline-flex;gap:5px;align-items:center;cursor:pointer;font-size:13px}
.spacer{flex:1}.time{font-variant-numeric:tabular-nums;color:var(--mute);font-size:13px}
.row{display:grid;grid-template-columns:168px 1fr;align-items:stretch;border-top:1px solid var(--line)}
.row:first-child{border-top:0}
.lab{padding:4px 10px 4px 0;display:flex;flex-direction:column;justify-content:center;font-size:13px;min-width:0}
.lab label{display:flex;align-items:center;gap:7px;cursor:pointer;font-weight:600}
.lab small{color:var(--mute);margin-left:24px;font-weight:400}
.cv{position:relative;min-width:0}
canvas{display:block;width:100%}
#tip{position:fixed;pointer-events:none;background:#0a0d13;border:1px solid var(--line);border-radius:8px;padding:5px 9px;font-size:12px;display:none;z-index:9;white-space:nowrap}
.legend{display:flex;gap:16px;flex-wrap:wrap;color:var(--mute);font-size:12.5px;margin-top:12px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px}
audio{width:100%;margin-top:14px}
.help{color:var(--mute);font-size:12.5px;margin-top:8px}
</style>
</head>
<body>
<main>
<h1>KeyVeil Phase 0.1 · 타건 시점 벤치마크</h1>
<div class="sub">음향 transient 의 <b>발생 시각</b>만 평가합니다. 어떤 키인지, 어떤 텍스트인지는 다루지 않습니다.</div>
<div class="chips" id="chips"></div>

<section>
<h2>검출기 성능</h2>
<div id="notice"></div>
<table id="metrics"></table>
</section>

<section>
<h2>파형 · 이벤트 타임라인</h2>
<div class="toolbar">
  <button id="play">▶ 재생</button>
  <button id="zin">＋ 확대</button><button id="zout">－ 축소</button><button id="zall">전체 보기</button>
  <label class="opt">진폭 <select id="gain"><option value="1">×1</option><option value="2">×2</option><option value="4">×4</option><option value="8">×8</option><option value="16">×16</option><option value="32">×32</option></select></label>
  <label class="opt"><input type="checkbox" id="follow" checked> 재생 위치 따라가기</label>
  <span class="spacer"></span><span class="time" id="clock"></span>
</div>
<div class="row"><div class="lab"><span style="color:var(--mute)">전체 개요</span></div><div class="cv"><canvas id="mini" height="46"></canvas></div></div>
<div class="row"><div class="lab"><span style="color:var(--mute)">파형</span></div><div class="cv"><canvas id="wave" height="170"></canvas></div></div>
<div class="row"><div class="lab"></div><div class="cv"><canvas id="ruler" height="24"></canvas></div></div>
<div id="lanes"></div>
<div class="legend" id="legend"></div>
<div class="help">휠: 커서 기준 확대/축소 · 드래그: 이동 · 클릭: 해당 시점으로 재생 위치 이동 · 더블클릭: 전체 보기 · 스페이스: 재생/정지</div>
<audio id="audio" controls preload="auto"></audio>
</section>
</main>
<div id="tip"></div>
<script type="application/json" id="data">__DATA__</script>
<script type="text/plain" id="wavb64">__WAV_B64__</script>
<script>
"use strict";
(function(){
const D=JSON.parse(document.getElementById("data").textContent);
const N=__N_SAMPLES__, SR=D.input.sample_rate, DUR=N/SR;
const LABELED=!!D.truth;
const SPEECH=LABELED&&D.truth.n_events===0; // speech-only: no keyboard events, only FP count/rate are meaningful
const OFFSET=D.offset_ms||0;
const NAMES={baseline:"기준선 (baseline)",flux:"스펙트럼 플럭스 (flux)",adaptive:"적응형 (adaptive)",neural:"신경망 (neural)",calibrated:"보정형 (calibrated)"};
const ORDER=["baseline","flux","adaptive","neural","calibrated"].filter(k=>D.detectors[k]);
const COLORS={baseline:"#6ea8ff",flux:"#c792ea",adaptive:"#4dd0e1",neural:"#ff9f6e",calibrated:"#f2d36b"};
const $=id=>document.getElementById(id);
const C=getComputedStyle(document.documentElement);
const col=n=>C.getPropertyValue(n).trim();

/* ---------- audio ---------- */
const bin=atob($("wavb64").textContent.trim());
const bytes=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)bytes[i]=bin.charCodeAt(i);
const samples=new Int16Array(bytes.buffer,44,N);
const audio=$("audio");
audio.src=URL.createObjectURL(new Blob([bytes],{type:"audio/wav"}));

/* ---------- peak pyramid ---------- */
const levels=[{block:1,min:samples,max:samples}];
while(levels[levels.length-1].min.length>=512){
  const p=levels[levels.length-1],n=Math.ceil(p.min.length/16);
  const mn=new Int16Array(n),mx=new Int16Array(n);
  for(let i=0;i<n;i++){let a=32767,b=-32768;const e=Math.min(p.min.length,i*16+16);
    for(let j=i*16;j<e;j++){if(p.min[j]<a)a=p.min[j];if(p.max[j]>b)b=p.max[j];}
    mn[i]=a;mx[i]=b;}
  levels.push({block:p.block*16,min:mn,max:mx});
}
function peaks(t0,t1,W,out){ // out: Float32Array(2W) of min,max in [-1,1]
  const spp=(t1-t0)*SR/W;let L=levels[0];
  for(const l of levels){if(l.block<=spp)L=l;}
  for(let x=0;x<W;x++){
    const s0=Math.max(0,Math.floor((t0+(t1-t0)*x/W)*SR)),s1=Math.min(N,Math.max(s0+1,Math.ceil((t0+(t1-t0)*(x+1)/W)*SR)));
    const a=Math.floor(s0/L.block),b=Math.min(L.min.length,Math.ceil(s1/L.block));
    let mn=32767,mx=-32768;
    for(let i=a;i<b;i++){if(L.min[i]<mn)mn=L.min[i];if(L.max[i]>mx)mx=L.max[i];}
    if(mn>mx){mn=0;mx=0;}
    out[2*x]=mn/32768;out[2*x+1]=mx/32768;
  }
}

/* ---------- lanes data ---------- */
// item: {t, kind:'tp'|'fp'|'fn'|'ev'|'gt', other, err}
const lanes=[];
function sortItems(a){a.sort((x,y)=>x.t-y.t);return a;}
if(LABELED)lanes.push({key:"gt",name:"정답 (GT)",color:col("--gt"),n:D.truth.n_events,
  items:sortItems(D.truth.events_s.map(t=>({t,kind:"gt"})))});
for(const k of ORDER){
  const d=D.detectors[k];let items;
  if(LABELED){
    items=d.matches.map(m=>({t:m.pred_s,kind:"tp",other:m.truth_s,err:m.error_s}))
      .concat(d.fp_s.map(t=>({t,kind:"fp"})),d.fn_s.map(t=>({t,kind:"fn"})));
  }else items=d.events_s.map(t=>({t,kind:"ev"}));
  lanes.push({key:k,name:NAMES[k]||k,color:COLORS[k]||"#6ea8ff",n:d.n_events,items:sortItems(items)});
}
const gtItems=LABELED?lanes[0].items:[];

/* ---------- header / metrics ---------- */
const fmt=(v,d=3)=>v==null?'<span class="na">—</span>':v.toFixed(d);
const pct=v=>v==null?'<span class="na">—</span>':(v*100).toFixed(1)+"%";
const mmss=t=>{const m=Math.floor(t/60);return m+":"+(t-m*60).toFixed(3).padStart(6,"0");};
$("chips").innerHTML=[
 ["파일",D.input.file],["길이",DUR.toFixed(3)+" s"],["샘플레이트",SR+" Hz"],["원본 채널",D.input.channels+"ch (재생은 모노 PCM16)"],
 ["매칭 허용오차","±"+D.tolerance_ms+" ms"],["정답",LABELED?D.truth.n_events+"개 이벤트":"없음"],
 ["라벨 오프셋",(OFFSET>=0?"+":"")+OFFSET+" ms"+(LABELED||D.calibration?" (원본 라벨은 results.json 에 보존)":"")]
].concat(D.calibration?[["보정 세션",D.calibration.file+" · "+D.calibration.n_events+"개 이벤트"]]:[]).map(([a,b])=>`<span class="chip">${a} <b></b></span>`.replace("<b></b>","<b>"+String(b).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]))+"</b>")).join("");
if(SPEECH)$("notice").innerHTML='<div class="notice">정답 키 입력이 없는 음성(speech) 구간입니다. 오검출(FP) 개수와 분당 비율만 표시합니다.</div>';
else if(!LABELED)$("notice").innerHTML='<div class="notice">정답(truth)이 제공되지 않아 정밀도·재현율·F1·오차는 계산하지 않았습니다. 검출 개수만 표시합니다.</div>';
(function(){
  const best={};
  if(LABELED&&!SPEECH)for(const m of ["precision","recall","f1"]){let b=-1;for(const k of ORDER){const v=D.detectors[k].metrics[m];if(v!=null&&v>b)b=v;}best[m]=b;}
  let h="<tr><th>검출기</th><th>검출 수</th>"+(SPEECH?"<th>FP</th><th>FP 비율 (/분)</th>":LABELED?"<th>TP</th><th>FP</th><th>FN</th><th>정밀도</th><th>재현율</th><th>F1</th><th>중앙 절대 오차</th>":"")+"</tr>";
  for(const k of ORDER){
    const d=D.detectors[k],m=d.metrics;
    h+=`<tr><td><span class="dot" style="background:${COLORS[k]}"></span>${NAMES[k]||k}</td><td>${d.n_events}</td>`;
    if(SPEECH)h+=`<td>${m.fp}</td><td>${m.fp_per_min.toFixed(2)}</td>`;
    else if(LABELED){
      const cell=(name)=>{const v=m[name];const cls=v!=null&&v===best[name]&&v>0?' class="best"':"";
        return `<td${cls}>${pct(v)}${v!=null?`<span class="bar" style="width:${Math.round(v*50)}px"></span>`:""}</td>`;};
      h+=`<td>${m.tp}</td><td>${m.fp}</td><td>${m.fn}</td>${cell("precision")}${cell("recall")}${cell("f1")}<td>${m.median_abs_error_ms==null?'<span class="na">—</span>':m.median_abs_error_ms.toFixed(2)+" ms"}</td>`;
    }
    h+="</tr>";
  }
  $("metrics").innerHTML=h;
})();
$("legend").innerHTML=LABELED
 ?`<span><i style="background:var(--tp)"></i>TP (정답과 매칭)</span><span><i style="background:var(--fp)"></i>FP (오검출)</span><span><i style="background:var(--fn)"></i>FN (놓친 정답)</span><span><i style="background:var(--gt)"></i>정답(GT)</span>`
 :`<span><i style="background:var(--acc)"></i>검출 이벤트 (정답 없음)</span>`;

/* ---------- lane DOM ---------- */
const laneHost=$("lanes");
for(const L of lanes){
  const row=document.createElement("div");row.className="row";
  row.innerHTML=`<div class="lab"><label><input type="checkbox" checked><span class="dot" style="background:${L.color};margin:0"></span>${L.name}</label><small>${L.n}개</small></div><div class="cv"><canvas height="${L.key==="gt"?30:44}"></canvas></div>`;
  laneHost.appendChild(row);
  L.row=row;L.cv=row.querySelector("canvas");L.on=true;
  row.querySelector("input").addEventListener("change",e=>{L.on=e.target.checked;
    L.cv.parentElement.style.display=L.on?"":"none";row.querySelector(".lab").style.opacity=L.on?1:.45;draw();});
}

/* ---------- view state ---------- */
let v0=0,v1=DUR,playT=0,gain=1;
const MINSPAN=0.004;
const canv=[$("mini"),$("wave"),$("ruler")].concat(lanes.map(l=>l.cv));
let dpr=1,W=0;
function resize(){
  dpr=window.devicePixelRatio||1;W=Math.max(100,Math.floor($("wave").parentElement.clientWidth));
  for(const c of canv){const h=parseInt(c.getAttribute("height"));c.width=Math.floor(W*dpr);c.height=Math.floor(h*dpr);c.style.height=h+"px";}
  draw();
}
let pending=false;function draw(){if(pending)return;pending=true;requestAnimationFrame(()=>{pending=false;render();});}
function clampView(){
  let span=Math.min(Math.max(v1-v0,MINSPAN),DUR);
  if(v0<0)v0=0;if(v0+span>DUR)v0=DUR-span;if(v0<0)v0=0;v1=v0+span;
}
const tx=t=>(t-v0)/(v1-v0)*W;
const xt=x=>v0+x/W*(v1-v0);

function lowerBound(a,t){let lo=0,hi=a.length;while(hi>lo){const m=(lo+hi)>>1;if(a[m].t<t)lo=m+1;else hi=m;}return lo;}

function render(){
  const pk=new Float32Array(2*W);
  // minimap
  {const c=$("mini"),g=c.getContext("2d"),h=c.height/dpr;g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,W,h);
   peaks(0,DUR,W,pk);g.fillStyle="#3b4d6b";
   for(let x=0;x<W;x++){const a=h/2-pk[2*x+1]*h/2*Math.min(8,gain*2),b=h/2-pk[2*x]*h/2*Math.min(8,gain*2);g.fillRect(x,a,1,Math.max(1,b-a));}
   const x0=v0/DUR*W,x1=v1/DUR*W;g.fillStyle="rgba(110,168,255,.18)";g.fillRect(x0,0,Math.max(2,x1-x0),h);
   g.strokeStyle="#6ea8ff";g.strokeRect(x0+.5,.5,Math.max(2,x1-x0)-1,h-1);
   g.fillStyle="#fff";g.fillRect(playT/DUR*W,0,1.5,h);}
  // waveform
  {const c=$("wave"),g=c.getContext("2d"),h=c.height/dpr;g.setTransform(dpr,0,0,dpr,0,0);
   g.fillStyle="#0b0f16";g.fillRect(0,0,W,h);
   g.strokeStyle="#222b3a";g.beginPath();g.moveTo(0,h/2+.5);g.lineTo(W,h/2+.5);g.stroke();
   if(LABELED){g.strokeStyle="rgba(215,220,232,.28)";g.lineWidth=1;
     for(let i=lowerBound(gtItems,v0);i<gtItems.length&&gtItems[i].t<=v1;i++){const x=Math.round(tx(gtItems[i].t))+.5;g.beginPath();g.moveTo(x,0);g.lineTo(x,h);g.stroke();}}
   peaks(v0,v1,W,pk);const spp=(v1-v0)*SR/W;
   g.strokeStyle="#7fb0ff";g.fillStyle="#7fb0ff";
   if(spp<2){g.beginPath();const s0=Math.max(0,Math.floor(v0*SR)-1),s1=Math.min(N-1,Math.ceil(v1*SR)+1);
     for(let s=s0;s<=s1;s++){const x=tx(s/SR),y=h/2-Math.max(-1,Math.min(1,samples[s]/32768*gain))*h/2;s===s0?g.moveTo(x,y):g.lineTo(x,y);}g.stroke();}
   else for(let x=0;x<W;x++){const a=h/2-Math.min(1,pk[2*x+1]*gain)*h/2,b=h/2-Math.max(-1,pk[2*x]*gain)*h/2;g.fillRect(x,a,1,Math.max(1,b-a));}
   playhead(g,h);}
  // ruler
  {const c=$("ruler"),g=c.getContext("2d"),h=c.height/dpr;g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,W,h);
   const span=v1-v0,raw=span/(W/110),pw=Math.pow(10,Math.floor(Math.log10(raw))),st=[1,2,5,10].map(m=>m*pw).find(s=>s>=raw)||raw;
   g.fillStyle="#8b96ab";g.strokeStyle="#3a465c";g.font="11px -apple-system,sans-serif";g.textBaseline="top";
   for(let t=Math.ceil(v0/st)*st;t<=v1;t+=st){const x=Math.round(tx(t))+.5;g.beginPath();g.moveTo(x,0);g.lineTo(x,7);g.stroke();
     g.fillText(st<1?(st<.01?t.toFixed(4):t.toFixed(3))+"s":mmss(t),x+3,9);}
   playhead(g,h);}
  // lanes
  for(const L of lanes){if(!L.on)continue;const c=L.cv,g=c.getContext("2d"),h=c.height/dpr;g.setTransform(dpr,0,0,dpr,0,0);
   g.fillStyle="#0f141d";g.fillRect(0,0,W,h);
   for(let i=lowerBound(L.items,v0-0.001);i<L.items.length&&L.items[i].t<=v1+0.001;i++){
     const it=L.items[i],x=Math.round(tx(it.t))+.5;
     if(it.kind==="tp"){g.strokeStyle=col("--tp");g.lineWidth=2;g.beginPath();g.moveTo(x,3);g.lineTo(x,h-3);g.stroke();
       if(Math.abs(it.err)*W/(v1-v0)>2){g.lineWidth=1;g.strokeStyle="rgba(61,220,151,.45)";const xo=Math.round(tx(it.other))+.5;g.beginPath();g.moveTo(x,h/2);g.lineTo(xo,h/2);g.stroke();}}
     else if(it.kind==="fp"){g.strokeStyle=col("--fp");g.lineWidth=2;g.beginPath();g.moveTo(x,3);g.lineTo(x,h-3);g.stroke();
       g.fillStyle=col("--fp");g.fillRect(x-3,3,6,3);}
     else if(it.kind==="fn"){g.strokeStyle=col("--fn");g.lineWidth=1.5;g.setLineDash([3,3]);g.beginPath();g.moveTo(x,6);g.lineTo(x,h-6);g.stroke();g.setLineDash([]);
       g.beginPath();g.moveTo(x-3,h-6);g.lineTo(x+3,h-6);g.stroke();}
     else if(it.kind==="gt"){g.strokeStyle=col("--gt");g.lineWidth=2;g.beginPath();g.moveTo(x,4);g.lineTo(x,h-4);g.stroke();}
     else{g.strokeStyle=L.color;g.lineWidth=2;g.beginPath();g.moveTo(x,4);g.lineTo(x,h-4);g.stroke();}
   }
   g.lineWidth=1;playhead(g,h);}
  $("clock").textContent=`재생 ${mmss(playT)} · 보기 ${mmss(v0)} – ${mmss(v1)} (${((v1-v0)*1000).toFixed(v1-v0<1?1:0)} ms)`;
}
function playhead(g,h){if(playT<v0||playT>v1)return;const x=Math.round(tx(playT))+.5;g.strokeStyle=col("--play");g.lineWidth=1;g.beginPath();g.moveTo(x,0);g.lineTo(x,h);g.stroke();}

/* ---------- interaction ---------- */
function zoom(f,center){const c=center==null?(v0+v1)/2:center,span=(v1-v0)*f;const r=(c-v0)/(v1-v0);v0=c-span*r;v1=v0+span;clampView();draw();}
function seek(t){playT=Math.max(0,Math.min(DUR-1/SR,t));audio.currentTime=playT;draw();}
for(const c of canv.slice(1)){
  let drag=null;
  c.addEventListener("wheel",e=>{e.preventDefault();const r=c.getBoundingClientRect(),x=e.clientX-r.left;
    if(e.shiftKey||Math.abs(e.deltaX)>Math.abs(e.deltaY)){const d=(e.deltaX||e.deltaY)/W*(v1-v0);v0+=d;v1+=d;clampView();draw();}
    else zoom(Math.exp(e.deltaY*0.0015),xt(x));},{passive:false});
  c.addEventListener("mousedown",e=>{drag={x:e.clientX,v0,moved:false};});
  window.addEventListener("mousemove",e=>{if(!drag)return;const dx=e.clientX-drag.x;if(Math.abs(dx)>3)drag.moved=true;
    if(drag.moved&&drag.owner===c){const d=-dx/W*(v1-v0);v0=drag.v0+d;v1=v0+(v1-v0);clampView();draw();}});
  c.addEventListener("mousedown",e=>{drag.owner=c;});
  window.addEventListener("mouseup",e=>{if(!drag||drag.owner!==c){return;}const r=c.getBoundingClientRect();
    if(!drag.moved)seek(xt(e.clientX-r.left));drag=null;});
  c.addEventListener("dblclick",()=>{v0=0;v1=DUR;draw();});
  c.addEventListener("mousemove",e=>tip(e,c));c.addEventListener("mouseleave",()=>$("tip").style.display="none");
}
// minimap: click/drag moves the view window
{const c=$("mini");let on=false;const mv=e=>{const r=c.getBoundingClientRect(),t=(e.clientX-r.left)/W*DUR,s=v1-v0;v0=t-s/2;v1=v0+s;clampView();draw();};
 c.addEventListener("mousedown",e=>{on=true;mv(e);});window.addEventListener("mousemove",e=>{if(on)mv(e);});window.addEventListener("mouseup",()=>on=false);}
function tip(e,c){
  const T=$("tip"),r=c.getBoundingClientRect(),x=e.clientX-r.left,t=xt(x);let html=`<b>${t.toFixed(4)} s</b>`;
  const L=lanes.find(l=>l.cv===c);
  if(L){let best=null,bd=7;for(let i=Math.max(0,lowerBound(L.items,t-0.2));i<L.items.length&&L.items[i].t<t+0.2;i++){const d=Math.abs(tx(L.items[i].t)-x);if(d<bd){bd=d;best=L.items[i];}}
    if(best){const K={tp:"TP",fp:"FP",fn:"FN (놓친 정답)",gt:"정답",ev:"검출"}[best.kind];html+=`<br>${L.name} · ${K} @ ${best.t.toFixed(4)} s`;
      if(best.kind==="tp")html+=`<br>정답 ${best.other.toFixed(4)} s · 오차 ${(best.err*1000>=0?"+":"")}${(best.err*1000).toFixed(2)} ms`;}}
  T.innerHTML=html;T.style.display="block";T.style.left=Math.min(window.innerWidth-240,e.clientX+14)+"px";T.style.top=(e.clientY+14)+"px";
}
$("zin").onclick=()=>zoom(0.5);$("zout").onclick=()=>zoom(2);$("zall").onclick=()=>{v0=0;v1=DUR;draw();};
$("gain").onchange=e=>{gain=+e.target.value;draw();};
$("play").onclick=()=>audio.paused?audio.play():audio.pause();
audio.addEventListener("play",()=>{$("play").textContent="⏸ 정지";loop();});
audio.addEventListener("pause",()=>{$("play").textContent="▶ 재생";playT=audio.currentTime;draw();});
audio.addEventListener("seeked",()=>{playT=audio.currentTime;draw();});
audio.addEventListener("ended",()=>{$("play").textContent="▶ 재생";});
function loop(){if(audio.paused)return;playT=audio.currentTime;
  if($("follow").checked&&(playT>v1||playT<v0)){const s=v1-v0;v0=playT-s*0.1;v1=v0+s;clampView();}
  draw();requestAnimationFrame(loop);}
window.addEventListener("keydown",e=>{if(e.code==="Space"&&!/INPUT|SELECT|BUTTON/.test(document.activeElement.tagName)){e.preventDefault();$("play").click();}});
window.addEventListener("resize",resize);
resize();
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
