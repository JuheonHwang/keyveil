import base64
import json
import re
import subprocess
import sys
import wave

import pytest

from keyveil import blind

CODES = ("original", "g00", "g50", "g80", "g97", "g100")
STRENGTHS = dict(zip(CODES[1:], [0.0, 0.5, 0.8, 0.97, 1.0]))


def write_wav(path, marker=1, channels=1, count=4000):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((channels, 2, 8000, 0, "NONE", "not compressed"))
        wav.writeframes(bytes((marker, 0)) * count * channels)


@pytest.fixture
def sweep(tmp_path):
    sessions = []
    for scenario in "FEDCBA":
        sessions.append({
            "scenario": scenario,
            "duration_s": 0.5,
            "ignored": "</script><script>alert(1)</script>",
            "variants": {
                code: {
                    "strength": strength,
                    "highband_db": -strength,
                    "matched_db": None if scenario in "EF" else -2 * strength,
                    "missed_db": None,
                    "pattern_corr": 0.24,
                    "outside_delta_dbfs": None,
                }
                for code, strength in STRENGTHS.items()
            },
        })
        folder = tmp_path / scenario
        folder.mkdir()
        for marker, code in enumerate(CODES, start=1):
            write_wav(folder / f"{code}.wav", marker)
    (tmp_path / "summary.json").write_text(json.dumps({"sessions": sessions}), encoding="utf-8")
    return tmp_path


def test_cli_embeds_permuted_audio_and_matching_metrics(sweep):
    result = subprocess.run(
        [sys.executable, "-m", "keyveil.blind", str(sweep)],
        capture_output=True, text=True, check=True,
    )
    target = sweep / "index.html"
    assert result.stdout.strip() == str(target)
    html = target.read_text(encoding="utf-8")
    assert 'lang="ko"' in html
    assert "default-src 'none'" in html
    assert "alert(1)" not in html
    assert '<details id="reveal">' in html
    assert '<tbody id="metrics"></tbody>' in html
    data = json.loads(re.search(r'id="blind-data">(.*?)</script>', html)[1])
    expected = json.loads((sweep / "summary.json").read_text(encoding="utf-8"))
    rows = {row["scenario"]: row for row in expected["sessions"]}
    assert [row["scenario"] for row in data["sessions"]] == list("ABCDEF")
    audio = {
        (scenario, int(index)): base64.b64decode(payload, validate=True)
        for scenario, index, payload in re.findall(r'id="([A-F])-([0-5])">([\w+/=]+)</script>', html)
    }
    assert len(audio) == 36
    for session in data["sessions"]:
        scenario = session["scenario"]
        assert session["duration_s"] == rows[scenario]["duration_s"]
        assert sorted(item["code"] for item in session["variants"]) == sorted(STRENGTHS)
        assert audio[scenario, 0] == (sweep / scenario / "original.wav").read_bytes()
        for index, item in enumerate(session["variants"], start=1):
            code = item.pop("code")
            assert item == rows[scenario]["variants"][code]
            assert audio[scenario, index] == (sweep / scenario / f"{code}.wav").read_bytes()


@pytest.mark.parametrize("channels,count", [(2, 4000), (1, 3999), (1, 0)])
def test_invalid_audio_preserves_previous_report(sweep, channels, count):
    target = blind.generate(sweep)
    content = target.read_bytes()
    write_wav(sweep / "F" / "g100.wav", channels=channels, count=count)
    with pytest.raises(ValueError, match="F/g100.wav"):
        blind.generate(sweep)
    assert target.read_bytes() == content
    assert {path.name for path in sweep.iterdir()} == set("ABCDEF") | {"summary.json", "index.html"}


@pytest.mark.parametrize("field,value", [("strength", 0.5), ("highband_db", "bad"), ("matched_db", float("nan"))])
def test_invalid_summary_is_rejected(sweep, field, value):
    path = sweep / "summary.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["sessions"][0]["variants"]["g100"][field] = value
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="summary.json"):
        blind.generate(sweep)
    assert not (sweep / "index.html").exists()


@pytest.fixture
def legacy_report(sweep):
    generated = blind.generate(sweep).read_bytes()
    embedded = generated[len(blind.HEAD.encode()):-len(blind.PLAYER.encode())]
    # Noncanonical JSON spacing makes accidental reserialization observable.
    embedded = embedded.replace(b'id="blind-data">{', b'id="blind-data">{  ', 1)
    source = sweep / "old.html"
    source.write_bytes(blind._LEGACY_HEAD.encode() + embedded + blind._LEGACY_PLAYER.encode())
    return source, embedded


def test_upgrade_cli_preserves_embedded_bytes(legacy_report):
    source, embedded = legacy_report
    original = source.read_bytes()
    target = source.with_name("new.html")
    result = subprocess.run(
        [sys.executable, "-m", "keyveil.blind", "--upgrade", str(source), str(target)],
        capture_output=True, text=True, check=True,
    )
    assert result.stdout.strip() == str(target)
    assert source.read_bytes() == original
    assert target.read_bytes() == blind.HEAD.encode() + embedded + blind.PLAYER.encode()
    assert 'id="copy-ratings">평가 복사</button>' in target.read_text(encoding="utf-8")
    second = blind.upgrade(target, source.with_name("second.html"))
    assert second.read_bytes() == target.read_bytes()


@pytest.mark.parametrize("same_file", [False, True])
def test_upgrade_refuses_to_overwrite(legacy_report, same_file):
    source, _ = legacy_report
    target = source if same_file else source.with_name("existing.html")
    if not same_file:
        target.write_bytes(b"existing output")
    original = target.read_bytes()
    existing_files = set(source.parent.iterdir())
    with pytest.raises(FileExistsError):
        blind.upgrade(source, target)
    assert target.read_bytes() == original
    assert set(source.parent.iterdir()) == existing_files


@pytest.mark.parametrize("marker, replacement", [
    (b"<!doctype html>", b""),
    (b'id="A-0"', b'id="A-1"'),
    (b'id="blind-data">{', b'id="blind-data"><script>{'),
    (b"requestAnimationFrame(tick);", b""),
])
def test_upgrade_rejects_unrecognized_html(legacy_report, marker, replacement):
    source, _ = legacy_report
    source.write_bytes(source.read_bytes().replace(marker, replacement, 1))
    target = source.with_name("new.html")
    with pytest.raises(ValueError):
        blind.upgrade(source, target)
    assert not target.exists()
