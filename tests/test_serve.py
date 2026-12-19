import base64
import concurrent.futures
import http.client
import io
import json
import os
import re
import struct
import sys
import threading
import types
import wave
from contextlib import closing
from unittest.mock import MagicMock

import pytest

from keyveil import serve

ORIGIN = "https://example.com:8766"
HOST = "example.com:8766"
HEADERS = {"Origin": ORIGIN, "Host": HOST, "Content-Type": "application/json", "X-KeyVeil": "1"}
REPORT_LOGIN = "listener@example.com"
LOGIN_HEADER = "Tailscale-User-Login"
REPORT_HTML = b"<!doctype html><style>body{color:red}</style><script>document.title='Report'</script>"
BLIND_REPORT_HTML = REPORT_HTML.replace(b"'Report'", b"'Blind report'")
AUDIT_REPORT_HTML = REPORT_HTML.replace(b"'Report'", b"'Audio quality audit'")
REPORT_ROUTES = [
    pytest.param("report", "/report", "report", REPORT_HTML, id="report"),
    pytest.param("blind", "/blind", "blind_report", BLIND_REPORT_HTML, id="blind"),
    pytest.param("audit", "/audit", "audit_report", AUDIT_REPORT_HTML, id="audit"),
]


def make_wav(frames=800, rate=8_000, channels=1, width=2):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((channels, width, rate, 0, "NONE", "not compressed"))
        wav.writeframes(b'\x01' + bytes(frames * channels * width - 1))
    return buffer.getvalue()


def payload(wav=None, **truth):
    if wav is None:
        wav = make_wav()
    return {
        "wav_base64": base64.b64encode(wav).decode("ascii"),
        "truth": {"version": 1, "duration_s": 0.1, "events_s": [0, 0.025, 0.025], **truth},
    }


@pytest.fixture
def server(tmp_path, request):
    options = {}
    mode = getattr(request, "param", None)
    for case in REPORT_ROUTES:
        name, _, attribute, html = case.values
        if mode in (name, "all"):
            report = tmp_path.resolve() / f"{name}-fixture.html"
            report.write_bytes(html)
            options[attribute] = report
            options["report_user"] = REPORT_LOGIN
    with serve.CaptureServer(0, [ORIGIN, "https://second.example"], tmp_path / "inbox", **options) as server:
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            assert server.server_address[0] == "127.0.0.1"
            yield server
        finally:
            server.shutdown()
            worker.join()


def request(server, method="POST", path="/api/captures", data=None, headers=None):
    if isinstance(data, dict):
        data = json.dumps(data).encode("utf-8")
    connection = http.client.HTTPConnection(*server.server_address, timeout=3)
    try:
        connection.request(method, path, body=data, headers=HEADERS if headers is None else headers)
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def test_recorder_assets_and_response_policy(server):
    status, headers, body = request(server, "GET", "/", headers={})
    assert status == 200
    original = (serve.RECORDER / "index.html").read_text(encoding="utf-8")
    assert original.count(serve.MARKER) == 1
    assert body == original.replace(serve.MARKER, serve.META).encode("utf-8")
    assert "connect-src 'none'" not in body.decode()
    assert "connect-src 'self'" in headers["Content-Security-Policy"]
    assert "media-src blob:" in headers["Content-Security-Policy"]
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
    assert headers["X-Frame-Options"] == "DENY"
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Cache-Control"] == "no-store"
    assert "Access-Control-Allow-Origin" not in headers
    for asset in ("recorder.mjs", "format.mjs", "capture-worklet.mjs", "style.css"):
        status, _, body = request(server, "GET", "/" + asset)
        assert status == 200
        assert body == (serve.RECORDER / asset).read_bytes()
    for path in ("/recorder/", "/index.html", "/README.md", "/../pyproject.toml", "/%2e%2e/pyproject.toml"):
        assert request(server, "GET", path)[0] == 404
    status, headers, _ = request(server, "OPTIONS")
    assert status >= 400
    assert not any(name.lower().startswith("access-control-") for name in headers)


def test_report_disabled_by_default(server):
    headers = {LOGIN_HEADER: REPORT_LOGIN}
    for route in ("/report", "/blind", "/audit"):
        assert request(server, "GET", route, headers=headers)[0] == 404
        assert request(server, "HEAD", route, headers=headers)[0] == 404
        assert f'href="{route}"'.encode() not in request(server, "GET", "/", headers=headers)[2]


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--report", "fixture.html"], "--report and --report-user must be provided together"),
        (["--report-user", REPORT_LOGIN], "--report and --report-user must be provided together"),
        (["--blind-report", "fixture.html"], "--blind-report and --report-user must be provided together"),
        (["--audit-report", "fixture.html"], "--audit-report and --report-user must be provided together"),
        (["--blind-report", "fixture.html", "--report-user", ""], "--report-user must be a single nonempty login"),
    ],
)
def test_report_flags_required_together(flags, message, capsys):
    with pytest.raises(SystemExit) as error:
        serve.main(["--origin", ORIGIN, *flags])
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_cli_passes_all_report_paths(tmp_path, monkeypatch):
    capture_server = MagicMock()
    monkeypatch.setattr(serve, "CaptureServer", capture_server)
    report, blind_report, audit_report, output = (
        tmp_path / name for name in ("report.html", "blind.html", "audit.html", "inbox")
    )
    serve.main([
        "--origin", ORIGIN, "--output", str(output), "--report", str(report),
        "--blind-report", str(blind_report), "--audit-report", str(audit_report),
        "--report-user", REPORT_LOGIN,
    ])
    capture_server.assert_called_once_with(
        8766, [ORIGIN], output, report=report, blind_report=blind_report,
        audit_report=audit_report, report_user=REPORT_LOGIN,
    )


@pytest.mark.parametrize("server,route,attribute,html", REPORT_ROUTES, indirect=["server"])
def test_report_identity_and_response_policy(server, route, attribute, html):
    link = f'href="{route}"'.encode()
    for headers in ({}, {LOGIN_HEADER: "other@example.com"}, {LOGIN_HEADER: f"{REPORT_LOGIN}, {REPORT_LOGIN}"}):
        assert request(server, "GET", route, headers=headers)[0] == 404
        assert request(server, "HEAD", route, headers=headers)[0] == 404
        assert link not in request(server, "GET", "/", headers=headers)[2]
    headers = {LOGIN_HEADER.lower(): REPORT_LOGIN.upper()}
    root_status, root_headers, root_body = request(server, "GET", "/", headers=headers)
    assert root_status == 200
    assert link in root_body.split(b"<header>", 1)[1].split(b"</header>", 1)[0]
    for other in {"/report", "/blind", "/audit"} - {route}:
        assert f'href="{other}"'.encode() not in root_body
        assert request(server, "GET", other, headers=headers)[0] == 404
    assert REPORT_LOGIN.encode() not in root_body
    assert getattr(server, attribute).name.encode() not in root_body
    assert root_headers["Content-Security-Policy"] == serve.CSP

    status, report_headers, body = request(server, "GET", route, headers=headers)
    assert (status, body) == (200, html)
    assert report_headers["Content-Type"] == "text/html; charset=utf-8"
    assert report_headers["Content-Length"] == str(len(html))
    assert report_headers["Cache-Control"] == "no-store"
    assert report_headers["Referrer-Policy"] == "no-referrer"
    assert report_headers["X-Frame-Options"] == "DENY"
    assert report_headers["X-Content-Type-Options"] == "nosniff"
    assert report_headers["Permissions-Policy"] == "microphone=(), camera=()"
    assert set(report_headers["Content-Security-Policy"].split("; ")) == {
        "default-src 'none'", "script-src 'unsafe-inline'", "style-src 'unsafe-inline'",
        "base-uri 'none'", "form-action 'none'", "frame-ancestors 'none'",
    }
    status, head_headers, body = request(server, "HEAD", route, headers=headers)
    assert (status, body) == (200, b"")
    assert {k: v for k, v in head_headers.items() if k != "Date"} == {
        k: v for k, v in report_headers.items() if k != "Date"
    }


@pytest.mark.parametrize(
    ("server", "route"), [("report", "/report"), ("blind", "/blind"), ("audit", "/audit")],
    indirect=["server"],
)
def test_report_duplicate_header_rejected(server, route):
    with closing(http.client.HTTPConnection(*server.server_address, timeout=3)) as connection:
        connection.putrequest("GET", route)
        connection.putheader(LOGIN_HEADER, REPORT_LOGIN)
        connection.putheader(LOGIN_HEADER.lower(), REPORT_LOGIN)
        connection.endheaders()
        assert connection.getresponse().status == 404


@pytest.mark.parametrize("server,route,attribute,html", REPORT_ROUTES, indirect=["server"])
def test_report_rejects_other_targets_and_nonregular_files(server, route, attribute, html):
    report = getattr(server, attribute)
    headers = {LOGIN_HEADER: REPORT_LOGIN}
    encoded_route = f"/%{ord(route[1]):02x}{route[2:]}"
    for path in (route + "/", route + "?x=1", "/" + route, encoded_route, "/.." + route,
                 f"{route}/../{report.name}", f"{route}/%2e%2e/{report.name}", f"/{report.name}"):
        assert request(server, "GET", path, headers=headers)[0] == 404
    assert request(server, "POST", route, headers=headers)[0] == 404

    report.unlink()
    assert request(server, "GET", route, headers=headers)[0] == 404
    report.mkdir()
    assert request(server, "GET", route, headers=headers)[0] == 404
    report.rmdir()
    os.mkfifo(report)
    assert request(server, "GET", route, headers=headers)[0] == 404
    report.unlink()
    other = report.with_name("other.html")
    other.write_bytes(html)
    report.symlink_to(other)
    assert request(server, "GET", route, headers=headers)[0] == 404
    alias = report.with_name("alias")
    alias.symlink_to(report.parent, target_is_directory=True)
    setattr(server, attribute, alias / other.name)
    assert request(server, "GET", route, headers=headers)[0] == 404


@pytest.mark.parametrize("server", ["all"], indirect=True)
def test_reports_can_be_enabled_together(server):
    headers = {LOGIN_HEADER: REPORT_LOGIN}
    body = request(server, "GET", "/", headers=headers)[2]
    assert serve.REPORT_LINK in body
    assert serve.BLIND_REPORT_LINK in body
    assert serve.AUDIT_REPORT_LINK in body
    assert request(server, "GET", "/report", headers=headers)[2] == REPORT_HTML
    assert request(server, "GET", "/blind", headers=headers)[2] == BLIND_REPORT_HTML
    assert request(server, "GET", "/audit", headers=headers)[2] == AUDIT_REPORT_HTML


@pytest.mark.parametrize("server", ["report"], indirect=True)
def test_report_streams_large_html(server):
    block = b"x" * (1024 * 1024)
    with server.report.open("wb") as report:
        report.write(REPORT_HTML + b"<!--")
        for _ in range(51):
            report.write(block)
        report.write(b"-->")
    with closing(http.client.HTTPConnection(*server.server_address, timeout=3)) as connection:
        connection.request("GET", "/report", headers={LOGIN_HEADER: REPORT_LOGIN})
        with connection.getresponse() as response, server.report.open("rb") as expected:
            assert response.status == 200
            assert int(response.getheader("Content-Length")) == server.report.stat().st_size
            while chunk := expected.read(len(block)):
                assert response.read(len(chunk)) == chunk
            assert response.read(1) == b""


def test_complete_private_capture_and_no_readback(server, capsys):
    wav = make_wav()
    data = payload(wav)
    status, headers, body = request(
        server, data=data, headers={**HEADERS, "Origin": "https://second.example", "Host": "second.example"}
    )
    assert status == 201
    assert headers["Content-Type"] == "application/json; charset=utf-8"
    assert "Access-Control-Allow-Origin" not in headers
    result = json.loads(body)
    assert result.keys() == {"id"}
    capture_id = result["id"]
    assert re.fullmatch(r"[0-9a-f]{32}", capture_id)
    session = server.output / capture_id
    assert list(server.output.iterdir()) == [session]
    assert session.stat().st_mode & 0o777 == 0o700
    assert sorted(path.name for path in session.iterdir()) == ["capture.json", "capture.wav"]
    assert (session / "capture.wav").read_bytes() == wav
    assert json.loads((session / "capture.json").read_bytes()) == data["truth"]
    for item in session.iterdir():
        assert item.stat().st_mode & 0o777 == 0o600
        assert request(server, "GET", f"/{capture_id}/{item.name}")[0] == 404
        assert request(server, "GET", f"/local-data/inbox/{capture_id}/{item.name}")[0] == 404
    assert request(server, "GET")[0] == 404
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "truth",
    [
        {"scenario": "A"},
        {"releases_s": []},
        {"releases_s": None, "scenario": "A"},
        {"releases_s": [], "scenario": "AB"},
        {"releases_s": [], "scenario": "a"},
        {"releases_s": [], "scenario": ["A"]},
        {"releases_s": [], "scenario": "J"},
        {"releases_s": [], "scenario": "A", "keys": []},
        {"releases_s": [], "scenario": "A", "source": "external"},
        {"releases_s": [True], "scenario": "B"},
        {"releases_s": [float("nan")], "scenario": "B"},
        {"releases_s": [-0.01], "scenario": "C"},
        {"releases_s": [0.1], "scenario": "D"},
        {"releases_s": [0.05, 0.04], "scenario": "E"},
        {"releases_s": [0] * (serve.MAX_EVENTS + 1), "scenario": "F"},
        {"releases_s": [0.0123456789012345] * serve.MAX_EVENTS,
         "events_s": [0.0123456789012345] * serve.MAX_EVENTS, "scenario": "B"},
    ],
)
def test_rejects_invalid_session_truth(server, truth):
    assert request(server, data=payload(**truth))[0] == 400
    assert not list(server.output.iterdir())


@pytest.mark.parametrize("scenario", list("ABCDEFGHI"))
def test_upload_stores_and_analyzes_each_scenario(server, scenario):
    data = payload(releases_s=[0.035], scenario=scenario)
    status, _, body = request(server, data=data)
    assert status == 201
    result = json.loads(body)
    capture = server.output / result["id"]
    assert json.loads((capture / "capture.json").read_bytes()) == data["truth"]
    metrics = result["analysis"]["detectors"]["baseline"]["metrics"]
    assert metrics["tp"] + metrics["fn"] == len(data["truth"]["events_s"])
    assert json.loads((capture / "analysis.json").read_bytes()) == result["analysis"]


@pytest.mark.parametrize("failure", [None, "benchmark", "serialization", "publish"])
def test_session_analysis_runs_after_storage(server, monkeypatch, failure):
    data = payload(events_s=[], releases_s=[0.035, 0.035], scenario="F")
    entry = {
        "metrics": {"precision": 0.0, "recall": None, "f1": None,
                    "median_abs_error_ms": None, "tp": 0, "fp": 1, "fn": 0},
        "fp_s": [0.035], "fn_s": [], "release_s": [0.035],
    }
    analysis = {
        "offset_ms": 0, "offset_reliable": False,
        "detectors": dict.fromkeys(("baseline", "flux", "adaptive", "neural"), entry),
    }
    calls = []

    def analyze(wav, truth):
        calls.append((wav, truth, threading.current_thread(),
                      wav.is_file(), json.loads(truth.read_bytes())))
        if failure == "benchmark":
            raise RuntimeError("synthetic benchmark failure")
        if failure == "serialization":
            return {"offset_ms": float("nan")}
        return analysis

    monkeypatch.setitem(sys.modules, "keyveil.session", types.SimpleNamespace(analyze_session=analyze))
    if failure == "publish":
        def fail_replace(self, target):
            raise PermissionError("synthetic analysis write failure")

        monkeypatch.setattr(type(server.output), "replace", fail_replace)

    assert set(json.loads(request(server, data=payload())[2])) == {"id"}
    assert calls == []
    status, _, body = request(server, data=data)
    assert status == 201
    result = json.loads(body)
    capture = server.output / result["id"]
    assert len(calls) == 1
    wav, truth, worker, wav_exists, stored_truth = calls[0]
    assert (wav, truth) == (capture / "capture.wav", capture / "capture.json")
    assert worker is not threading.current_thread()
    assert wav_exists and stored_truth == data["truth"]
    assert len(list(server.output.iterdir())) == 2

    report = capture / "analysis.json"
    if failure:
        assert result == {"id": capture.name, "analysis": None}
        assert set(capture.iterdir()) == {wav, truth}
    else:
        assert result == {"id": capture.name, "analysis": analysis}
        assert json.loads(report.read_bytes()) == analysis
        assert report.stat().st_mode & 0o777 == 0o600
    for method in ("GET", "HEAD"):
        assert request(server, method, f"/api/captures/{capture.name}/analysis.json")[0] == 404
        assert request(server, method, f"/{capture.name}/analysis.json")[0] == 404


def test_analysis_concurrency_is_bounded(server, monkeypatch):
    first_entered = threading.Event()
    second_entered = threading.Event()
    second_stored = threading.Event()
    finish_first = threading.Event()
    store = serve._store

    def store_capture(*args):
        capture_id = store(*args)
        if first_entered.is_set():
            second_stored.set()
        return capture_id

    def analyze(wav, truth):
        if json.loads(truth.read_bytes())["scenario"] == "A":
            first_entered.set()
            assert finish_first.wait(2)
        else:
            second_entered.set()
        return {"offset_ms": 0}

    monkeypatch.setattr(serve, "_store", store_capture)
    monkeypatch.setitem(sys.modules, "keyveil.session", types.SimpleNamespace(analyze_session=analyze))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(request, server, data=payload(releases_s=[], scenario="A"))
        try:
            assert first_entered.wait(2)
            second = pool.submit(request, server, data=payload(releases_s=[], scenario="B"))
            assert second_stored.wait(2)
            assert not second_entered.wait(0.05)
        finally:
            finish_first.set()
        for upload in (first, second):
            status, _, body = upload.result()
            assert status == 201
            assert json.loads(body)["analysis"] == {"offset_ms": 0}


def test_silent_wav_rejected_without_storage(server):
    wav = make_wav()[:serve.WAV_HEADER.size] + bytes(1600)
    status, _, body = request(server, data=payload(wav))
    assert status == 422
    assert "zero PCM samples" in json.loads(body)["error"]
    assert not list(server.output.iterdir())


def test_low_nonzero_pcm_accepted(server):
    wav = make_wav()[:serve.WAV_HEADER.size] + bytes(1598) + b'\x01\x00'
    assert request(server, data=payload(wav))[0] == 201


@pytest.mark.parametrize(
    ("changes", "status"),
    [
        ({"Origin": None}, 403),
        ({"Origin": "null"}, 403),
        ({"Origin": "http://example.com:8766"}, 403),
        ({"Origin": "https://other.example:8766"}, 403),
        ({"Origin": ORIGIN + "/"}, 403),
        ({"Host": None, "X-Forwarded-Host": HOST}, 403),
        ({"Host": "example.com"}, 403),
        ({"Host": "second.example"}, 403),
        ({"Host": "127.0.0.1:8766", "Forwarded": f"host={HOST}"}, 403),
        ({"X-KeyVeil": None}, 403),
        ({"X-KeyVeil": "2"}, 403),
        ({"Content-Type": "text/plain"}, 415),
        ({"Content-Length": "-1"}, 400),
        ({"Content-Length": str(serve.MAX_REQUEST_BYTES + 1)}, 413),
        ({"Transfer-Encoding": "chunked"}, 400),
    ],
)
def test_rejected_request_headers(server, changes, status):
    headers = {key: value for key, value in (HEADERS | changes).items() if value is not None}
    assert request(server, data=payload(), headers=headers)[0] == status
    assert not list(server.output.iterdir())


@pytest.mark.parametrize("header", ["Host", "Origin", "X-KeyVeil", "Content-Length"])
def test_rejected_duplicate_headers(server, header):
    connection = http.client.HTTPConnection(*server.server_address, timeout=3)
    try:
        connection.putrequest("POST", "/api/captures", skip_host=True)
        headers = HEADERS | {"Content-Length": "0"}
        for name, value in headers.items():
            connection.putheader(name, value)
        connection.putheader(header, headers[header])
        connection.endheaders()
        response = connection.getresponse()
        assert response.status == (400 if header == "Content-Length" else 403)
    finally:
        connection.close()


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"{",
        b"\xff",
        b"[]",
        b'{"truth":{},"truth":{},"wav_base64":""}',
        {"truth": {"version": 1, "duration_s": 0.1, "events_s": []}},
        {**payload(), "extra": True},
        {**payload(), "wav_base64": "invalid*"},
        payload(b"RIFF"),
        payload(make_wav()[:-1]),
        payload(make_wav() + b"trailing"),
        payload(make_wav(channels=2)),
        payload(make_wav(width=1)),
        payload(make_wav(rate=serve.MAX_RATE + 1)),
        payload(make_wav(frames=30 * 8000 + 1), duration_s=30),
        payload(version=True),
        payload(version=1.0),
        payload(duration_s=0.05),
        payload(duration_s=float("inf")),
        payload(events_s=[float("nan")]),
        payload(events_s=[True]),
        payload(events_s=[-0.001]),
        payload(events_s=[0.1]),
        payload(events_s=[0.05, 0.01]),
        payload(events_s=[0] * (serve.MAX_EVENTS + 1)),
        payload(source="external"),
    ],
    ids=[
        "empty", "bad-json", "bad-utf8", "array", "duplicate-key", "timing-only", "extra-field",
        "bad-base64", "bad-wav", "truncated-wav", "trailing-data", "stereo", "pcm8",
        "sample-rate", "over-30-seconds", "boolean-version", "float-version", "duration-mismatch",
        "infinite-duration", "nan-event", "boolean-event", "negative-event", "event-at-end",
        "unsorted-events", "too-many-events", "extra-truth-field",
    ],
)
def test_invalid_captures_leave_inbox_empty(server, data):
    assert request(server, data=data)[0] == 400
    assert not list(server.output.iterdir())


@pytest.mark.parametrize(("offset", "value"), [(4, 0), (16, 18), (20, 3), (28, 0), (32, 4), (40, 0)])
def test_corrupt_wav_header(server, offset, value):
    wav = bytearray(make_wav())
    struct.pack_into("<H", wav, offset, value)
    assert request(server, data=payload(wav))[0] == 400


def test_max_duration_and_size(server):
    wav = make_wav(frames=30 * serve.MAX_RATE, rate=serve.MAX_RATE)
    assert len(wav) == serve.MAX_WAV_BYTES
    assert request(server, data=payload(wav, duration_s=30, events_s=[]))[0] == 201


def test_parallel_uploads_publish_distinct_pairs(server):
    def upload(_):
        status, _, body = request(server, data=payload())
        assert status == 201
        return json.loads(body)["id"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        ids = set(pool.map(upload, range(4)))
    assert len(ids) == 4
    assert {entry.name for entry in server.output.iterdir()} == ids
    for capture_id in ids:
        assert {entry.name for entry in (server.output / capture_id).iterdir()} == {"capture.wav", "capture.json"}


def test_failed_publish_removes_staging_directory(server, monkeypatch):
    def fail(self, target):
        raise PermissionError("synthetic disk failure")

    monkeypatch.setattr(type(server.output), "rename", fail)
    assert request(server, data=payload())[0] == 500
    assert not list(server.output.iterdir())
