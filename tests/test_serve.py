import base64
import concurrent.futures
import http.client
import io
import json
import re
import struct
import threading
import wave

import pytest

from keyveil import serve

ORIGIN = "https://example.com:8766"
HOST = "example.com:8766"
HEADERS = {"Origin": ORIGIN, "Host": HOST, "Content-Type": "application/json", "X-KeyVeil": "1"}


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
def server(tmp_path):
    output = tmp_path / "inbox"
    with serve.CaptureServer(0, [ORIGIN, "https://second.example"], output) as server:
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


def test_complete_private_capture_and_no_readback(server, capsys):
    wav = make_wav()
    data = payload(wav)
    status, headers, body = request(
        server, data=data, headers={**HEADERS, "Origin": "https://second.example", "Host": "second.example"}
    )
    assert status == 201
    assert headers["Content-Type"] == "application/json; charset=utf-8"
    assert "Access-Control-Allow-Origin" not in headers
    capture_id = json.loads(body)["id"]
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
