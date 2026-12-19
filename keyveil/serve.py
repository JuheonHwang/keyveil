"""Loopback HTTP server for the KeyVeil timing recorder."""

import argparse
import base64
import errno
import json
import math
import os
import re
import shutil
import struct
import tempfile
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

RECORDER = Path(__file__).resolve().parent.parent / "recorder"
MAX_SECONDS = 30
MAX_RATE = 192_000
MAX_WAV_BYTES = 44 + MAX_SECONDS * MAX_RATE * 2
MAX_BASE64_BYTES = 4 * ((MAX_WAV_BYTES + 2) // 3)
MAX_TRUTH_BYTES = 256 * 1024
MAX_REQUEST_BYTES = MAX_BASE64_BYTES + MAX_TRUTH_BYTES
MAX_EVENTS = 10_000

WAV_HEADER = struct.Struct("<4sI4s4sIHHIIHH4sI")
CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src data:; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
MARKER = "<!--KEYVEIL_SERVER-->"
META = '<meta name="keyveil-server" content="enabled">'
FINISH_CALL = "  offerDownloads(capture.truth, message ?? '녹음 완료', capture.wav);"
UPLOAD_SCRIPT = """
async function uploadCapture({ wav, truth }) {
  if (!document.querySelector('meta[name="keyveil-server"][content="enabled"]')) return;
  const download = elements.wav.href;
  let status = '서버 저장 실패 · 다운로드로 보관할 수 있습니다.';
  try {
    const bytes = new Uint8Array(wav);
    const chunks = [];
    for (let offset = 0; offset < bytes.length; offset += 32768) {
      chunks.push(String.fromCharCode(...bytes.subarray(offset, offset + 32768)));
    }
    const response = await fetch('/api/captures', {
      method: 'POST',
      mode: 'same-origin',
      redirect: 'error',
      headers: { 'Content-Type': 'application/json', 'X-KeyVeil': '1' },
      body: JSON.stringify({ wav_base64: btoa(chunks.join('')), truth }),
    });
    if (response.status === 201) status = '서버에 녹음을 저장했습니다.';
  } catch {
    // The capture stays available through the recorder's download links.
  }
  if (elements.wav.href === download) elements.status.textContent += ` · ${status}`;
}
"""


def _assets():
    page = (RECORDER / "index.html").read_text(encoding="utf-8")
    if MARKER not in page:
        page = page.replace("</head>", f"  {MARKER}\n</head>", 1)
    page = page.replace(MARKER, META).replace("connect-src 'none'", "connect-src 'self'")
    page = page.replace(
        "</main>",
        '<p class="note">이 서버에서는 마이크 녹음이 끝나면 WAV와 입력 시점이 '
        '서버에 자동 저장됩니다. 시점만 기록한 결과는 브라우저에서 다운로드할 수 있습니다.</p>\n  </main>',
        1,
    ).replace(" 결과는 다운로드 전까지 이 페이지의 메모리에만 남습니다.", "")
    script = (RECORDER / "recorder.mjs").read_text(encoding="utf-8")
    if script.count(FINISH_CALL) != 1:
        raise ValueError("recorder microphone completion hook has changed")
    script = script.replace(FINISH_CALL, FINISH_CALL + "\n  void uploadCapture(capture);")
    assets = {
        "/": ("text/html", page.encode("utf-8")),
        "/recorder.mjs": ("text/javascript", (script + UPLOAD_SCRIPT).encode("utf-8")),
    }
    for name, mime in (
        ("style.css", "text/css"),
        ("format.mjs", "text/javascript"),
        ("capture-worklet.mjs", "text/javascript"),
    ):
        assets["/" + name] = (mime, (RECORDER / name).read_bytes())
    return assets


def _origin(value):
    if not re.fullmatch(r"https?://[A-Za-z0-9.:-]+", value):
        raise ValueError("origin must be HTTP(S) with a hostname and optional port")
    parts = urlsplit(value)
    if parts.hostname is None or not re.fullmatch(r"[a-z0-9.-]+", parts.hostname):
        raise ValueError("invalid origin hostname")
    if not re.fullmatch(r"[A-Za-z0-9.-]+(?::[0-9]+)?", parts.netloc) or parts.port == 0:
        raise ValueError("invalid origin authority")
    default_port = 443 if parts.scheme == "https" else 80
    authority = parts.hostname
    if parts.port is not None and parts.port != default_port:
        authority += f":{parts.port}"
    return f"{parts.scheme}://{authority}", authority


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _wav_duration(wav):
    if not WAV_HEADER.size < len(wav) <= MAX_WAV_BYTES:
        raise ValueError("invalid WAV size")
    riff, riff_size, wave, fmt, fmt_size, codec, channels, rate, byte_rate, align, bits, data, size = (
        WAV_HEADER.unpack_from(wav)
    )
    if (
        (riff, wave, fmt, data) != (b"RIFF", b"WAVE", b"fmt ", b"data")
        or (fmt_size, codec, channels, align, bits) != (16, 1, 1, 2, 16)
        or not 8_000 <= rate <= MAX_RATE
        or byte_rate != rate * 2
        or riff_size != len(wav) - 8
        or size != len(wav) - WAV_HEADER.size
        or size % 2
        or size > MAX_SECONDS * rate * 2
    ):
        raise ValueError("expected recorder-format mono PCM16 WAV up to 30 seconds")
    return size / (rate * 2)


def _capture(body):
    payload = json.loads(body.decode("utf-8"), object_pairs_hook=_unique_object)
    if type(payload) is not dict or payload.keys() != {"wav_base64", "truth"}:
        raise ValueError("expected WAV and truth")
    encoded = payload["wav_base64"]
    if type(encoded) is not str or len(encoded) > MAX_BASE64_BYTES:
        raise ValueError("invalid base64 size")
    wav = base64.b64decode(encoded, validate=True)
    duration = _wav_duration(wav)
    truth = payload["truth"]
    if type(truth) is not dict or truth.keys() != {"version", "duration_s", "events_s"}:
        raise ValueError("invalid timing schema")
    version, declared, events = truth["version"], truth["duration_s"], truth["events_s"]
    if type(version) is not int or version != 1:
        raise ValueError("invalid timing version")
    if not _number(declared) or not 0 < declared <= MAX_SECONDS or abs(declared - duration) > 1e-9:
        raise ValueError("timing duration does not match WAV")
    if type(events) is not list or len(events) > MAX_EVENTS:
        raise ValueError("invalid event list")
    previous = 0
    for event in events:
        if not _number(event) or not previous <= event < min(duration, declared):
            raise ValueError("expected sorted event times within the recording")
        previous = event
    truth_bytes = (json.dumps(truth, allow_nan=False, separators=(",", ":")) + "\n").encode("ascii")
    if len(truth_bytes) > MAX_TRUTH_BYTES:
        raise ValueError("timing file too large")
    return wav, truth_bytes


def _store(output, wav, truth):
    pending = Path(tempfile.mkdtemp(prefix=".pending-", dir=output))
    try:
        for name, data in (("capture.wav", wav), ("capture.json", truth)):
            path = pending / name
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
                file.write(data)
        # A nonempty published directory cannot be replaced by rename.
        while True:
            capture_id = uuid.uuid4().hex
            try:
                pending.rename(output / capture_id)
                return capture_id
            except OSError as error:
                if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
    finally:
        if pending.exists():
            shutil.rmtree(pending)


class CaptureHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(10)
        super().setup()

    def log_message(self, format, *args):
        pass

    def _respond(self, status, mime, content):
        self.send_response(status)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "microphone=(self), camera=()")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(content)

    def _json(self, status, **result):
        self._respond(status, "application/json", json.dumps(result).encode("utf-8"))

    def send_error(self, code, message=None, explain=None):
        self._json(code, error="request rejected")

    def do_GET(self):
        asset = self.server.assets.get(self.path)
        if asset is None:
            self._json(404, error="not found")
        else:
            self._respond(200, *asset)

    do_HEAD = do_GET

    def _single_header(self, name):
        values = self.headers.get_all(name, [])
        return values[0] if len(values) == 1 else None

    def do_POST(self):
        if self.path != "/api/captures":
            self._json(404, error="not found")
            return
        origin = self._single_header("Origin")
        host = self._single_header("Host")
        allowed_host = self.server.origins.get(origin)
        if not allowed_host or not host or host.lower() != allowed_host or self._single_header("X-KeyVeil") != "1":
            self._json(403, error="origin, host or capture header rejected")
            return
        content_type = self._single_header("Content-Type")
        if not content_type or content_type.lower() != "application/json":
            self._json(415, error="expected application/json")
            return
        length = self._single_header("Content-Length")
        if "Transfer-Encoding" in self.headers or not length or not re.fullmatch(r"[0-9]{1,20}", length):
            self._json(400, error="expected one Content-Length and no Transfer-Encoding")
            return
        count = int(length)
        if count > MAX_REQUEST_BYTES:
            self._json(413, error="request too large")
            return
        try:
            body = self.rfile.read(count)
            if len(body) != count:
                raise ValueError("truncated request")
            wav, truth = _capture(body)
        except (ValueError, OverflowError, RecursionError):
            self._json(400, error="invalid capture")
            return
        except TimeoutError:
            self._json(408, error="request timed out")
            return
        try:
            capture_id = _store(self.server.output, wav, truth)
        except OSError:
            self._json(500, error="could not store capture")
            return
        self._json(201, id=capture_id)


class CaptureServer(ThreadingHTTPServer):
    def __init__(self, port, origins, output):
        self.origins = dict(map(_origin, origins))
        if not self.origins:
            raise ValueError("at least one allowed origin is required")
        self.assets = _assets()
        self.output = Path(output).resolve()
        self.output.mkdir(mode=0o700, parents=True, exist_ok=True)
        super().__init__(("127.0.0.1", port), CaptureHandler)

    def handle_error(self, request, client_address):
        # Never emit request or capture details for a failed connection.
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--origin", action="append", required=True, help="allowed browser origin, repeatable")
    parser.add_argument("--output", type=Path, default=Path("local-data/inbox"))
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        server = CaptureServer(args.port, args.origin, args.output)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    with server:
        print(f"KeyVeil listening on 127.0.0.1:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
