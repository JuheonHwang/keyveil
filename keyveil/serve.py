"""Loopback HTTP server for the KeyVeil timing recorder."""

import argparse
import base64
import errno
import json
import math
import os
import re
import shutil
import stat
import struct
import tempfile
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import BoundedSemaphore
from urllib.parse import urlsplit

RECORDER = Path(__file__).resolve().parent.parent / "recorder"
MAX_SECONDS = 30
MAX_RATE = 192_000
MAX_WAV_BYTES = 44 + MAX_SECONDS * MAX_RATE * 2
MAX_BASE64_BYTES = 4 * ((MAX_WAV_BYTES + 2) // 3)
MAX_TRUTH_BYTES = 256 * 1024
MAX_REQUEST_BYTES = MAX_BASE64_BYTES + MAX_TRUTH_BYTES
MAX_EVENTS = 10_000
MAX_CONCURRENT_ANALYSES = 1
TRUTH_FIELDS = {"version", "duration_s", "events_s"}
SESSION_FIELDS = {"releases_s", "scenario"}
SCENARIOS = frozenset("ABCDEFGHI")

WAV_HEADER = struct.Struct("<4sI4s4sIHHIIHH4sI")
CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src data:; "
    "connect-src 'self'; media-src blob:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
REPORT_CSP = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
REPORT_LINK = b'<a href="/report">Listening report</a>'
BLIND_REPORT_LINK = b'<a href="/blind">Blind listening report</a>'
AUDIT_REPORT_LINK = b'<a href="/audit">Audio quality audit</a>'
MARKER = "<!--KEYVEIL_SERVER-->"
META = '<meta name="keyveil-server" content="enabled">'


class SilentWavError(ValueError):
    pass


def _assets():
    page = (RECORDER / "index.html").read_text(encoding="utf-8")
    assets = {"/": ("text/html", page.replace(MARKER, META).encode("utf-8"))}
    for name, mime in (
        ("recorder.mjs", "text/javascript"),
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
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _validate_times(events, duration):
    if type(events) is not list or len(events) > MAX_EVENTS:
        raise ValueError("invalid event list")
    previous = 0
    for event in events:
        if not _number(event) or not previous <= event < duration:
            raise ValueError("expected sorted event times within the recording")
        previous = event


def _validate_session_fields(truth, duration):
    scenario = truth["scenario"]
    if type(scenario) is not str or scenario not in SCENARIOS:
        raise ValueError("invalid scenario")
    _validate_times(truth["releases_s"], duration)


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
    if not any(memoryview(wav)[WAV_HEADER.size:]):
        raise SilentWavError("WAV contains only zero PCM samples")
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
    if type(truth) is not dict or truth.keys() not in (TRUTH_FIELDS, TRUTH_FIELDS | SESSION_FIELDS):
        raise ValueError("invalid timing schema")
    extended = "scenario" in truth
    version, declared, events = truth["version"], truth["duration_s"], truth["events_s"]
    if type(version) is not int or version != 1:
        raise ValueError("invalid timing version")
    if not _number(declared) or not 0 < declared <= MAX_SECONDS or abs(declared - duration) > 1e-9:
        raise ValueError("timing duration does not match WAV")
    limit = min(duration, declared)
    _validate_times(events, limit)
    if extended:
        _validate_session_fields(truth, limit)
    truth_bytes = (json.dumps(truth, allow_nan=False, separators=(",", ":")) + "\n").encode("ascii")
    if len(truth_bytes) > MAX_TRUTH_BYTES:
        raise ValueError("timing file too large")
    return wav, truth_bytes, extended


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


def _analyze(capture):
    from .session import analyze_session

    analysis = analyze_session(capture / "capture.wav", capture / "capture.json")
    if not isinstance(analysis, dict):
        raise ValueError("expected a session analysis")
    data = (json.dumps(analysis, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
    file = tempfile.NamedTemporaryFile(dir=capture, prefix=".analysis-", delete=False)
    pending = Path(file.name)
    try:
        with file:
            file.write(data)
        pending.replace(capture / "analysis.json")
    finally:
        pending.unlink(missing_ok=True)
    return analysis


def _open_report(path):
    # Open each component relative to its parent so a path swap cannot follow a symlink.
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open(path.anchor, directory_flags)
    try:
        for name in path.parts[1:-1]:
            child = os.open(name, directory_flags, dir_fd=directory)
            os.close(directory)
            directory = child
        return os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    finally:
        os.close(directory)


class CaptureHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(10)
        super().setup()

    def log_message(self, format, *args):
        pass

    def _response_headers(self, status, mime, length, csp=CSP, permissions="microphone=(self), camera=()"):
        self.send_response(status)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", csp)
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", permissions)
        self.end_headers()

    def _respond(self, status, mime, content):
        self._response_headers(status, mime, len(content))
        if self.command != "HEAD":
            self.wfile.write(content)

    def _json(self, status, **result):
        self._respond(status, "application/json", json.dumps(result).encode("utf-8"))

    def send_error(self, code, message=None, explain=None):
        self._json(code, error="request rejected")

    def do_GET(self):
        reports = {
            "/report": (self.server.report, REPORT_LINK),
            "/blind": (self.server.blind_report, BLIND_REPORT_LINK),
            "/audit": (self.server.audit_report, AUDIT_REPORT_LINK),
        }
        if self.path in reports:
            report, _ = reports[self.path]
            # BaseHTTPRequestHandler normalizes leading double slashes in self.path.
            if report is not None and self.requestline.split()[1] == self.path and self._report_authorized():
                self._serve_report(report)
            else:
                self._json(404, error="not found")
            return
        asset = self.server.assets.get(self.path)
        if asset is None:
            self._json(404, error="not found")
        else:
            mime, content = asset
            if self.path == "/" and self._report_authorized():
                links = b"\n    ".join(link for report, link in reports.values() if report is not None)
                content = content.replace(b"</header>", links + b"\n    </header>", 1)
            self._respond(200, mime, content)

    do_HEAD = do_GET

    def _single_header(self, name):
        values = self.headers.get_all(name, [])
        return values[0] if len(values) == 1 else None

    def _report_authorized(self):
        login = self._single_header("Tailscale-User-Login")
        return login is not None and login.casefold() == self.server.report_user

    def _serve_report(self, report):
        try:
            fd = _open_report(report)
        except OSError:
            self._json(404, error="not found")
            return
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                self._json(404, error="not found")
                return
            remaining = info.st_size
            self._response_headers(200, "text/html", remaining, REPORT_CSP, "microphone=(), camera=()")
            if self.command == "HEAD":
                return
            while remaining:
                chunk = os.read(fd, min(remaining, 128 * 1024))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)
        finally:
            os.close(fd)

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
            wav, truth, extended = _capture(body)
        except SilentWavError as error:
            self._json(422, error=str(error))
            return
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
        if extended:
            # The request already runs on a ThreadingHTTPServer worker.
            with self.server.analysis_slots:
                try:
                    analysis = _analyze(self.server.output / capture_id)
                except Exception:
                    analysis = None
            self._json(201, id=capture_id, analysis=analysis)
        else:
            self._json(201, id=capture_id)


class CaptureServer(ThreadingHTTPServer):
    def __init__(self, port, origins, output, *, report=None, blind_report=None, audit_report=None, report_user=None):
        if audit_report is not None and report_user is None:
            raise ValueError("--audit-report and --report-user must be provided together")
        if blind_report is not None and report_user is None:
            raise ValueError("--blind-report and --report-user must be provided together")
        if blind_report is None and audit_report is None and (report is None) != (report_user is None):
            raise ValueError(
                "--report and --report-user must be provided together "
                "(or use --blind-report or --audit-report with --report-user)"
            )
        if report_user is not None and not re.fullmatch(r"[^\s,\x00-\x1f\x7f]+", report_user):
            raise ValueError("--report-user must be a single nonempty login")
        self.report = Path(report).absolute() if report is not None else None
        self.blind_report = Path(blind_report).absolute() if blind_report is not None else None
        self.audit_report = Path(audit_report).absolute() if audit_report is not None else None
        self.report_user = report_user.casefold() if report_user is not None else None
        self.origins = dict(map(_origin, origins))
        if not self.origins:
            raise ValueError("at least one allowed origin is required")
        self.assets = _assets()
        self.analysis_slots = BoundedSemaphore(MAX_CONCURRENT_ANALYSES)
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
    parser.add_argument("--report", type=Path, metavar="FILE", help="standalone listening report HTML")
    parser.add_argument("--blind-report", type=Path, metavar="FILE", help="standalone blind listening report HTML")
    parser.add_argument("--audit-report", type=Path, metavar="FILE", help="standalone audio quality audit HTML")
    parser.add_argument("--report-user", metavar="LOGIN", help="allowed Tailscale Serve login")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        server = CaptureServer(
            args.port, args.origin, args.output,
            report=args.report, blind_report=args.blind_report, audit_report=args.audit_report,
            report_user=args.report_user,
        )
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
