"""Local HTTP server for PureStem.

Uses Python's built-in `http.server` so the app launches with zero extra web
framework dependencies. Handles:
- Serving the minimalist single-page Web Audio player UI
- Decoding uploaded `.ncm` files on the fly (returning playable audio + metadata + cover)
- Triggering optional local AI vocal separation (`audio-separator`)
- Managing temporary track cache cleanly
"""

from __future__ import annotations

import base64
import json
import mimetypes
import re
import threading
import uuid
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import __version__
from .ncm import NcmDecodeError, decode_ncm_stream
from .separator import DEFAULT_AI_MODEL, detect_ai_engine, separate_with_ai

WEB_DIR = Path(__file__).parent / "web"

AUDIO_MIME_MAP = {
    "mp3": "audio/mpeg",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "ogg": "audio/ogg",
    "m4a": "audio/mp4",
    "aac": "audio/aac",
}


@dataclass
class TrackRecord:
    track_id: str
    title: str
    artist: str
    album: str
    audio_format: str
    audio_path: Path
    cover_data_url: str = ""
    vocals_path: Path | None = None
    instrumental_path: Path | None = None
    ai_status: str = "idle"  # idle | running | ready | error
    ai_error: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.track_id,
            "title": self.title,
            "artist": self.artist,
            "album": self.album,
            "format": self.audio_format,
            "audio_url": f"/api/tracks/{self.track_id}/audio",
            "cover_url": self.cover_data_url,
            "ai_status": self.ai_status,
            "ai_error": self.ai_error,
            "vocals_url": f"/api/tracks/{self.track_id}/stems/vocals" if self.vocals_path else "",
            "instrumental_url": f"/api/tracks/{self.track_id}/stems/instrumental"
            if self.instrumental_path
            else "",
        }


class PureStemState:
    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.tracks: dict[str, TrackRecord] = {}
        self.lock = threading.Lock()

    def register_upload(self, filename: str, payload: bytes) -> TrackRecord:
        track_id = uuid.uuid4().hex[:12]
        track_dir = self.cache_dir / track_id
        track_dir.mkdir(parents=True, exist_ok=True)

        safe_name = Path(filename or "audio").name
        ext = Path(safe_name).suffix.lower().lstrip(".")

        if ext == "ncm" or payload.startswith(b"CTENFDAM"):
            import io

            decoded = decode_ncm_stream(io.BytesIO(payload))
            audio_format = decoded.metadata.audio_format or "mp3"
            audio_path = track_dir / f"source.{audio_format}"
            audio_path.write_bytes(decoded.audio_bytes)
            cover_data_url = ""
            if decoded.cover_bytes and decoded.cover_mime:
                b64 = base64.b64encode(decoded.cover_bytes).decode("ascii")
                cover_data_url = f"data:{decoded.cover_mime};base64,{b64}"

            rec = TrackRecord(
                track_id=track_id,
                title=decoded.metadata.title or Path(safe_name).stem,
                artist=decoded.metadata.artist_display,
                album=decoded.metadata.album,
                audio_format=audio_format,
                audio_path=audio_path,
                cover_data_url=cover_data_url,
            )
        else:
            audio_format = ext if ext in AUDIO_MIME_MAP else "mp3"
            audio_path = track_dir / f"source.{audio_format}"
            audio_path.write_bytes(payload)
            rec = TrackRecord(
                track_id=track_id,
                title=Path(safe_name).stem,
                artist="Local Audio",
                album="",
                audio_format=audio_format,
                audio_path=audio_path,
            )

        with self.lock:
            self.tracks[track_id] = rec
        return rec

    def start_ai_separation(self, track_id: str, model_name: str = DEFAULT_AI_MODEL) -> TrackRecord:
        with self.lock:
            rec = self.tracks.get(track_id)
            if not rec:
                raise KeyError(track_id)
            if rec.ai_status == "running":
                return rec
            rec.ai_status = "running"
            rec.ai_error = ""

        def _worker() -> None:
            try:
                res = separate_with_ai(
                    rec.audio_path,
                    self.cache_dir / track_id / "stems",
                    model_name=model_name,
                )
                with self.lock:
                    rec.vocals_path = res.vocals_path
                    rec.instrumental_path = res.instrumental_path
                    rec.ai_status = "ready"
            except Exception as exc:
                with self.lock:
                    rec.ai_status = "error"
                    rec.ai_error = str(exc)

        threading.Thread(target=_worker, daemon=True).start()
        return rec


def make_handler(state: PureStemState) -> type[BaseHTTPRequestHandler]:
    class PureStemHandler(BaseHTTPRequestHandler):
        server_version = f"PureStem/{__version__}"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return  # Keep terminal clean; CLI logs startup URL.

        def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_file(self, path: Path, content_type: str | None = None) -> None:
            if not path.is_file():
                self._send_json({"error": "File not found"}, HTTPStatus.NOT_FOUND)
                return
            data = path.read_bytes()
            total = len(data)
            mime = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            range_hdr = self.headers.get("Range")
            if range_hdr and range_hdr.startswith("bytes="):
                spec = range_hdr[6:].split(",")[0].strip()
                start_s, _, end_s = spec.partition("-")
                start = int(start_s) if start_s else 0
                end = int(end_s) if end_s else total - 1
                start = max(0, min(start, total - 1))
                end = max(start, min(end, total - 1))
                chunk = data[start : end + 1]
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(chunk)
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(total))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                self._send_file(WEB_DIR / "index.html", "text/html; charset=utf-8")
                return

            if path == "/api/health":
                self._send_json(
                    {
                        "status": "ok",
                        "version": __version__,
                        "ai_engine": detect_ai_engine(),
                    }
                )
                return

            if path == "/api/tracks":
                with state.lock:
                    items = [t.to_dict() for t in state.tracks.values()]
                self._send_json({"tracks": items})
                return

            m_track = re.fullmatch(r"/api/tracks/([a-f0-9]+)", path)
            if m_track:
                rec = state.tracks.get(m_track.group(1))
                if not rec:
                    self._send_json({"error": "Track not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(rec.to_dict())
                return

            m_audio = re.fullmatch(r"/api/tracks/([a-f0-9]+)/audio", path)
            if m_audio:
                rec = state.tracks.get(m_audio.group(1))
                if not rec:
                    self._send_json({"error": "Track not found"}, HTTPStatus.NOT_FOUND)
                    return
                mime = AUDIO_MIME_MAP.get(rec.audio_format, "application/octet-stream")
                self._send_file(rec.audio_path, mime)
                return

            m_stem = re.fullmatch(r"/api/tracks/([a-f0-9]+)/stems/(vocals|instrumental)", path)
            if m_stem:
                rec = state.tracks.get(m_stem.group(1))
                stem_kind = m_stem.group(2)
                if not rec:
                    self._send_json({"error": "Track not found"}, HTTPStatus.NOT_FOUND)
                    return
                target = rec.vocals_path if stem_kind == "vocals" else rec.instrumental_path
                if not target or not target.is_file():
                    self._send_json({"error": "Stem not ready"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_file(target, "audio/wav")
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/upload":
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0:
                    self._send_json({"error": "Empty upload body"}, HTTPStatus.BAD_REQUEST)
                    return
                payload = self.rfile.read(length)
                qs = parse_qs(parsed.query)
                filename = (
                    qs.get("filename", [""])[0]
                    or self.headers.get("X-Filename", "")
                    or "track.mp3"
                )
                try:
                    rec = state.register_upload(filename, payload)
                except NcmDecodeError as exc:
                    self._send_json({"error": f"NCM decode failed: {exc}"}, HTTPStatus.BAD_REQUEST)
                    return
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                    return
                self._send_json(rec.to_dict(), HTTPStatus.CREATED)
                return

            if path == "/api/import-folder":
                length = int(self.headers.get("Content-Length", "0") or "0")
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                folder = Path(str(body.get("folder", "")).strip())
                if not folder.is_dir():
                    self._send_json({"error": f"Folder not found: {folder}"}, HTTPStatus.NOT_FOUND)
                    return
                imported = []
                for p in sorted(folder.iterdir()):
                    if p.is_file() and p.suffix.lower().lstrip(".") in (*AUDIO_MIME_MAP.keys(), "ncm"):
                        try:
                            rec = state.register_upload(p.name, p.read_bytes())
                            imported.append(rec.to_dict())
                        except Exception:
                            continue
                self._send_json({"imported": imported, "count": len(imported)})
                return

            m_sep = re.fullmatch(r"/api/tracks/([a-f0-9]+)/separate", path)
            if m_sep:
                track_id = m_sep.group(1)
                try:
                    rec = state.start_ai_separation(track_id)
                except KeyError:
                    self._send_json({"error": "Track not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(rec.to_dict(), HTTPStatus.ACCEPTED)
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    return PureStemHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    cache_dir: Path | None = None,
) -> tuple[ThreadingHTTPServer, PureStemState]:
    cache = cache_dir or (Path.cwd() / ".purestem_cache")
    state = PureStemState(cache)
    server = ThreadingHTTPServer((host, port), make_handler(state))
    return server, state
