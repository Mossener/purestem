"""Command-line entry point for PureStem."""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

from . import __version__
from .desktop import launch_desktop_app
from .ncm import decode_ncm_file
from .server import create_server


def _cmd_app(args: argparse.Namespace) -> int:
    return launch_desktop_app(host=args.host, port=args.port, width=args.width, height=args.height)


def _cmd_serve(args: argparse.Namespace) -> int:
    server, _ = create_server(host=args.host, port=args.port)
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}"
    print(f"PureStem v{__version__} running at {url}")
    print("Drop any .ncm / .mp3 / .flac / .wav file into the browser to start.")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Shutting down PureStem...")
    finally:
        server.server_close()
    return 0


def _cmd_decode_ncm(args: argparse.Namespace) -> int:
    src = Path(args.input)
    decoded = decode_ncm_file(src)
    out_dir = Path(args.output) if args.output else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = src.stem
    out_audio = out_dir / f"{stem}.{decoded.metadata.audio_format}"
    out_audio.write_bytes(decoded.audio_bytes)
    print(f"Decoded: {decoded.metadata.title} - {decoded.metadata.artist_display}")
    print(f"Saved audio: {out_audio}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="purestem",
        description="Minimalist local music player with one-click vocal isolation & segment mixing.",
    )
    parser.add_argument("--version", action="version", version=f"purestem {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_app = sub.add_parser("app", help="Launch PureStem as a standalone desktop App (default)")
    p_app.add_argument("--host", default="127.0.0.1")
    p_app.add_argument("--port", type=int, default=0, help="Port (0 = auto free port)")
    p_app.add_argument("--width", type=int, default=1120)
    p_app.add_argument("--height", type=int, default=820)
    p_app.set_defaults(func=_cmd_app)

    p_serve = sub.add_parser("serve", help="Start PureStem in browser/web server mode")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    p_serve.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    p_serve.set_defaults(func=_cmd_serve)

    p_ncm = sub.add_parser("decode-ncm", help="Decode a NetEase .ncm file to MP3/FLAC")
    p_ncm.add_argument("input", help="Path to .ncm file")
    p_ncm.add_argument("-o", "--output", default="", help="Output directory")
    p_ncm.set_defaults(func=_cmd_decode_ncm)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        args = parser.parse_args(["app", *(argv or [])])
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
