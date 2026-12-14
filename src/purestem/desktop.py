"""Desktop App launcher for PureStem.

Launches PureStem as a standalone desktop application window (no browser address
bar or tabs) with automatic lifecycle management:
1. Uses `pywebview` (native WebView2/Cocoa/GTK window) when installed.
2. Falls back to Microsoft Edge / Chrome `--app=` standalone window mode on
   Windows/macOS/Linux so users get a true desktop app experience with zero
   extra dependencies.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from .server import create_server


def _find_app_browser() -> str | None:
    """Finds Edge or Chrome executable capable of standalone `--app=` window mode."""
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for path in candidates:
        if Path(path).is_file():
            return path
    for cmd in ("msedge", "google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(cmd)
        if found:
            return found
    return None


def launch_desktop_app(
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    width: int = 1120,
    height: int = 820,
) -> int:
    """Starts the local audio engine and opens PureStem in a standalone desktop window."""
    server, _ = create_server(host=host, port=port)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"

    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        # Option 1: Native pywebview window (if installed)
        try:
            import webview  # type: ignore[import-not-found]

            webview.create_window(
                "PureStem",
                url,
                width=width,
                height=height,
                min_size=(820, 620),
                background_color="#0c0e14",
            )
            webview.start()
            return 0
        except ImportError:
            pass

        # Option 2: Standalone Edge/Chrome App window (zero extra dependencies)
        browser = _find_app_browser()
        if browser:
            profile_dir = Path(tempfile.gettempdir()) / "purestem_app_profile"
            profile_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                browser,
                f"--app={url}",
                f"--window-size={width},{height}",
                f"--user-data-dir={profile_dir}",
                "--no-first-run",
                "--no-default-browser-check",
            ]
            proc = subprocess.Popen(cmd)
            proc.wait()
            return 0

        # Fallback: keep server alive and open default browser
        import webbrowser

        print(f"PureStem running at {url} (Press Ctrl+C to stop)")
        webbrowser.open(url)
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        return 0
    finally:
        server.shutdown()
        server.server_close()
