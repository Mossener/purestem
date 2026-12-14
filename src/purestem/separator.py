"""Vocal separation backends for PureStem.

Provides a unified interface with two tiers:
1. High-quality AI separation via `audio-separator` (MDX-Net / BS-RoFormer / Demucs),
   ideal for preserving vocal breathiness and timber (e.g., Eason Chan).
2. Built-in zero-dependency instant mode (handled in real-time by the browser's
   Web Audio Mid/Side + vocal-band isolator, and optionally exported via WAV DSP).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

EngineMode = Literal["ai", "instant"]

DEFAULT_AI_MODEL = "UVR-MDX-NET-Inst_HQ_3.onnx"


@dataclass
class SeparationResult:
    engine: EngineMode
    vocals_path: Path | None
    instrumental_path: Path | None
    model_name: str = ""
    message: str = ""


def detect_ai_engine() -> dict[str, object]:
    """Detects whether the high-precision local AI vocal separator is installed."""
    cli = shutil.which("audio-separator")
    has_module = False
    if not cli:
        try:
            import importlib.util

            has_module = importlib.util.find_spec("audio_separator") is not None
        except Exception:
            has_module = False

    available = bool(cli or has_module)
    return {
        "available": available,
        "cli": cli or "",
        "default_model": DEFAULT_AI_MODEL,
        "install_hint": f"{sys.executable} -m pip install audio-separator[cpu]",
    }


def separate_with_ai(
    input_audio: str | Path,
    output_dir: str | Path,
    *,
    model_name: str = DEFAULT_AI_MODEL,
) -> SeparationResult:
    """Runs local AI vocal separation using `audio-separator`."""
    in_path = Path(input_audio).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    info = detect_ai_engine()
    if not info["available"]:
        raise RuntimeError(
            "AI vocal separator is not installed. "
            f"Run `{info['install_hint']}` to enable studio-grade AI vocal isolation, "
            "or use Instant Mode directly in the player."
        )

    cmd = [
        str(info["cli"]) if info["cli"] else sys.executable,
    ]
    if not info["cli"]:
        cmd.extend(["-m", "audio_separator.utils.cli"])
    cmd.extend(
        [
            str(in_path),
            "--model_filename",
            model_name,
            "--output_dir",
            str(out_dir),
            "--output_format",
            "WAV",
        ]
    )

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "Unknown error").strip()
        raise RuntimeError(f"AI separation failed: {err}")

    vocals_path: Path | None = None
    inst_path: Path | None = None
    for f in sorted(out_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True):
        lower = f.name.lower()
        if "vocal" in lower and vocals_path is None:
            vocals_path = f
        elif ("inst" in lower or "no_vocal" in lower or "accompaniment" in lower) and inst_path is None:
            inst_path = f

    if not vocals_path and not inst_path:
        raise RuntimeError("AI separation finished, but no output stem WAV files were found.")

    return SeparationResult(
        engine="ai",
        vocals_path=vocals_path,
        instrumental_path=inst_path,
        model_name=model_name,
        message="AI vocal separation completed.",
    )
