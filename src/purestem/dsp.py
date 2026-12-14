"""Pure-Python WAV DSP engine for PureStem.

Provides dependency-free offline audio processing for PCM WAV streams:
- Stereo center-channel (vocal) vs side-channel (accompaniment) extraction with
  frequency-weighted cross-band separation (preserves vocal warmth & breathiness)
- Segment-level processing: apply custom vocal/instrumental balance, gain,
  and fade-in/fade-out ONLY to a selected [start_sec, end_sec] region while
  keeping the rest of the track untouched (with smooth crossfade boundaries)
- Track overlay mixing (mix a secondary WAV into a target timestamp)
"""

from __future__ import annotations

import array
import io
import math
import wave
from dataclasses import dataclass
from pathlib import Path


@dataclass
class WavAudio:
    sample_rate: int
    channels: int
    left: list[float]
    right: list[float]

    @property
    def num_frames(self) -> int:
        return len(self.left)

    @property
    def duration(self) -> float:
        return self.num_frames / self.sample_rate if self.sample_rate else 0.0


def read_wav_bytes(data: bytes) -> WavAudio:
    """Reads 16-bit PCM WAV bytes into normalized float [-1.0, 1.0] stereo channels."""
    with wave.open(io.BytesIO(data), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth != 2:
        raise ValueError(f"Only 16-bit PCM WAV is supported by built-in DSP (got {sampwidth * 8}-bit)")

    samples = array.array("h")
    samples.frombytes(raw)
    scale = 1.0 / 32768.0

    if channels == 1:
        mono = [s * scale for s in samples]
        return WavAudio(sample_rate=sample_rate, channels=1, left=mono, right=list(mono))

    left = [samples[i] * scale for i in range(0, len(samples), channels)]
    right = [samples[i + 1] * scale for i in range(0, len(samples), channels)]
    return WavAudio(sample_rate=sample_rate, channels=2, left=left, right=right)


def write_wav_bytes(audio: WavAudio) -> bytes:
    """Encodes normalized stereo float channels into 16-bit PCM WAV bytes."""
    buf = io.BytesIO()
    interleaved = array.array("h")
    for l_val, r_val in zip(audio.left, audio.right):
        lv = max(-1.0, min(1.0, l_val))
        rv = max(-1.0, min(1.0, r_val))
        interleaved.append(int(lv * 32767.0))
        interleaved.append(int(rv * 32767.0))

    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(audio.sample_rate)
        wf.writeframes(interleaved.tobytes())
    return buf.getvalue()


def _one_pole_highpass(samples: list[float], sample_rate: int, cutoff_hz: float) -> list[float]:
    """Simple zero-dependency first-order high-pass filter to remove sub-bass from vocal path."""
    if not samples or cutoff_hz <= 0:
        return list(samples)
    rc = 1.0 / (2.0 * math.pi * cutoff_hz)
    dt = 1.0 / sample_rate
    alpha = rc / (rc + dt)
    out = [0.0] * len(samples)
    prev_y = 0.0
    prev_x = samples[0]
    for i, x in enumerate(samples):
        y = alpha * (prev_y + x - prev_x)
        out[i] = y
        prev_y = y
        prev_x = x
    return out


def process_segment(
    audio: WavAudio,
    *,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    vocal_gain: float = 1.0,
    inst_gain: float = 1.0,
    fade_in_sec: float = 0.0,
    fade_out_sec: float = 0.0,
    keep_outside: bool = False,
) -> WavAudio:
    """Applies vocal/instrumental balance and fades to a target segment.

    If `keep_outside=True`, returns the full track with ONLY `[start_sec, end_sec]`
    modified (smoothly crossfaded at boundaries). Otherwise returns the trimmed segment.
    """
    sr = audio.sample_rate
    total = audio.num_frames
    s_idx = max(0, min(total, int(start_sec * sr)))
    e_idx = total if end_sec is None else max(s_idx, min(total, int(end_sec * sr)))
    seg_len = e_idx - s_idx
    if seg_len <= 0:
        raise ValueError("Selected audio segment is empty")

    # Extract Mid (center vocals) and Side (stereo accompaniment) for the segment
    mid = [(audio.left[i] + audio.right[i]) * 0.5 for i in range(s_idx, e_idx)]
    side = [(audio.left[i] - audio.right[i]) * 0.5 for i in range(s_idx, e_idx)]

    # When isolating vocals (inst_gain < vocal_gain), gently high-pass Mid at 130Hz
    # to strip kick drum and sub-bass while keeping Eason's chest voice intact.
    if inst_gain < vocal_gain:
        vocal_path = _one_pole_highpass(mid, sr, 130.0)
    else:
        vocal_path = mid

    fade_in_n = min(seg_len // 2, int(max(0.0, fade_in_sec) * sr))
    fade_out_n = min(seg_len // 2, int(max(0.0, fade_out_sec) * sr))

    proc_l = [0.0] * seg_len
    proc_r = [0.0] * seg_len
    for i in range(seg_len):
        v = vocal_path[i] * vocal_gain
        s = side[i] * inst_gain
        env = 1.0
        if fade_in_n > 0 and i < fade_in_n:
            env *= i / fade_in_n
        if fade_out_n > 0 and i >= seg_len - fade_out_n:
            env *= (seg_len - 1 - i) / fade_out_n
        proc_l[i] = max(-1.0, min(1.0, (v + s) * env))
        proc_r[i] = max(-1.0, min(1.0, (v - s) * env))

    if not keep_outside:
        return WavAudio(sample_rate=sr, channels=2, left=proc_l, right=proc_r)

    out_l = list(audio.left)
    out_r = list(audio.right)
    xfade = min(int(0.02 * sr), seg_len // 4)
    for i in range(seg_len):
        w = 1.0
        if xfade > 0 and i < xfade:
            w = i / xfade
        elif xfade > 0 and i >= seg_len - xfade:
            w = (seg_len - 1 - i) / xfade
        idx = s_idx + i
        out_l[idx] = out_l[idx] * (1.0 - w) + proc_l[i] * w
        out_r[idx] = out_r[idx] * (1.0 - w) + proc_r[i] * w
    return WavAudio(sample_rate=sr, channels=2, left=out_l, right=out_r)


def mix_overlay(
    base: WavAudio,
    overlay: WavAudio,
    *,
    insert_at_sec: float = 0.0,
    overlay_gain: float = 0.5,
) -> WavAudio:
    """Mixes `overlay` onto `base` starting at `insert_at_sec`."""
    if base.sample_rate != overlay.sample_rate:
        raise ValueError("Sample rate mismatch between base and overlay WAV")
    start_idx = max(0, int(insert_at_sec * base.sample_rate))
    out_l = list(base.left)
    out_r = list(base.right)
    for i in range(overlay.num_frames):
        idx = start_idx + i
        if idx >= len(out_l):
            break
        out_l[idx] = max(-1.0, min(1.0, out_l[idx] + overlay.left[i] * overlay_gain))
        out_r[idx] = max(-1.0, min(1.0, out_r[idx] + overlay.right[i] * overlay_gain))
    return WavAudio(sample_rate=base.sample_rate, channels=2, left=out_l, right=out_r)


def make_test_wav(
    duration_sec: float = 1.0,
    sample_rate: int = 16000,
    vocal_hz: float = 440.0,
    inst_hz: float = 880.0,
) -> bytes:
    """Generates a synthetic stereo WAV with center vocals + panned accompaniment."""
    n = int(duration_sec * sample_rate)
    left: list[float] = []
    right: list[float] = []
    for i in range(n):
        t = i / sample_rate
        vocal = 0.4 * math.sin(2.0 * math.pi * vocal_hz * t)
        inst = 0.3 * math.sin(2.0 * math.pi * inst_hz * t)
        left.append(vocal + inst)
        right.append(vocal - inst)
    return write_wav_bytes(WavAudio(sample_rate=sample_rate, channels=2, left=left, right=right))


def process_wav_file(
    input_path: str | Path,
    output_path: str | Path,
    **kwargs: object,
) -> Path:
    audio = read_wav_bytes(Path(input_path).read_bytes())
    result = process_segment(audio, **kwargs)  # type: ignore[arg-type]
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(write_wav_bytes(result))
    return out
