"""End-to-end and unit tests for PureStem."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

from purestem.dsp import make_test_wav, mix_overlay, process_segment, read_wav_bytes
from purestem.ncm import NcmDecodeError, decode_ncm_stream, encode_ncm_bytes
from purestem.server import PureStemState


class TestNcmDecoder(unittest.TestCase):
    def test_roundtrip_ncm_decode(self) -> None:
        fake_mp3 = b"ID3\x03\x00\x00\x00\x00\x00\x10" + bytes(range(256)) * 4 + b"END"
        fake_png = bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) + b"PNGDATA"
        ncm_raw = encode_ncm_bytes(
            fake_mp3,
            title="富士山下",
            artists=["陈奕迅"],
            album="What's Going On...?",
            audio_format="mp3",
            cover_bytes=fake_png,
        )
        decoded = decode_ncm_stream(io.BytesIO(ncm_raw))
        self.assertEqual(decoded.metadata.title, "富士山下")
        self.assertEqual(decoded.metadata.artist_display, "陈奕迅")
        self.assertEqual(decoded.metadata.album, "What's Going On...?")
        self.assertEqual(decoded.metadata.audio_format, "mp3")
        self.assertEqual(decoded.cover_mime, "image/png")
        self.assertEqual(decoded.cover_bytes, fake_png)
        self.assertEqual(decoded.audio_bytes, fake_mp3)

    def test_invalid_magic_raises(self) -> None:
        with self.assertRaises(NcmDecodeError):
            decode_ncm_stream(io.BytesIO(b"NOT_NCM_FILE"))


class TestLocalState(unittest.TestCase):
    def test_state_register_ncm_upload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = PureStemState(cache_dir=Path(tmp))
            fake_audio = b"fLaC" + b"\x11\x22\x33\x44" * 64
            ncm_bytes = encode_ncm_bytes(
                fake_audio,
                title="十年",
                artists=["陈奕迅"],
                album="黑白灰",
                audio_format="flac",
            )
            rec = state.register_upload("eason.ncm", ncm_bytes)
            self.assertEqual(rec.title, "十年")
            self.assertEqual(rec.artist, "陈奕迅")
            self.assertEqual(rec.audio_format, "flac")
            self.assertEqual(rec.audio_path.read_bytes(), fake_audio)


class TestPureStemDsp(unittest.TestCase):
    def test_segment_vocal_isolation_and_keep_outside(self) -> None:
        raw_wav = make_test_wav(duration_sec=1.0, sample_rate=16000)
        audio = read_wav_bytes(raw_wav)

        # Isolate vocals only in [0.2, 0.6] while keeping outside untouched
        full_mod = process_segment(
            audio,
            start_sec=0.2,
            end_sec=0.6,
            vocal_gain=1.0,
            inst_gain=0.0,
            keep_outside=True,
        )
        self.assertEqual(full_mod.num_frames, audio.num_frames)
        # Outside region (frame 100) should remain identical to original
        self.assertAlmostEqual(full_mod.left[100], audio.left[100], places=4)
        # Inside isolated region (frame 6400 = 0.4s), L and R should be nearly equal (mono vocal)
        self.assertAlmostEqual(full_mod.left[6400], full_mod.right[6400], places=3)

        # Trimmed segment export
        trimmed = process_segment(audio, start_sec=0.2, end_sec=0.5, fade_in_sec=0.05, fade_out_sec=0.05)
        self.assertEqual(trimmed.num_frames, int(0.3 * 16000))
        self.assertAlmostEqual(trimmed.left[0], 0.0, places=4)

    def test_overlay_mix(self) -> None:
        base = read_wav_bytes(make_test_wav(duration_sec=1.0, sample_rate=16000))
        ov = read_wav_bytes(make_test_wav(duration_sec=0.2, sample_rate=16000, vocal_hz=220.0))
        mixed = mix_overlay(base, ov, insert_at_sec=0.5, overlay_gain=0.5)
        self.assertEqual(mixed.num_frames, base.num_frames)


if __name__ == "__main__":
    unittest.main()
