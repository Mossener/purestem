"""Native NetEase Cloud Music (.ncm) decoder.

Parses .ncm containers locally without external binaries:
1. Validates the 8-byte magic header (CTENFDAM) + 2-byte gap.
2. Decrypts the RC4 key box via AES-128-ECB (core key).
3. Decrypts embedded JSON metadata (song title, artists, album, format).
4. Extracts embedded album artwork bytes (JPEG/PNG).
5. Stream-decrypts the underlying audio payload (MP3/FLAC) using the NCM RC4 keystream.
"""

from __future__ import annotations

import base64
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

NCM_MAGIC = b"CTENFDAM"
CORE_KEY = bytes.fromhex("687A4852416D736F356B496E62617857")
META_KEY = bytes.fromhex("2331346C6A6B5F215C5D2630553C2728")


class NcmDecodeError(ValueError):
    """Raised when an input stream is not a valid or supported NCM file."""


@dataclass
class NcmMetadata:
    """Decoded metadata embedded inside an NCM file."""

    title: str = ""
    artists: list[str] = field(default_factory=list)
    album: str = ""
    audio_format: str = "mp3"
    bitrate: int = 0
    duration_ms: int = 0
    music_id: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def artist_display(self) -> str:
        return " / ".join(self.artists) if self.artists else "Unknown Artist"


@dataclass
class NcmDecoded:
    """Full decoded result of an NCM container."""

    metadata: NcmMetadata
    cover_bytes: bytes
    cover_mime: str
    audio_bytes: bytes


def _aes_ecb_decrypt(data: bytes, key: bytes) -> bytes:
    if not data or len(data) % 16 != 0:
        raise NcmDecodeError("AES-ECB payload must be a non-empty multiple of 16 bytes")
    cipher = Cipher(algorithms.AES(key), modes.ECB())
    decryptor = cipher.decryptor()
    padded = decryptor.update(data) + decryptor.finalize()
    unpadder = padding.PKCS7(128).unpadder()
    try:
        return unpadder.update(padded) + unpadder.finalize()
    except ValueError as exc:
        raise NcmDecodeError("Invalid PKCS7 padding in NCM encrypted block") from exc


def _aes_ecb_encrypt(data: bytes, key: bytes) -> bytes:
    """Helper used for tests and round-trip verification."""
    padder = padding.PKCS7(128).padder()
    padded = padder.update(data) + padder.finalize()
    cipher = Cipher(algorithms.AES(key), modes.ECB())
    encryptor = cipher.encryptor()
    return encryptor.update(padded) + encryptor.finalize()


def _build_rc4_key_box(key_data: bytes) -> bytes:
    """Builds the 256-byte NCM modified RC4 substitution table."""
    if not key_data:
        raise NcmDecodeError("RC4 key data is empty")

    box = bytearray(range(256))
    key_len = len(key_data)
    last_byte = 0
    key_offset = 0
    for i in range(256):
        swap = box[i]
        c = (swap + last_byte + key_data[key_offset]) & 0xFF
        key_offset += 1
        if key_offset >= key_len:
            key_offset = 0
        box[i] = box[c]
        box[c] = swap
        last_byte = c

    keystream = bytearray(256)
    for idx in range(256):
        j = (idx + 1) & 0xFF
        keystream[idx] = box[(box[j] + box[(box[j] + j) & 0xFF]) & 0xFF]
    return bytes(keystream)


def _apply_keystream(data: bytes, keystream: bytes) -> bytes:
    """XORs data with the 256-byte repeating keystream efficiently."""
    if not data:
        return b""
    out = bytearray(data)
    ks_len = len(keystream)
    full_blocks = len(out) // ks_len
    if full_blocks:
        repeated = keystream * full_blocks
        prefix_len = full_blocks * ks_len
        prefix_int = int.from_bytes(out[:prefix_len], "little")
        mask_int = int.from_bytes(repeated, "little")
        out[:prefix_len] = (prefix_int ^ mask_int).to_bytes(prefix_len, "little")
    remainder_start = full_blocks * ks_len
    for i in range(remainder_start, len(out)):
        out[i] ^= keystream[i - remainder_start]
    return bytes(out)


def _read_exact(stream: BinaryIO, size: int, label: str) -> bytes:
    buf = stream.read(size)
    if len(buf) != size:
        raise NcmDecodeError(f"Unexpected EOF while reading {label} (expected {size} bytes)")
    return buf


def _read_u32(stream: BinaryIO, label: str) -> int:
    return struct.unpack("<I", _read_exact(stream, 4, label))[0]


def _detect_image_mime(data: bytes) -> str:
    if data.startswith(bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    return "application/octet-stream"


def _detect_audio_format(audio_bytes: bytes, fallback: str = "mp3") -> str:
    if audio_bytes.startswith(b"fLaC"):
        return "flac"
    if audio_bytes.startswith(b"ID3") or (
        len(audio_bytes) >= 2 and audio_bytes[0] == 0xFF and (audio_bytes[1] & 0xE0) == 0xE0
    ):
        return "mp3"
    if audio_bytes.startswith(b"OggS"):
        return "ogg"
    if audio_bytes.startswith(b"RIFF") and audio_bytes[8:12] == b"WAVE":
        return "wav"
    return fallback.lower().lstrip(".") or "mp3"


def _parse_metadata(meta_raw: bytes) -> NcmMetadata:
    if not meta_raw:
        return NcmMetadata()
    xored = bytes(b ^ 0x63 for b in meta_raw)
    if not xored.startswith(b"163 key(Don't modify):"):
        raise NcmDecodeError("Invalid NCM metadata header")
    b64_payload = xored[22:]
    try:
        encrypted = base64.b64decode(b64_payload)
    except Exception as exc:
        raise NcmDecodeError("Invalid base64 in NCM metadata") from exc

    decrypted = _aes_ecb_decrypt(encrypted, META_KEY)
    if not decrypted.startswith(b"music:"):
        raise NcmDecodeError("Decrypted NCM metadata missing 'music:' prefix")
    try:
        obj = json.loads(decrypted[6:].decode("utf-8"))
    except Exception as exc:
        raise NcmDecodeError("Malformed JSON in NCM metadata") from exc

    artists: list[str] = []
    for item in obj.get("artist", []) or []:
        if isinstance(item, list) and item:
            artists.append(str(item[0]))
        elif isinstance(item, str):
            artists.append(item)

    return NcmMetadata(
        title=str(obj.get("musicName", "")),
        artists=artists,
        album=str(obj.get("album", "")),
        audio_format=str(obj.get("format", "mp3")).lower(),
        bitrate=int(obj.get("bitrate", 0) or 0),
        duration_ms=int(obj.get("duration", 0) or 0),
        music_id=obj.get("musicId"),
        raw=obj,
    )


def decode_ncm_stream(stream: BinaryIO) -> NcmDecoded:
    """Decodes an NCM file from a binary stream."""
    magic = _read_exact(stream, 8, "magic header")
    if magic != NCM_MAGIC:
        raise NcmDecodeError("Not an NCM file (invalid magic header)")
    _read_exact(stream, 2, "header gap")

    # 1. Encrypted RC4 key
    key_len = _read_u32(stream, "key length")
    if key_len == 0 or key_len > 4096:
        raise NcmDecodeError(f"Suspicious NCM key length: {key_len}")
    key_enc = bytes(b ^ 0x64 for b in _read_exact(stream, key_len, "key payload"))
    key_plain = _aes_ecb_decrypt(key_enc, CORE_KEY)
    if not key_plain.startswith(b"neteasecloudmusic"):
        raise NcmDecodeError("Decrypted RC4 key missing expected prefix")
    keystream = _build_rc4_key_box(key_plain[17:])

    # 2. Encrypted metadata JSON
    meta_len = _read_u32(stream, "metadata length")
    if meta_len > 10 * 1024 * 1024:
        raise NcmDecodeError(f"Suspicious NCM metadata length: {meta_len}")
    meta_raw = _read_exact(stream, meta_len, "metadata payload") if meta_len > 0 else b""
    metadata = _parse_metadata(meta_raw)

    # 3. CRC32 (4 bytes) + image space header (5 bytes) + cover image
    _read_exact(stream, 4, "crc32")
    _read_exact(stream, 5, "image gap")
    cover_len = _read_u32(stream, "cover image length")
    if cover_len > 30 * 1024 * 1024:
        raise NcmDecodeError(f"Suspicious NCM cover length: {cover_len}")
    cover_bytes = _read_exact(stream, cover_len, "cover image") if cover_len > 0 else b""
    cover_mime = _detect_image_mime(cover_bytes) if cover_bytes else ""

    # 4. Audio stream
    encrypted_audio = stream.read()
    audio_bytes = _apply_keystream(encrypted_audio, keystream)
    metadata.audio_format = _detect_audio_format(audio_bytes, fallback=metadata.audio_format)

    return NcmDecoded(
        metadata=metadata,
        cover_bytes=cover_bytes,
        cover_mime=cover_mime,
        audio_bytes=audio_bytes,
    )


def decode_ncm_file(path: str | Path) -> NcmDecoded:
    """Decodes an NCM file from disk."""
    with Path(path).open("rb") as fh:
        return decode_ncm_stream(fh)


def is_ncm_file(path: str | Path) -> bool:
    """Checks whether a file starts with the NCM magic bytes."""
    p = Path(path)
    if not p.is_file():
        return False
    with p.open("rb") as fh:
        return fh.read(8) == NCM_MAGIC


def encode_ncm_bytes(
    audio_bytes: bytes,
    *,
    title: str = "Test Track",
    artists: list[str] | None = None,
    album: str = "Test Album",
    audio_format: str = "wav",
    cover_bytes: bytes = b"",
    rc4_key: bytes = b"purestem-test-rc4-key-1234",
) -> bytes:
    """Builds a valid synthetic .ncm binary container (useful for testing)."""
    artists = artists or ["Eason Chan"]
    parts: list[bytes] = [NCM_MAGIC, b"\x00\x00"]

    # 1. Key block
    key_plain = b"neteasecloudmusic" + rc4_key
    key_enc = bytes(b ^ 0x64 for b in _aes_ecb_encrypt(key_plain, CORE_KEY))
    parts.append(struct.pack("<I", len(key_enc)))
    parts.append(key_enc)

    # 2. Metadata block
    meta_dict = {
        "musicName": title,
        "artist": [[name, 0] for name in artists],
        "album": album,
        "format": audio_format,
        "bitrate": 320000,
        "duration": 0,
    }
    meta_plain = b"music:" + json.dumps(meta_dict, ensure_ascii=False).encode("utf-8")
    meta_b64 = b"163 key(Don't modify):" + base64.b64encode(_aes_ecb_encrypt(meta_plain, META_KEY))
    meta_enc = bytes(b ^ 0x63 for b in meta_b64)
    parts.append(struct.pack("<I", len(meta_enc)))
    parts.append(meta_enc)

    # 3. CRC + gap + cover
    parts.append(b"\x00\x00\x00\x00")
    parts.append(b"\x00\x00\x00\x00\x00")
    parts.append(struct.pack("<I", len(cover_bytes)))
    parts.append(cover_bytes)

    # 4. Encrypted audio
    keystream = _build_rc4_key_box(rc4_key)
    parts.append(_apply_keystream(audio_bytes, keystream))
    return b"".join(parts)
