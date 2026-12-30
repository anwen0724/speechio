"""Validate WAVE before decoding: RIFF alignment bytes are not audio samples."""

from dataclasses import dataclass
from typing import Literal

from ..errors import InputError

# Keyed by format tag and stored bits per sample. No fallback to a guessed codec.
_ENCODINGS = {
    (1, 8): ("PCM_U8", "pcm_u8"),
    (1, 16): ("PCM_16", "pcm_s16"),
    (1, 24): ("PCM_24", "pcm_s24"),
    (1, 32): ("PCM_32", "pcm_s32"),
    (3, 32): ("FLOAT", "pcm_f32"),
    (3, 64): ("DOUBLE", "pcm_f64"),
    (6, 8): ("ALAW", "pcm_alaw"),
    (7, 8): ("ULAW", "pcm_mulaw"),
}


@dataclass(frozen=True, slots=True)
class Wave:
    format: str
    subtype: str
    codec: str
    rate: int
    channels: int
    width: int
    offset: int
    frames: int


def parse(data: bytes) -> Wave | None:
    if data[:4] not in (b"RIFF", b"RIFX") or data[8:12] != b"WAVE":
        return None
    order: Literal["little", "big"] = "little" if data[:4] == b"RIFF" else "big"
    end = 8 + int.from_bytes(data[4:8], order)
    if not 12 <= end <= len(data):
        raise InputError("Invalid WAVE container size")

    fmt = b""
    size = offset = 0
    pos = 12
    while pos < end:
        start = pos + 8
        if start > end:
            raise InputError("Incomplete WAVE chunk header")
        name = data[pos : pos + 4]
        length = int.from_bytes(data[pos + 4 : start], order)
        if start + length > end:
            raise InputError("WAVE chunk exceeds container")
        if name == b"fmt ":
            if fmt or length < 16:
                raise InputError("Invalid WAVE format block")
            fmt = data[start : start + min(length, 40)]
        elif name == b"data":
            if offset:
                raise InputError("Multiple WAVE payloads")
            offset, size = start, length
        pos = start + length + (length & 1)

    if not fmt or not size:
        raise InputError("Missing WAVE format or samples")
    tag = int.from_bytes(fmt[:2], order)
    channels = int.from_bytes(fmt[2:4], order)
    rate = int.from_bytes(fmt[4:8], order)
    width = int.from_bytes(fmt[12:14], order)
    bits = int.from_bytes(fmt[14:16], order)
    extensible = tag == 0xFFFE
    if extensible:
        if (
            len(fmt) < 40
            or int.from_bytes(fmt[16:18], order) < 22
            or fmt[28:40] != bytes.fromhex("00001000800000aa00389b71")
        ):
            raise InputError("Invalid WAVE extensible format")
        tag = int.from_bytes(fmt[24:28], order)
    encoding = _ENCODINGS.get((tag, bits))
    if encoding is None:
        raise InputError("Unsupported WAVE sample encoding")
    if not width or width != channels * (bits // 8) or size % width:
        raise InputError("Invalid WAVE frame alignment")
    subtype, codec = encoding
    if bits > 8:
        codec += "le" if order == "little" else "be"
    return Wave(
        "WAVEX" if extensible else "WAV",
        subtype,
        codec,
        rate,
        channels,
        width,
        offset,
        size // width,
    )
