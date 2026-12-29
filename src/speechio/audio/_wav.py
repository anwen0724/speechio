"""Validate RIFF bounds independently of the decoder's tolerance for short input."""

from typing import Literal

from ..errors import InputError


def declared_frames(data: bytes) -> int | None:
    """Return the exact frame count only for fixed-width PCM or floating-point WAVE."""
    if data[:4] not in (b"RIFF", b"RIFX") or data[8:12] != b"WAVE":
        return None
    order: Literal["little", "big"] = "little" if data[:4] == b"RIFF" else "big"
    end = 8 + int.from_bytes(data[4:8], order)
    if not 12 <= end <= len(data):
        raise InputError("Invalid WAVE container size")

    width = None
    size = None
    offset = 12
    while offset < end:
        if offset + 8 > end:
            raise InputError("Incomplete WAVE chunk header")
        name = data[offset : offset + 4]
        length = int.from_bytes(data[offset + 4 : offset + 8], order)
        start = offset + 8
        if start + length > end:
            raise InputError("WAVE chunk exceeds container")
        if name == b"fmt ":
            width = _frame_width(data[start : start + min(length, 40)], order)
        elif name == b"data":
            size = length
        # A final odd-sized payload may end at EOF. Padding is never a sample.
        offset = start + length + (length & 1)

    if not size:
        raise InputError("Missing or empty WAVE data")
    if width is None:
        return None
    frames, remainder = divmod(size, width)
    if remainder:
        raise InputError("Incomplete WAVE sample frame")
    return frames


def _frame_width(fmt: bytes, order: Literal["little", "big"]) -> int | None:
    if len(fmt) < 16:
        raise InputError("Incomplete WAVE format")
    encoding = int.from_bytes(fmt[:2], order)
    if encoding == 0xFFFE:  # WAVEFORMATEXTENSIBLE stores the subtype in a GUID.
        if len(fmt) < 40:
            raise InputError("Incomplete extensible WAVE format")
        encoding = int.from_bytes(fmt[24:28], order)
    if encoding not in (1, 3):  # Compressed block sizes are not sample frame sizes.
        return None
    channels = int.from_bytes(fmt[2:4], order)
    alignment = int.from_bytes(fmt[12:14], order)
    bits = int.from_bytes(fmt[14:16], order)
    if not alignment or alignment != channels * ((bits + 7) // 8):
        raise InputError("Invalid WAVE frame alignment")
    return alignment
