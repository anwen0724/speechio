"""Portable voice features. Parsing metadata never imports a model or runs payload code."""

from dataclasses import dataclass, field
from pathlib import Path
from zlib import crc32

from ..._files import read_bytes, save_bytes
from ...errors import CompatibilityError

_MAGIC = b"SIOV\x01"
_LIMIT = 1 << 20


def _check(data: bytes) -> bytes:
    # Detect accidental changes to feature values, even when shapes are intact.
    # This is not an authentication mechanism.
    return crc32(data).to_bytes(4, "little")


@dataclass(frozen=True, slots=True, init=False)
class VoiceData:
    """Reusable, sensitive voice data. Load from exported bytes or a local file."""

    model_id: str
    codec: str
    data: bytes = field(repr=False)

    def __init__(self, source: bytes | str | Path) -> None:
        data = read_bytes(source, _LIMIT)
        if not data.startswith(_MAGIC):
            raise CompatibilityError("Expected SpeechIO voice data version 1")
        if _check(data[:-4]) != data[-4:]:
            raise CompatibilityError("Damaged voice data")
        fields = data[len(_MAGIC) : -4].split(b"\0", 2)
        if len(fields) != 3 or not fields[2]:
            raise CompatibilityError("Incomplete voice data")
        for key, value in zip(("model_id", "codec"), fields[:2], strict=True):
            if not 1 <= len(value) <= 128 or not all(33 <= char <= 126 for char in value):
                raise CompatibilityError("Invalid voice metadata")
            object.__setattr__(self, key, value.decode("ascii"))
        object.__setattr__(self, "data", data)

    def save(self, path: str | Path) -> None:
        """Save the complete envelope, not just an instance-local reference."""
        save_bytes(path, self.data)


def pack(model_id: str, codec: str, payload: bytes) -> VoiceData:
    body = _MAGIC + b"\0".join([model_id.encode("ascii"), codec.encode("ascii"), payload])
    return VoiceData(body + _check(body))


def payload(voice: VoiceData) -> bytes:
    return voice.data[len(_MAGIC) + len(voice.model_id) + len(voice.codec) + 2 : -4]
