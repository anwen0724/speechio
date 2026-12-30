"""Independent, in-memory audio. Durations are in seconds, rates in Hz."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import numpy as np
from numpy.typing import NDArray

from .._files import read_bytes, save_bytes
from ..errors import InputError

__all__ = ["Audio", "AudioSource"]

type AudioSource = Audio | str | Path | bytes

_MAX_BYTES = 64 * 1024 * 1024
_MAX_SAMPLES = 16_000_000


def _is_array(value: object) -> bool:
    return isinstance(value, np.ndarray)


@dataclass(frozen=True, slots=True, init=False)
class Audio:
    """Snapshot of an encoded recording. Saving it never implicitly transcodes it."""

    data: bytes = field(repr=False)
    format: str
    subtype: str
    sample_rate: int
    channels: int
    frames: int

    def __init__(self, source: str | Path | bytes) -> None:
        data = read_bytes(source, _MAX_BYTES)
        from ._codec import inspect

        info = inspect(data, _MAX_SAMPLES)
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "format", info.format)
        object.__setattr__(self, "subtype", info.subtype)
        object.__setattr__(self, "sample_rate", info.rate)
        object.__setattr__(self, "channels", info.channels)
        object.__setattr__(self, "frames", info.frames)

    @classmethod
    def from_samples(cls, samples: NDArray[np.float32 | np.float64], sample_rate: int) -> Self:
        """Encode finite float32/64 samples, shaped (frames,) or (frames, channels)."""
        if not _is_array(samples) or np.ma.isMaskedArray(samples):
            raise InputError("Expected a NumPy array without a mask")
        samples = np.asarray(samples)
        if samples.ndim not in (1, 2):
            raise InputError("Expected a vector or a frame-by-channel NumPy array")
        from ._codec import check_shape, encode

        check_shape(
            sample_rate, len(samples), 1 if samples.ndim == 1 else samples.shape[1], _MAX_SAMPLES
        )
        if samples.dtype.kind != "f" or samples.itemsize not in (4, 8):
            raise InputError("Expected float32 or float64 samples")
        # Header size varies. The constructor checks the final encoded length.
        if samples.nbytes >= _MAX_BYTES or not np.isfinite(samples).all():
            raise InputError("Sample data is too large for WAV or contains non-finite values")
        return cls(encode(samples, sample_rate))

    @property
    def duration(self) -> float:
        return self.frames / self.sample_rate

    def samples(self) -> NDArray[np.float64]:
        """Decode an independent float64 array, one row per frame, even for mono."""
        from ._codec import decode

        return decode(self.data, self.format, self.frames, self.channels)

    def save(self, path: str | Path) -> None:
        """Write the original encoded bytes; replace the destination on success."""
        save_bytes(path, self.data)
