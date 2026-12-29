"""Independent, in-memory audio. Durations are in seconds, rates in Hz."""

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from .._files import read_bytes, save_bytes
from ..errors import InputError
from ._wav import declared_frames

__all__ = ["Audio", "AudioSource"]

type AudioSource = Audio | str | Path | bytes

_MAX_BYTES = 64 * 1024 * 1024
_MAX_SAMPLES = 16_000_000


def _check_shape(rate: int, frames: int, channels: int) -> None:
    if type(rate) is not int or not 1 <= rate <= 192_000:
        raise InputError("Expected a sample rate of 1-192000 Hz")
    if not (1 <= channels <= 8 and frames > 0 and frames * channels <= _MAX_SAMPLES):
        raise InputError("Expected 1-8 channels and 1-16000000 samples in total")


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
        expected = declared_frames(data)
        try:
            with sf.SoundFile(io.BytesIO(data)) as stream:
                container = stream.format
                if container not in {"WAV", "WAVEX", "FLAC", "MP3"}:
                    raise InputError("Expected WAV, FLAC or MP3 audio")
                _check_shape(stream.samplerate, stream.frames, stream.channels)
                if expected is not None and expected != stream.frames:
                    raise InputError("WAVE frame count disagrees with the audio data")
                object.__setattr__(self, "data", data)
                object.__setattr__(self, "format", container)
                object.__setattr__(self, "subtype", stream.subtype)
                object.__setattr__(self, "sample_rate", stream.samplerate)
                object.__setattr__(self, "channels", stream.channels)
                object.__setattr__(self, "frames", stream.frames)
        except (sf.SoundFileError, ValueError, OverflowError):
            raise InputError("Cannot read audio header; expected WAV, FLAC or MP3") from None

    @classmethod
    def from_samples(cls, samples: NDArray[np.float32 | np.float64], sample_rate: int) -> Self:
        """Encode finite float32/64 samples, shaped (frames,) or (frames, channels)."""
        if not _is_array(samples) or np.ma.isMaskedArray(samples):
            raise InputError("Expected a NumPy array without a mask")
        samples = np.asarray(samples)
        if samples.ndim not in (1, 2):
            raise InputError("Expected a vector or a frame-by-channel NumPy array")
        _check_shape(sample_rate, len(samples), 1 if samples.ndim == 1 else samples.shape[1])
        if samples.dtype.kind != "f" or samples.itemsize not in (4, 8):
            raise InputError("Expected float32 or float64 samples")
        # Header size varies. The constructor checks the final encoded length.
        if samples.nbytes >= _MAX_BYTES or not np.isfinite(samples).all():
            raise InputError("Sample data is too large for WAV or contains non-finite values")
        buffer = io.BytesIO()
        # libsndfile expects native byte order, including for views of external buffers.
        if not samples.dtype.isnative:
            samples = samples.astype(samples.dtype.newbyteorder("="))
        subtype = "FLOAT" if samples.itemsize == 4 else "DOUBLE"
        try:
            sf.write(buffer, samples, sample_rate, format="WAV", subtype=subtype)
        except (sf.SoundFileError, ValueError, OverflowError):
            raise InputError("Cannot encode WAV samples") from None
        return cls(buffer.getvalue())

    @property
    def duration(self) -> float:
        return self.frames / self.sample_rate

    def samples(self) -> NDArray[np.float64]:
        """Decode an independent float64 array, one row per frame, even for mono."""
        try:
            with sf.SoundFile(io.BytesIO(self.data)) as stream:
                values = stream.read(self.frames, dtype="float64", always_2d=True)
        except (sf.SoundFileError, ValueError, OverflowError):
            raise InputError("Cannot decode audio") from None
        if values.shape != (self.frames, self.channels) or not np.isfinite(values).all():
            raise InputError("Incomplete audio or non-finite samples")
        return values

    def save(self, path: str | Path) -> None:
        """Write the original encoded bytes; replace the destination on success."""
        save_bytes(path, self.data)
