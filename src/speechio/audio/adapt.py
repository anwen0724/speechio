"""Conversion for model inputs, not independent audio editing operations."""

import numpy as np
from numpy.typing import NDArray

from ..errors import DependencyError, InputError
from . import Audio


def mono_samples(audio: Audio, rate: int, *, mix_down: bool) -> NDArray[np.float32]:
    if type(mix_down) is not bool or (audio.channels > 1 and not mix_down):
        raise InputError("Multi-channel audio requires explicit mix_down=True")
    frames = audio.samples()
    # Check each representation before passing it on, independent of the host's
    # NumPy error policy. Tiny finite samples may round to zero in float32.
    with np.errstate(all="ignore"):
        mono = frames[:, 0] if audio.channels == 1 else frames.mean(axis=1)
        if audio.channels > 1 and not np.isfinite(mono).all():
            raise InputError("Cannot mix audio into finite samples")
        if audio.sample_rate != rate:
            try:
                import soxr
            except (ImportError, OSError):
                raise DependencyError("Install soxr for local model resampling") from None
            mono = soxr.resample(mono, audio.sample_rate, rate, quality="HQ")
            if not len(mono) or not np.isfinite(mono).all():
                raise InputError("Cannot resample audio at the model's input rate")
        result = np.ascontiguousarray(mono, dtype=np.float32)
    if not np.isfinite(result).all():
        raise InputError("Audio cannot be represented at the model's input rate")
    return result
