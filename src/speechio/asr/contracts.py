"""Common meanings of transcription and timing data."""

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class RecognitionSupport:
    languages: tuple[str, ...]
    sample_rate: int
    min_seconds: float
    max_seconds: float
    time_units: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TimeSpan:
    """A model-aligned unit relative to the start of the input recording."""

    text: str = field(repr=False)
    start_ms: int
    end_ms: int


@dataclass(frozen=True, slots=True)
class Recognition:
    text: str = field(repr=False)
    language: str | None
    timestamps: tuple[TimeSpan, ...] | None = field(repr=False)
    time_unit: str | None
    time_source: str | None

    @property
    def has_speech(self) -> bool:
        return bool(self.text)


@runtime_checkable
class Recognizer(Protocol):
    def recognize(
        self, samples: NDArray[np.float32], language: str, timestamps: str | None, duration_ms: int
    ) -> Recognition: ...
