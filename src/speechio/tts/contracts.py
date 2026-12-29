"""Text-to-speech options, declared support and synthesis contract."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from ..voice.contracts import PreparedVoice


@dataclass(frozen=True, slots=True)
class VoxCPMOptions:
    """VoxCPM2 only: diffusion steps for a single call."""

    steps: int = 10


@dataclass(frozen=True, slots=True)
class SynthesisSupport(ABC):
    sample_rate: int
    instruction: bool
    max_tokens: int
    steps: tuple[int, int]
    default_steps: int

    @staticmethod
    @abstractmethod
    def prepare_target(text: str, description: str | None, instruction: str | None) -> str: ...


@runtime_checkable
class Synthesizer(Protocol):
    def synthesize(
        self,
        target: str,
        voice: PreparedVoice,
        options: VoxCPMOptions | None,
    ) -> NDArray[np.float32]: ...
