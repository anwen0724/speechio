"""Text-to-speech options, declared support and synthesis contract."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from ..errors import UnsupportedError
from ._text import normalize
from .voice.contracts import Reference, VoiceData


@dataclass(frozen=True, slots=True)
class VoxCPMOptions:
    """VoxCPM2 only: diffusion steps for a single call."""

    steps: int = 10


@dataclass(frozen=True, slots=True, repr=False)
class Target:
    """Native input: an adapter may keep controls separate or encode them into text."""

    text: str
    description: str | None = None
    instruction: str | None = None


@dataclass(frozen=True, slots=True)
class SynthesisSupport(ABC):
    sample_rate: int
    instruction: bool
    max_tokens: int
    steps: tuple[int, int] | None = None
    default_steps: int | None = None

    def check_controls(
        self, model_id: str, instruction: str | None, options: VoxCPMOptions | None
    ) -> str | None:
        if instruction is not None:
            instruction = normalize(instruction, "instruction")
            if not self.instruction:
                raise UnsupportedError(f"{model_id}: expression instructions are not supported")
        if options is not None:
            self.check_options(model_id, options)
        return instruction

    @abstractmethod
    def check_options(self, model_id: str, options: VoxCPMOptions) -> None: ...

    @staticmethod
    @abstractmethod
    def prepare_target(text: str, description: str | None, instruction: str | None) -> Target: ...


@runtime_checkable
class Synthesizer(Protocol):
    def synthesize(
        self,
        target: Target,
        *,
        voice: VoiceData | None,
        reference: Reference | None,
        options: VoxCPMOptions | None,
    ) -> NDArray[np.float32]: ...
