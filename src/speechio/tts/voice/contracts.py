"""Voice selection, preparation and feature extraction contracts."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

from ...audio import Audio, AudioSource
from .data import VoiceData as VoiceData


@dataclass(frozen=True, slots=True, repr=False)
class VoiceClone:
    reference_audio: AudioSource
    reference_text: str | None = None
    mix_down: bool = False


@dataclass(frozen=True, slots=True, repr=False)
class VoiceDesign:
    description: str


type VoiceCondition = Literal["unspecified", "design", "reference", "with_text"]


@dataclass(frozen=True, slots=True)
class VoiceSupport(ABC):
    direct: tuple[VoiceCondition, ...]
    creation: tuple[VoiceCondition, ...]
    presets: tuple[str, ...]
    sample_rate: int
    min_seconds: float
    max_seconds: float
    reference_codec: str
    with_text_codec: str
    instruction_with_text: bool
    design: bool = field(init=False)

    def __post_init__(self) -> None:
        # Preserve the original field in both attribute and dataclass views.
        object.__setattr__(self, "design", "design" in self.direct)

    @staticmethod
    @abstractmethod
    def check_reference(text: str) -> None: ...


@dataclass(frozen=True, slots=True, repr=False)
class Reference:
    audio: Audio
    text: str | None


type PreparedVoice = Reference | VoiceDesign | VoiceData | None


@runtime_checkable
class VoiceCreator(Protocol):
    def create_voice(self, reference: Reference) -> VoiceData: ...
