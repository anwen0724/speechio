"""Voice selection, preparation and feature extraction contracts."""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ..audio import Audio, AudioSource
from .data import VoiceData as VoiceData


@dataclass(frozen=True, slots=True, repr=False)
class VoiceClone:
    reference_audio: AudioSource
    reference_text: str | None = None
    mix_down: bool = False


@dataclass(frozen=True, slots=True, repr=False)
class VoiceDesign:
    description: str


@dataclass(frozen=True, slots=True)
class VoiceSupport:
    design: bool
    sample_rate: int
    min_seconds: float
    max_seconds: float
    reference_codec: str
    with_text_codec: str
    instruction_with_text: bool


@dataclass(frozen=True, slots=True, repr=False)
class Reference:
    audio: Audio
    text: str | None


type PreparedVoice = Reference | VoiceDesign | VoiceData | None


@runtime_checkable
class VoiceCreator(Protocol):
    def create_voice(self, reference: Reference) -> VoiceData: ...
