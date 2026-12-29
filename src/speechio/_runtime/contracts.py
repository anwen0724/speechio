"""Values shared by lookup, adapters and instance management."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..asr.contracts import RecognitionSupport
from ..tts.contracts import SynthesisSupport
from ..tts.voice.contracts import VoiceSupport


@dataclass(frozen=True, slots=True)
class ModelSupport:
    """Supported features, not a guarantee of local resource availability."""

    model_id: str
    library: str
    devices: tuple[str, ...]
    recognition: RecognitionSupport | None = None
    synthesis: SynthesisSupport | None = None
    voice: VoiceSupport | None = None


@dataclass(frozen=True, slots=True)
class Settings:
    directory: Path
    device: str


class Backend(Protocol):
    def load(self, settings: Settings) -> None: ...
    def close(self) -> None: ...
