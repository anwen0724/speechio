"""Values shared by lookup, adapters and instance management."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..asr.contracts import RecognitionSupport
from ..errors import UnsupportedError
from ..tts.contracts import SynthesisSupport, VoxCPMOptions
from ..tts.voice.contracts import VoiceData, VoiceReference, VoiceSupport, check_conditions


@dataclass(frozen=True, slots=True)
class ModelSupport:
    """Supported features, not a guarantee of local resource availability."""

    model_id: str
    library: str
    devices: tuple[str, ...]
    recognition: RecognitionSupport | None = None
    synthesis: SynthesisSupport | None = None
    voice: VoiceSupport | None = None

    def check_synthesis(
        self,
        *,
        voice: VoiceData | None = None,
        reference: VoiceReference | None = None,
        description: str | None = None,
        instruction: str | None = None,
        options: VoxCPMOptions | None = None,
    ) -> None:
        """Check a combination before choosing text, reading files or loading weights."""
        if self.synthesis is None:
            raise UnsupportedError(f"{self.model_id}: synthesis is not supported")
        instruction = self.synthesis.check_controls(self.model_id, instruction, options)
        check_conditions(
            self.voice,
            self.model_id,
            creating=False,
            voice=voice,
            reference=reference,
            description=description,
            instruction=instruction,
        )

    def check_voice_creation(
        self,
        *,
        reference: VoiceReference | None = None,
        description: str | None = None,
    ) -> None:
        """Check independent creation, not whether synthesis can use the same inputs."""
        check_conditions(
            self.voice,
            self.model_id,
            creating=True,
            voice=None,
            reference=reference,
            description=description,
            instruction=None,
        )


@dataclass(frozen=True, slots=True)
class Settings:
    directory: Path
    device: str


class Backend(Protocol):
    def load(self, settings: Settings) -> None: ...
    def close(self) -> None: ...
