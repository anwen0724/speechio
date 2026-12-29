"""Public task signatures. Configuration owns a one-shot instance; callers own open ones."""

from ._runtime.create import LocalModel, using
from ._runtime.lifecycle import Instance, model_boundary
from .asr import Recognition
from .asr import task as asr
from .audio import Audio, AudioSource
from .tts import VoxCPMOptions
from .tts import task as tts
from .tts.voice import VoiceData, VoiceReference
from .tts.voice import task as voices


@model_boundary
def recognize(
    audio: AudioSource,
    *,
    model: LocalModel | Instance,
    language: str = "auto",
    timestamps: str | None = None,
    mix_down: bool = False,
) -> Recognition:
    """Transcribe one complete recording. Request timestamps="token" for aligned units."""
    with using(model) as instance:
        return asr.run(instance, audio, language, timestamps, mix_down)


@model_boundary
def synthesize(
    text: str,
    *,
    model: LocalModel | Instance,
    voice: VoiceData | None = None,
    reference: VoiceReference | None = None,
    description: str | None = None,
    instruction: str | None = None,
    options: VoxCPMOptions | None = None,
) -> Audio:
    """Speak one complete text, optionally selecting a voice and an expression."""
    with using(model) as instance:
        return tts.run(instance, text, voice, reference, description, instruction, options)


@model_boundary
def create_voice(
    *,
    model: LocalModel | Instance,
    reference: VoiceReference | None = None,
    description: str | None = None,
) -> VoiceData:
    """Create reusable data from conditions supported by the selected model."""
    with using(model) as instance:
        return voices.create(instance, reference, description)
