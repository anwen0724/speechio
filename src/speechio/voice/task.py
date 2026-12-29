"""Rules shared by direct synthesis and explicit extraction."""

from .._runtime.lifecycle import Instance, check_available
from ..audio import Audio
from ..audio.adapt import mono_samples
from ..errors import CompatibilityError, DependencyError, InputError, ResultError, UnsupportedError
from .contracts import PreparedVoice, Reference, VoiceClone, VoiceCreator, VoiceDesign
from .data import VoiceData


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise InputError("Expected non-empty reference text")
    return " ".join(value.split())


def prepare(
    instance: Instance, voice: object, *, instruction: bool, creating: bool = False
) -> PreparedVoice:
    spec = instance.capabilities.voice
    if voice is None and (spec is None or "unspecified" in spec.direct):
        return None
    if spec is None:
        raise UnsupportedError("Selected model does not support voice creation")
    if isinstance(voice, VoiceDesign):
        if not spec.design:
            raise UnsupportedError("Selected model does not support voice design")
        return voice
    if isinstance(voice, VoiceData):
        if voice.model_id != instance.capabilities.model_id:
            raise CompatibilityError("Voice data belongs to a different model")
        if voice.codec not in (spec.reference_codec, spec.with_text_codec):
            raise CompatibilityError("Voice data format unsupported by selected model")
        with_text = voice.codec == spec.with_text_codec
    elif isinstance(voice, VoiceClone):
        with_text = voice.reference_text is not None
        supported = spec.creation if creating else spec.direct
        if ("with_text" if with_text else "reference") not in supported:
            raise UnsupportedError("Selected cloning condition is not supported for this task")
    elif voice is None:
        raise UnsupportedError("Selected model requires a voice")
    else:
        raise InputError("Expected VoiceClone, VoiceDesign or VoiceData")

    if with_text and instruction and not spec.instruction_with_text:
        raise UnsupportedError("Cannot combine reference text and an expression instruction")
    if isinstance(voice, VoiceData):
        return voice
    text = _text(voice.reference_text) if with_text else None
    if text is not None:
        spec.check_reference(text)
    source = voice.reference_audio
    audio = source if isinstance(source, Audio) else Audio(source)
    if not spec.min_seconds <= audio.duration <= spec.max_seconds:
        raise InputError(
            f"Expected {spec.min_seconds}-{spec.max_seconds} seconds of reference audio"
        )
    try:
        mono = mono_samples(audio, spec.sample_rate, mix_down=voice.mix_down)
    except DependencyError as exc:
        raise DependencyError(f"{instance.capabilities.model_id} (local): {exc}") from exc
    if not mono.any():
        raise InputError("Reference audio is silent")
    return Reference(Audio.from_samples(mono, spec.sample_rate), text)


def create(instance: Instance, voice: object) -> VoiceData:
    check_available(instance.state, instance.capabilities.model_id)
    if not isinstance(voice, VoiceClone):
        raise UnsupportedError("Only cloning can produce reusable voice data")
    reference = prepare(instance, voice, instruction=False, creating=True)
    spec = instance.capabilities.voice
    if not isinstance(reference, Reference) or spec is None:
        raise UnsupportedError("Expected a clone reference")
    with instance.acquire() as engine:
        if not isinstance(engine, VoiceCreator):
            raise ResultError("Inconsistent voice support declaration")
        data = engine.create_voice(reference)
        expected = spec.reference_codec if reference.text is None else spec.with_text_codec
        if data.model_id != instance.capabilities.model_id or data.codec != expected:
            raise ResultError("Incompatible voice data returned")
        return data
