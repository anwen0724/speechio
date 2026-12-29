"""Prepare admitted recordings and create portable voice data."""

from ..._runtime.lifecycle import Instance, check_available
from ...audio import Audio
from ...audio.adapt import mono_samples
from ...errors import DependencyError, InputError, ResultError
from .._text import normalize
from .contracts import Reference, VoiceCreator, VoiceReference, VoiceSupport
from .data import VoiceData


def prepare(instance: Instance, reference: VoiceReference | None) -> Reference | None:
    """Read only after checking all known constraints, without acquiring a lease."""
    if reference is None:
        return None
    spec = instance.capabilities.voice
    if spec is None:
        raise ResultError("Missing reference support declaration")
    source = reference.audio
    audio = source if isinstance(source, Audio) else Audio(source)
    if not spec.min_seconds <= audio.duration <= spec.max_seconds:
        raise InputError(
            f"Expected {spec.min_seconds}-{spec.max_seconds} seconds of reference audio"
        )
    try:
        mono = mono_samples(audio, spec.sample_rate, mix_down=reference.mix_down)
    except DependencyError as exc:
        raise DependencyError(f"{instance.capabilities.model_id} (local): {exc}") from exc
    if not mono.any():
        raise InputError("Reference audio is silent")
    text = None if reference.text is None else normalize(reference.text, "reference text")
    return Reference(Audio.from_samples(mono, spec.sample_rate), text)


def create(
    instance: Instance, reference: VoiceReference | None, description: str | None
) -> VoiceData:
    info = instance.capabilities
    check_available(instance.state, info.model_id)
    info.check_voice_creation(reference=reference, description=description)
    spec = info.voice
    if spec is None:
        raise ResultError("Missing voice support declaration")
    if description is not None:
        description = normalize(description, "voice description")
    prepared = prepare(instance, reference)
    with instance.acquire() as engine:
        if not isinstance(engine, VoiceCreator):
            raise ResultError("Inconsistent voice support declaration")
        data = engine.create_voice(reference=prepared, description=description)
        return _checked_data(data, info.model_id, spec.created_codec(reference, description), spec)


def _checked_data(data: object, model_id: str, codec: str, spec: VoiceSupport) -> VoiceData:
    if (
        not isinstance(data, VoiceData)
        or data.model_id != model_id
        or data.codec != codec
        or not spec.accepts_codec(data.codec)
    ):
        raise ResultError("Incompatible voice data returned")
    return data
