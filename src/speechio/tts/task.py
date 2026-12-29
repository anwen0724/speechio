"""Synthesis admission and delivery of one complete recording."""

import numpy as np

from .._runtime.lifecycle import Instance, check_available
from ..audio import Audio
from ..errors import InputError, ResultError, UnsupportedError
from ..voice import VoiceClone, VoiceData, VoiceDesign
from ..voice import task as voices
from .contracts import Synthesizer, VoxCPMOptions


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise InputError("Expected non-empty text without null characters")
    return " ".join(value.split())


def run(
    instance: Instance,
    text: str,
    voice: VoiceClone | VoiceData | VoiceDesign | None,
    instruction: str | None,
    options: VoxCPMOptions | None,
) -> Audio:
    check_available(instance.state, instance.capabilities.model_id)
    spec = instance.capabilities.synthesis
    if spec is None:
        raise UnsupportedError("The selected model does not support synthesis")
    text = _text(text)
    if instruction is not None:
        if not spec.instruction:
            raise UnsupportedError("Expression instructions are not supported")
        instruction = _text(instruction)
    if options is not None:
        if type(options) is not VoxCPMOptions:
            raise UnsupportedError("Expected VoxCPMOptions")
        low, high = spec.steps
        if type(options.steps) is not int or not low <= options.steps <= high:
            raise InputError(f"Expected {low}-{high} synthesis steps")
    description = _text(voice.description) if isinstance(voice, VoiceDesign) else None
    target = spec.prepare_target(text, description, instruction)
    selected = voices.prepare(instance, voice, instruction=instruction is not None)
    with instance.acquire() as engine:
        if not isinstance(engine, Synthesizer):
            raise ResultError("Inconsistent synthesis support declaration")
        samples = engine.synthesize(target, selected, options)
        if samples.ndim != 1 or not samples.any() or not np.isfinite(samples).all():
            raise ResultError("Invalid or silent synthesis result")
        try:
            return Audio.from_samples(samples, spec.sample_rate)
        except InputError:
            raise ResultError("Cannot represent synthesized samples as audio") from None
