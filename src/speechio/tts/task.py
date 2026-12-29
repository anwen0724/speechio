"""Synthesis admission and delivery of one complete recording."""

import numpy as np

from .._runtime.lifecycle import Instance, check_available
from ..audio import Audio
from ..errors import InputError, ResultError
from ._text import normalize
from .contracts import Synthesizer, VoxCPMOptions
from .voice import VoiceData, VoiceReference
from .voice import task as voices


def run(
    instance: Instance,
    text: str,
    voice: VoiceData | None,
    reference: VoiceReference | None,
    description: str | None,
    instruction: str | None,
    options: VoxCPMOptions | None,
) -> Audio:
    info = instance.capabilities
    check_available(instance.state, info.model_id)
    text = normalize(text, "target text")
    info.check_synthesis(
        voice=voice,
        reference=reference,
        description=description,
        instruction=instruction,
        options=options,
    )
    spec = info.synthesis
    if spec is None:
        raise ResultError("Missing synthesis support declaration")
    if description is not None:
        description = normalize(description, "voice description")
    if instruction is not None:
        instruction = normalize(instruction, "instruction")
    target = spec.prepare_target(text, description, instruction)
    prepared = voices.prepare(instance, reference)
    with instance.acquire() as engine:
        if not isinstance(engine, Synthesizer):
            raise ResultError("Inconsistent synthesis support declaration")
        samples = engine.synthesize(target, voice=voice, reference=prepared, options=options)
        if samples.ndim != 1 or not samples.any() or not np.isfinite(samples).all():
            raise ResultError("Invalid or silent synthesis result")
        try:
            return Audio.from_samples(samples, spec.sample_rate)
        except InputError:
            raise ResultError("Cannot represent synthesized samples as audio") from None
