"""Recognition admission and result guarantees."""

from .._runtime.lifecycle import Instance
from ..audio import Audio, AudioSource
from ..audio.adapt import mono_samples
from ..errors import InputError, ResultError, UnsupportedError
from .contracts import Recognition, Recognizer


def run(
    instance: Instance,
    source: AudioSource,
    language: str,
    timestamps: str | None,
    mix_down: bool,
) -> Recognition:
    spec = instance.capabilities.recognition
    if spec is None:
        raise UnsupportedError("The selected model does not support recognition")
    if language not in spec.languages:
        raise UnsupportedError(f"Available recognition languages: {spec.languages}")
    if timestamps is not None and timestamps not in spec.time_units:
        raise UnsupportedError(f"Available timestamp units: {spec.time_units}")
    audio = source if isinstance(source, Audio) else Audio(source)
    if not spec.min_seconds <= audio.duration <= spec.max_seconds:
        raise InputError(f"Expected {spec.min_seconds}-{spec.max_seconds} seconds of audio")
    samples = mono_samples(audio, spec.sample_rate, mix_down=mix_down)
    duration_ms = audio.frames * 1000 // audio.sample_rate
    with instance.acquire() as engine:
        if not isinstance(engine, Recognizer):
            raise ResultError("Inconsistent recognition support declaration")
        # The model can hallucinate speech on digital zero. This is an exact
        # signal check, not an amplitude threshold or a VAD pass.
        if not samples.any():
            if timestamps is None:
                return Recognition("", None, None, None, None)
            return Recognition("", None, (), timestamps, "digital silence")
        result = engine.recognize(samples, language, timestamps, duration_ms)
    if timestamps is not None:
        _check_timing(result, timestamps, duration_ms)
    return result


def _check_timing(result: Recognition, unit: str, duration_ms: int) -> None:
    spans = result.timestamps
    if spans is None or result.time_unit != unit or not result.time_source:
        raise ResultError("Missing requested timing data")
    previous = 0
    for span in spans:
        if not span.text or not (previous <= span.start_ms < span.end_ms <= duration_ms):
            raise ResultError("Invalid time range for recognized text")
        previous = span.end_ms
    if "".join("".join(t.text for t in spans).split()) != "".join(result.text.split()):
        raise ResultError("Timed units do not match the transcript")
