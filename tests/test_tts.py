"""Single-utterance synthesis, per-call options and SDK failure semantics."""

import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from speechio import LocalModel, State, VoxCPMOptions, support, synthesize
from speechio.errors import ClosedError, ExecutionError, InputError, ResultError, UnsupportedError

MODEL = "OpenBMB/VoxCPM2"


def test_model_declaration_and_task_boundary(tmp_path: Path) -> None:
    spec = support(MODEL)
    assert not spec.recognition and spec.synthesis and spec.voice
    assert spec.synthesis.sample_rate == 48000 and spec.voice.design
    assert spec.voice.direct == ("unspecified", "design", "reference", "with_text")
    assert spec.voice.creation == ("reference", "with_text")
    assert not spec.voice.presets and not spec.voice.instruction_with_text
    assert json.loads(json.dumps(asdict(spec)))["voice"]["design"] is True
    assert spec.synthesis.steps == (4, 20) and spec.synthesis.default_steps == 10
    with pytest.raises(UnsupportedError):
        synthesize("test", model=LocalModel("iic/SenseVoiceSmall", tmp_path))


def test_each_request_has_its_own_controls_and_audio(tmp_path: Path, speaker) -> None:
    with LocalModel(MODEL, tmp_path).open() as instance:
        first = synthesize(
            "First\nline",
            model=instance,
            description=" warm\n voice ",
            instruction="  very\tquiet ",
            options=VoxCPMOptions(steps=4),
        )
        speaker.samples.fill(0.25)
        second = synthesize("Next", model=instance)
        assert instance.state is State.READY
    assert first.sample_rate == 48000 and first.channels == 1 and first.duration == 0.16
    assert first.subtype == "FLOAT" and first.samples()[0] == 1
    assert second.samples()[0] == 0.25 and instance.state is State.CLOSED
    special, normal = speaker.requests
    assert special["target_text"] == "(warm voice, very quiet)First line"
    assert special["inference_timesteps"] == 4 and not special["retry_badcase"]
    assert normal["target_text"] == "Next" and normal["prompt_cache"] is None
    assert normal["inference_timesteps"] == 10


@pytest.mark.parametrize("bad", ["", "   ", "\0", "a<|audio_start|>", "a" * 2001, "\ud800"])
def test_invalid_text_never_generates(tmp_path: Path, speaker, bad: str) -> None:
    with LocalModel(MODEL, tmp_path).open() as instance:
        with pytest.raises(InputError):
            synthesize(bad, model=instance)
        assert not speaker.requests
        synthesize("ok", model=instance, instruction="calm")
        assert speaker.requests[0]["target_text"] == "(calm)ok"


def test_static_limits_precede_loading(tmp_path: Path, speaker) -> None:
    with LocalModel(MODEL, tmp_path).open() as instance:
        for text, description in [
            ("ok", "(private)"),
            ("ok", "bad<|"),
            ("ok", "\ud800"),
            ("x" * 8190, "x"),
            ("<|", "ok"),
        ]:
            with pytest.raises(InputError):
                synthesize(text, description=description, model=instance)
            assert instance.state is State.IDLE
    assert not speaker.requests


def test_count_tokens_after_composing_controls(tmp_path: Path, speaker) -> None:
    with LocalModel(MODEL, tmp_path).open() as instance:
        synthesize("a" * 1997, description="b", model=instance)
        with pytest.raises(InputError):
            synthesize("a" * 1998, description="b", model=instance)
        # Real token counts need not equal character counts.
        speaker.text_tokenizer = lambda value: ["word"]
        synthesize("a" * 8189, description="b", model=instance)
        assert len(speaker.requests[-1]["target_text"]) == 8192
        assert len(speaker.requests) == 2


def test_malformed_response_is_not_an_execution_failure(tmp_path: Path, speaker) -> None:
    with LocalModel(MODEL, tmp_path).open() as instance:
        original = speaker.generate_with_prompt_cache
        for response in [
            None,
            (),
            (None, None, np.empty((1, 4, 64))),
            (None, None, None),
            (None, None, np.array(1)),
        ]:
            speaker.generate_with_prompt_cache = lambda value=response, **kwargs: value
            with pytest.raises(ResultError):
                synthesize("ok", model=instance)
            assert instance.state is State.READY
        speaker.generate_with_prompt_cache = original
        assert synthesize("ok", model=instance).frames == 7680


@pytest.mark.parametrize("shape", [(1,), (1, 0, 64), (1, 4, 63), (1, 4, 64, 1)])
def test_bad_generation_shape_with_valid_waveform(tmp_path: Path, speaker, shape) -> None:
    original = speaker.generate_with_prompt_cache

    def invalid(**kwargs):
        wav, tokens, _ = original(**kwargs)
        return wav, tokens, np.zeros(shape, dtype=np.float32)

    with LocalModel(MODEL, tmp_path).open() as instance:
        speaker.generate_with_prompt_cache = invalid
        with pytest.raises(ResultError):
            synthesize("test", model=instance)
        assert len(speaker.requests) == 1 and instance.state is State.READY
        speaker.generate_with_prompt_cache = original
        assert synthesize("ok", model=instance).frames == 7680


def test_invalid_converted_waveform_is_recoverable(tmp_path: Path, speaker) -> None:
    original = speaker.generate_with_prompt_cache
    wav = Mock(shape=(1, 7680))
    wav.squeeze.return_value.cpu.return_value.numpy.return_value = None
    invalid = Mock(return_value=(wav, None, np.zeros((1, 4, 64), dtype=np.float32)))
    with LocalModel(MODEL, tmp_path).open() as instance:
        speaker.generate_with_prompt_cache = invalid
        with pytest.raises(ResultError):
            synthesize("test", model=instance)
        assert invalid.call_count == 1 and instance.state is State.READY
        speaker.generate_with_prompt_cache = original
        assert synthesize("ok", model=instance).frames == 7680


def test_invalid_controls(tmp_path: Path, speaker) -> None:
    with LocalModel(MODEL, tmp_path).open() as instance:
        for steps in (3, 21, True):
            with pytest.raises(InputError):
                synthesize("ok", model=instance, options=VoxCPMOptions(steps=steps))
        assert instance.state is State.IDLE
        for instruction in ("  ", "(quote)"):
            with pytest.raises(InputError):
                synthesize("ok", model=instance, instruction=instruction)
        assert not speaker.requests


def test_reject_incomplete_or_invalid_response(tmp_path: Path, speaker) -> None:
    with LocalModel(MODEL, tmp_path).open() as instance:
        speaker.count = 16
        with pytest.raises(ResultError, match="limit"):
            synthesize("x", model=instance)
        speaker.count = 2
        with pytest.raises(ResultError, match="incomplete"):
            synthesize("ok", model=instance)
        speaker.count = 1
        for bad in (np.nan, 0.0):
            speaker.samples.fill(bad)
            with pytest.raises(ResultError):
                synthesize("ok", model=instance)
        speaker.samples.fill(0.2)
        assert synthesize("ok", model=instance).frames == 7680


def test_inference_failure_is_not_retried(tmp_path: Path, speaker) -> None:
    speaker.fail = True
    with LocalModel(MODEL, tmp_path).open() as instance:
        with pytest.raises(ExecutionError) as error:
            synthesize("sensitive text", model=instance)
        assert "sensitive" not in str(error.value) and instance.state == State.FAILED
        with pytest.raises(ClosedError):
            synthesize("ok", model=instance)
    assert len(speaker.requests) == 1
