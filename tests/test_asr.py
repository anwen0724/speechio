"""Public behavior with a controlled inference boundary. Real models run separately."""

from pathlib import Path

import numpy as np
import pytest

from speechio import Audio, LocalModel, State, TimeSpan, recognize, support
from speechio._adapters import sensevoice
from speechio._runtime.contracts import Settings
from speechio.errors import (
    ClosedError,
    ConfigurationError,
    ExecutionError,
    InputError,
    ResultError,
    UnsupportedError,
)

MODEL = "iic/SenseVoiceSmall"
RESPONSE = {
    "text": "<|zh|><|NEUTRAL|><|Speech|><|withitn|>你好",
    "words": ["你", "好"],
    "timestamp": [[0, 90], [120, 200]],
}


@pytest.fixture
def config(tmp_path: Path) -> LocalModel:
    return LocalModel(MODEL, tmp_path)


@pytest.fixture
def audio() -> Audio:
    return Audio.from_samples(np.full(4800, 0.1), 24000)


def test_reusable_session_and_one_shot(
    config: LocalModel, audio: Audio, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    loads = []
    releases = []
    close = sensevoice.SenseVoice.close

    def load(settings: Settings):
        loads.append(settings)

        def infer(samples, language, timed):
            calls.append((samples.shape, language, timed))
            return [RESPONSE]

        return infer

    def release(self):
        releases.append(self)
        close(self)

    monkeypatch.setattr(sensevoice, "_load", load)
    monkeypatch.setattr(sensevoice.SenseVoice, "close", release)
    with config.open() as instance:
        assert instance.state is State.IDLE
        assert support(MODEL) == instance.capabilities
        first = recognize(audio.data, model=instance, language="zh", timestamps="token")
        assert instance.state is State.READY
        assert first.language == "zh" and first.has_speech
        assert first.timestamps == (TimeSpan("你", 0, 90), TimeSpan("好", 120, 200))
        second = recognize(audio, model=instance)
        assert second.timestamps is second.time_source is None
        assert second.text == first.text == "你好"
        assert len(loads) == 1 and not releases
    assert calls == [((3200,), "zh", True), ((3200,), "auto", False)]
    assert instance.state is State.CLOSED
    with pytest.raises(ClosedError):
        recognize(audio, model=instance)
    assert recognize(audio, model=config) == second
    assert len(loads) == len(releases) == 2
    assert releases[0] is not releases[1]


def test_reject_before_load(config: LocalModel, audio: Audio) -> None:
    # No model installed. A load would fail instead of returning the admission error.
    with config.open() as instance:
        for language in ("", "not-supported"):
            with pytest.raises(UnsupportedError):
                recognize(audio, model=instance, language=language)
        with pytest.raises(UnsupportedError):
            recognize(audio, model=instance, timestamps="word")
        for frames in (399, 480001):
            with pytest.raises(InputError):
                recognize(Audio.from_samples(np.zeros(frames), 16000), model=instance)
        assert instance.state is State.IDLE


def test_invalid_selection(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        support("not-installed")
    with pytest.raises(ConfigurationError):
        LocalModel(MODEL, tmp_path, device="other").open()
    with pytest.raises(ConfigurationError):
        LocalModel(MODEL, tmp_path / "absent").open()


@pytest.mark.parametrize(
    "reply",
    [
        [],
        [{}],
        [RESPONSE, RESPONSE],
        [{"text": ""}],
        [{"text": "<|zh|>"}],
        [{"text": "你好"}],
        [dict(RESPONSE, words=["other", "text"])],
        [dict(RESPONSE, timestamp=[[0, 10]])],
        [dict(RESPONSE, timestamp=[[False, 1], [5, 6]])],
        [dict(RESPONSE, timestamp=[[10, 150], [140, 160]])],
        [dict(RESPONSE, timestamp=[[10, 90], [100, 210]])],
    ],
)
def test_malformed_result_is_not_silence(
    reply: object, config: LocalModel, audio: Audio, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sensevoice, "_load", lambda settings: lambda *args: reply)
    with config.open() as instance:
        with pytest.raises(ResultError):
            recognize(audio, model=instance, timestamps="token")
        assert instance.state is State.READY


def test_explicit_no_speech_and_digital_silence(
    config: LocalModel, audio: Audio, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def infer(*args):
        calls.append(1)
        return [{"text": "<|nospeech|><|NEUTRAL|><|Event_UNK|><|withitn|>"}]

    monkeypatch.setattr(sensevoice, "_load", lambda settings: infer)
    with config.open() as instance:
        for recording in (Audio.from_samples(np.zeros(16000), 16000), audio):
            result = recognize(recording, model=instance, timestamps="token")
            assert not result.has_speech and result.text == "" and result.timestamps == ()
    assert calls == [1]


def test_partial_final_frame_is_bounded_by_original_recording(
    config: LocalModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    response = [dict(RESPONSE, timestamp=[[0, 120], [120, 5970]])]
    monkeypatch.setattr(sensevoice, "_load", lambda settings: lambda *args: response)
    result = recognize(
        Audio.from_samples(np.full(286360, 0.1), 48000), model=config, timestamps="token"
    )
    assert result.timestamps == (TimeSpan("你", 0, 120), TimeSpan("好", 120, 5965))


def test_inference_failure_is_safe_and_terminal(
    config: LocalModel, audio: Audio, monkeypatch: pytest.MonkeyPatch
) -> None:
    def infer(*args):
        raise RuntimeError("sensitive")

    monkeypatch.setattr(sensevoice, "_load", lambda settings: infer)
    with config.open() as instance:
        with pytest.raises(ExecutionError) as failure:
            recognize(audio, model=instance)
        assert "sensitive" not in str(failure.value)
        assert instance.state is State.FAILED
        with pytest.raises(ClosedError):
            recognize(audio, model=instance)
