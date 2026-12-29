"""Public behavior with a controlled inference boundary. Real models run separately."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from speechio import Audio, LocalModel, State, TimeSpan, recognize, support
from speechio._adapters import sensevoice
from speechio._runtime.contracts import Settings
from speechio.errors import (
    BusyError,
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


def test_recognition_debug_output_hides_unit_text(
    config: LocalModel, audio: Audio, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sensevoice, "_load", lambda settings: lambda *args: [RESPONSE])
    result = recognize(audio, model=config, timestamps="token")
    assert result.timestamps and result.timestamps[0].text == "你"
    assert "你" not in repr(result) + repr(result.timestamps) + repr(result.timestamps[0])
    assert "start_ms=0" in repr(result.timestamps[0])
    assert result.timestamps[0] != TimeSpan("他", 0, 90)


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


@pytest.mark.parametrize("option", ["language", "timestamps", "mix_down"])
def test_option_type_errors_before_read_or_inference(
    config: LocalModel, audio: Audio, option: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def infer(*args):
        calls.append(args)
        return [RESPONSE]

    monkeypatch.setattr(sensevoice, "_load", lambda settings: infer)
    with config.open() as instance:
        instance.prepare()
        value = {"language": "zh", "timestamps": "token", "mix_down": True}[option]
        for bad in (np.array([value]), np.array([value, value]), [value], 1):
            options: dict[str, Any] = {option: bad}
            for recording in (tmp_path / "absent.wav", audio):
                with pytest.raises(InputError):
                    recognize(recording, model=instance, **options)
        assert not calls and instance.state is State.READY
        assert recognize(audio, model=instance).text == "你好"


def test_incompatible_frontend_rejected_before_model_construction(
    config: LocalModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    framing = {"fs": 16000, "frame_length": 25, "frame_shift": 10, "lfr_m": 7, "lfr_n": 6}
    cfg = {
        "model": "SenseVoiceSmall",
        "encoder": "SenseVoiceEncoderSmall",
        "frontend_conf": framing,
    }
    for name in ("model.pt", "am.mvn", sensevoice._BPE, "config.yaml"):
        (tmp_path / name).touch()
    monkeypatch.setattr(sensevoice, "version", lambda package: "1.3.1")
    monkeypatch.setattr(
        sensevoice, "import_module", lambda name: SimpleNamespace(safe_load=lambda _: cfg)
    )
    monkeypatch.setattr(sensevoice, "_model_types", lambda: (None, None, None))
    with config.open() as instance:
        for key, value in framing.items():
            cfg["frontend_conf"] = framing | {key: value + 1}
            with pytest.raises(ConfigurationError, match=key):
                instance.prepare()
            assert instance.state is State.IDLE
        cfg["frontend_conf"] = framing | {"snip_edges": False}
        with pytest.raises(ConfigurationError, match="snip_edges"):
            instance.prepare()


def test_duration_endpoints_and_mix_cancellation(
    config: LocalModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sensevoice, "_load", lambda settings: lambda *args: [RESPONSE])
    with config.open() as instance:
        for frames in (400, 480000):
            recording = Audio.from_samples(np.ones(frames), 16000)
            assert recognize(recording, model=instance).text == "你好"
        stereo = Audio.from_samples(np.tile([0.5, -0.5], (400, 1)), 16000)
        result = recognize(stereo, model=instance, timestamps="token", mix_down=True)
        assert result.time_source == "digital silence" and result.timestamps == ()
        assert not result.has_speech and stereo.channels == 2


def test_failures_are_local_to_one_instance(
    config: LocalModel,
    audio: Audio,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def fail(*args):
        raise RuntimeError("private transcript")

    def healthy(*args):
        return [RESPONSE]

    loads = iter((healthy, None, fail, healthy))

    def load(settings):
        infer = next(loads)
        if infer is None:
            raise OSError("private directory")
        return infer

    monkeypatch.setattr(sensevoice, "_load", load)
    with config.open() as first, config.open() as other:
        original = recognize(audio, model=first, timestamps="token")
        with pytest.raises(ConfigurationError) as setup:
            other.prepare()
        assert other.state == State.IDLE
        with pytest.raises(ExecutionError) as failure:
            recognize(audio, model=other, language="en")
        assert other.state == State.FAILED
        assert "private" not in str(setup.value) + str(failure.value) + caplog.text
        other.close()
        assert first.state == State.READY
        assert recognize(audio, model=first).timestamps is None
        assert recognize(audio, model=config).text == "你好"
    assert original.timestamps == (TimeSpan("你", 0, 90), TimeSpan("好", 120, 200))


@pytest.mark.parametrize("stage", ["load", "infer"])
def test_busy_and_closing_reject_before_audio_work(
    config: LocalModel, audio: Audio, stage: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, resume = Event(), Event()
    reads = []
    original = Audio.samples

    def samples(source):
        reads.append(source)
        return original(source)

    def pause():
        started.set()
        assert resume.wait(5)

    def load(settings):
        if stage == "load":
            pause()

        def infer(*args):
            if stage == "infer":
                pause()
            return [RESPONSE]

        return infer

    monkeypatch.setattr(Audio, "samples", samples)
    monkeypatch.setattr(sensevoice, "_load", load)
    with config.open() as instance, ThreadPoolExecutor() as pool:
        first = pool.submit(recognize, audio, model=instance)
        try:
            assert started.wait(5)
            before = len(reads)
            with pytest.raises(BusyError):
                recognize(audio, model=instance)
            assert len(reads) == before
            with pytest.raises(BusyError):
                recognize(tmp_path / "absent.wav", model=instance)
            instance.close()
            with pytest.raises(ClosedError):
                recognize(tmp_path / "absent.wav", model=instance)
        finally:
            resume.set()
        assert first.result(timeout=5).text == "你好"
        assert instance.state is State.CLOSED


@pytest.mark.parametrize("close", [False, True])
def test_recheck_after_decode(
    config: LocalModel, audio: Audio, close: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    decoding, resume = Event(), Event()
    original = Audio.samples

    def samples(source):
        decoding.set()
        assert resume.wait(5)
        return original(source)

    monkeypatch.setattr(Audio, "samples", samples)
    monkeypatch.setattr(sensevoice, "_load", lambda settings: lambda *args: [RESPONSE])
    with config.open() as instance, ThreadPoolExecutor() as pool:
        first = pool.submit(recognize, audio, model=instance)
        try:
            assert decoding.wait(5)
            assert instance.state is State.IDLE
            if close:
                instance.close()
                resume.set()
                with pytest.raises(ClosedError):
                    first.result(timeout=5)
            else:
                with instance.acquire(), pytest.raises(BusyError):
                    resume.set()
                    first.result(timeout=5)
        finally:
            resume.set()


@pytest.mark.parametrize(
    "reply",
    [
        [],
        [{}],
        [RESPONSE, RESPONSE],
        [{"text": ""}],
        [{"text": "<|zh|>"}],
        [{"text": "<|nospeech|>", "words": ["abc"], "timestamp": [[0, 160]]}],
        [{"text": "<|nospeech|>", "timestamp": [[1, 5]]}],
        [{"text": "<|nospeech|>", "words": {}}],
        [{"text": "a b", "words": ["a", " ", "b"], "timestamp": [[0, 1], [1, 2], [2, 3]]}],
        [dict(RESPONSE, timestamp=[[0, 90], [120, 207]])],
        [dict(RESPONSE, timestamp=[[0, 90], [200, 205]])],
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
    responses = iter((reply, [RESPONSE]))
    monkeypatch.setattr(sensevoice, "_load", lambda settings: lambda *args: next(responses))
    with config.open() as instance:
        with pytest.raises(ResultError):
            recognize(audio, model=instance, timestamps="token")
        assert instance.state is State.READY
        assert recognize(audio, model=instance, timestamps="token").text == "你好"


def test_only_control_markers_are_removed(
    config: LocalModel, audio: Audio, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = {
        "text": "<|en|><|HAPPY|><|Speech|><|withitn|>  Go  <|literal|> Go! ",
        "words": ["▁Go", "<|literal|>", "Go", "!"],
        "timestamp": [[0, 10], [10, 20], [40, 80], [90, 206]],
    }
    monkeypatch.setattr(sensevoice, "_load", lambda settings: lambda *args: [row])
    result = recognize(audio, model=config, language="zh", timestamps="token")
    assert result.language == "en" and result.text == "Go  <|literal|> Go!"
    assert result.time_unit == "token" and result.time_source == "SenseVoiceSmall CTC"
    assert result.timestamps == (
        TimeSpan("Go", 0, 10),
        TimeSpan("<|literal|>", 10, 20),
        TimeSpan("Go", 40, 80),
        TimeSpan("!", 90, 200),
    )


@pytest.mark.parametrize("timing", [None, "token"])
def test_no_speech_language_does_not_erase_punctuation(
    config: LocalModel, audio: Audio, timing: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    mark = "\N{FULLWIDTH QUESTION MARK}"
    row = {"text": f"<|nospeech|>{mark}", "words": [mark], "timestamp": [[0, 10]]}
    monkeypatch.setattr(sensevoice, "_load", lambda settings: lambda *args: [row])
    result = recognize(audio, model=config, timestamps=timing)
    assert result.text == mark and result.has_speech and result.language is None
    assert result.timestamps == ((TimeSpan(mark, 0, 10),) if timing else None)


def test_explicit_no_speech_and_digital_silence(
    config: LocalModel, audio: Audio, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def infer(*args):
        calls.append(1)
        return [{"text": "<|nospeech|><|NEUTRAL|><|Event_UNK|><|withitn|>"}]

    monkeypatch.setattr(sensevoice, "_load", lambda settings: infer)
    with config.open() as instance:
        silence = Audio.from_samples(np.zeros(16000), 16000)
        for recording, source in ((silence, "digital silence"), (audio, "SenseVoiceSmall CTC")):
            result = recognize(recording, model=instance, timestamps="token")
            assert not result.has_speech and result.text == "" and result.timestamps == ()
            assert result.time_unit == "token" and result.time_source == source
            plain = recognize(recording, model=instance)
            assert not plain.has_speech and plain.text == ""
            assert plain.timestamps is plain.time_source is plain.time_unit is None
    assert calls == [1, 1]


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
