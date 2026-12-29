"""Exercise reference, continuation and voice compatibility through the public entry points."""

import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event
from zlib import crc32

import numpy as np
import pytest
from safetensors.numpy import save

from speechio import (
    Audio,
    LocalModel,
    State,
    VoiceClone,
    VoiceData,
    VoiceDesign,
    create_voice,
    synthesize,
)
from speechio._adapters import voxcpm
from speechio.errors import (
    BusyError,
    ClosedError,
    CompatibilityError,
    DependencyError,
    ExecutionError,
    InputError,
    ResultError,
    UnsupportedError,
)
from speechio.tts.voice.data import pack

MODEL = "OpenBMB/VoxCPM2"


@pytest.fixture
def recording() -> Audio:
    return Audio.from_samples(np.ones(48000) * 0.1, 48000)


@pytest.mark.parametrize("caption", [None, "一段私密的测试文本", "  参考\n 文本  "])
def test_direct_and_reusable_clone(
    tmp_path: Path,
    speaker,
    recording: Audio,
    caption: str | None,
) -> None:
    model = LocalModel(MODEL, tmp_path)
    clone = VoiceClone(recording.data, caption)
    path = tmp_path / "voice.siov"
    with model.open() as first:
        synthesize("one", model=first, voice=clone)
        synthesize("two", model=first, voice=clone)
        assert speaker.extractions == 2
        data = create_voice(clone, model=first)
        data.save(path)
    assert data.model_id == MODEL and "私密" not in repr(data) + repr(clone)
    loaded = VoiceData(path)
    assert data == loaded == VoiceData(data.data)
    with model.open() as second:
        if caption:
            with pytest.raises(UnsupportedError):
                synthesize("no", model=second, voice=loaded, instruction="quiet")
            assert second.state == State.IDLE
        synthesize("three", model=second, voice=loaded, instruction=None if caption else "quiet")
        synthesize("four", model=second, voice=loaded)
        synthesize("five", model=second)
    assert speaker.extractions == 3 and len(speaker.requests) == 5
    assert speaker.requests[-1]["prompt_cache"] is None
    assert speaker.requests[2]["target_text"] == ("three" if caption else "(quiet)three")
    cache = speaker.requests[2]["prompt_cache"]
    assert cache["mode"] == ("ref_continuation" if caption else "reference")
    expected = " ".join(caption.split()) if caption else None
    assert (
        cache.get("prompt_text")
        == speaker.requests[0]["prompt_cache"].get("prompt_text")
        == expected
    )
    direct = speaker.requests[0]["prompt_cache"]
    original = direct["ref_audio_feat"].numpy()
    assert not original.flags.c_contiguous and original[0, 0, 1] == 28
    np.testing.assert_array_equal(cache["ref_audio_feat"].numpy(), original)
    if caption:
        np.testing.assert_array_equal(cache["audio_feat"].numpy(), direct["audio_feat"].numpy())
    assert data.data == loaded.data == path.read_bytes()


def test_clone_conditions_are_specific_to_the_task(
    tmp_path: Path, speaker, recording: Audio, monkeypatch: pytest.MonkeyPatch
) -> None:
    support = voxcpm.SUPPORT
    assert support.voice is not None
    voice = replace(support.voice, direct=("reference",), creation=("with_text",))
    monkeypatch.setattr(voxcpm, "SUPPORT", replace(support, voice=voice))
    missing = tmp_path / "unread.wav"
    with LocalModel(MODEL, tmp_path).open() as instance:
        with pytest.raises(UnsupportedError):
            synthesize("line", model=instance, voice=VoiceClone(missing, "caption"))
        with pytest.raises(UnsupportedError):
            create_voice(VoiceClone(missing), model=instance)
        assert instance.state == State.IDLE and not speaker.extractions
        synthesize("line", model=instance, voice=VoiceClone(recording))
        data = create_voice(VoiceClone(recording, "caption"), model=instance)
        assert data.codec == voice.with_text_codec and speaker.extractions == 2


def test_cloning_boundaries(tmp_path: Path, speaker, recording: Audio) -> None:
    stereo = Audio.from_samples(np.ones((2560, 2)), 16000)
    with LocalModel(MODEL, tmp_path).open() as model:
        for voice in [
            VoiceClone(recording, ""),
            VoiceClone(stereo),
            VoiceClone(Audio.from_samples(np.zeros(3200), 16000)),
            VoiceClone(Audio.from_samples(np.ones(2559), 16000)),
            VoiceClone(Audio.from_samples(np.ones(480001), 16000)),
        ]:
            with pytest.raises(InputError):
                create_voice(voice, model=model)
        with pytest.raises(UnsupportedError):
            synthesize("no", model=model, voice=VoiceClone(recording, "yes"), instruction="quiet")
        with pytest.raises(InputError):
            synthesize("no", model=model, voice=VoiceDesign(" "))
        assert model.state == State.IDLE and not speaker.requests and not speaker.extractions
        create_voice(VoiceClone(stereo, mix_down=True), model=model)
        assert speaker.extractions == 1


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize(
    "damage", ["nonfinite", "missing", "wrong_length", "bad_mode", "not_cache"]
)
def test_bad_extraction_never_reaches_generation(
    tmp_path: Path, speaker, recording: Audio, direct: bool, damage: str
) -> None:
    original = speaker.build_prompt_cache

    def broken(**kwargs):
        cache = original(**kwargs)
        if damage == "nonfinite":
            cache["ref_audio_feat"].values.fill(np.nan)
        elif damage == "missing":
            del cache["audio_feat"]
        elif damage == "wrong_length":
            cache["audio_feat"].values = cache["audio_feat"].values[:-1]
        elif damage == "bad_mode":
            cache["mode"] = "reference"
        else:
            return None
        return cache

    with LocalModel(MODEL, tmp_path).open() as instance:
        speaker.build_prompt_cache = broken
        clone = VoiceClone(recording, "private reference")
        with pytest.raises(ResultError) as error:
            if direct:
                synthesize("new", model=instance, voice=clone)
            else:
                create_voice(clone, model=instance)
        assert not speaker.requests and "private" not in str(error.value)
        assert instance.state is State.READY
        speaker.build_prompt_cache = original
        synthesize("new", model=instance, voice=clone)
        assert len(speaker.requests) == 1


def test_reference_token_limit_on_both_sides_of_storage(
    tmp_path: Path, speaker, recording: Audio
) -> None:
    with LocalModel(MODEL, tmp_path).open() as instance:
        long = "a" * 2001
        with pytest.raises(InputError):
            create_voice(VoiceClone(recording, long), model=instance)
        assert not speaker.extractions
        array = np.ones((1, 4, 64), dtype=np.float32)
        payload = save(
            {
                "ref_audio_feat": array,
                "audio_feat": array.copy(),
                "prompt_text": np.frombuffer(long.encode(), dtype=np.uint8),
            }
        )
        data = VoiceData(pack(MODEL, "vox2-ref-text-1", payload).data)
        with pytest.raises(CompatibilityError):
            synthesize("new", model=instance, voice=data)
        assert not speaker.requests
        valid = create_voice(VoiceClone(recording, long[:-1]), model=instance)
        synthesize("new", model=instance, voice=valid)
        assert len(speaker.requests) == 1 and speaker.extractions == 1


def test_combined_token_budget_includes_both_feature_sequences(
    tmp_path: Path, speaker, recording: Audio
) -> None:
    # 1 second -> 7 groups per sequence. Reserve 1 + 2 markers, both sets of
    # groups and min(6 * 400 + 10, 2000) generated positions. Tokenization at
    # the boundary is deliberately different from summing two token counts.
    available = 8192 - 3 - 2 * 7 - 2000
    sizes = {
        "prompt": 100,
        "ok": 400,
        "long": 400,
        "promptok": available,
        "promptlong": available + 1,
    }
    speaker.text_tokenizer = lambda text: range(sizes[text])
    clone = VoiceClone(recording, "prompt")
    with LocalModel(MODEL, tmp_path).open() as instance:
        data = create_voice(clone, model=instance)
        for voice in (clone, data):
            with pytest.raises(InputError):
                synthesize("long", model=instance, voice=voice)
            synthesize("ok", model=instance, voice=voice)
        assert [call["target_text"] for call in speaker.requests] == ["ok", "ok"]


def test_authorization_and_exact_reference_boundaries(tmp_path: Path, speaker) -> None:
    opposite = Audio.from_samples(np.tile([0.5, -0.5], (2560, 1)), 16000)
    with LocalModel(MODEL, tmp_path).open() as instance:
        clone = VoiceClone(opposite, mix_down=True)
        with pytest.raises(InputError):
            synthesize("new", model=instance, voice=clone)
        with pytest.raises(InputError):
            create_voice(clone, model=instance)
        assert not speaker.extractions and instance.state is State.IDLE
        for frames in (2560, 480000):
            valid = VoiceClone(Audio.from_samples(np.full(frames, 0.1), 16000))
            data = create_voice(valid, model=instance)
            synthesize("new", model=instance, voice=data)
            synthesize("new", model=instance, voice=valid)
        assert len(speaker.requests) == 4


def test_loading_is_independent_of_file_and_instance(
    tmp_path: Path, speaker, recording: Audio
) -> None:
    source = create_voice(VoiceClone(recording), model=LocalModel(MODEL, tmp_path))
    path = tmp_path / "source.siov"
    source.save(path)
    loaded = VoiceData(path)
    path.write_bytes(b"new content")
    assert loaded == source
    with pytest.raises(CompatibilityError):
        VoiceData(path)
    assert path.read_bytes() == b"new content"
    for invalid in (b"", b"x" * (2**20 + 1), tmp_path):
        with pytest.raises(InputError):
            VoiceData(invalid)


def test_reference_static_rejections_and_missing_dependency(
    tmp_path: Path, speaker, recording: Audio, monkeypatch: pytest.MonkeyPatch
) -> None:
    with LocalModel(MODEL, tmp_path).open() as instance:
        for text in ["a<|", "bad\ud800", "b" * 8193]:
            with pytest.raises(InputError):
                create_voice(VoiceClone(recording, text), model=instance)
            assert instance.state is State.IDLE
        monkeypatch.setitem(sys.modules, "soxr", None)
        with pytest.raises(DependencyError, match=r"VoxCPM2.*local.*soxr"):
            synthesize("new", model=instance, voice=VoiceClone(recording))
        assert instance.state is State.IDLE and not speaker.extractions


@pytest.mark.parametrize("description", [VoiceDesign("warm")])
def test_design_selected_for_cloning_and_retry(tmp_path: Path, speaker, description) -> None:
    with LocalModel(MODEL, tmp_path).open() as instance:
        with pytest.raises(UnsupportedError):
            create_voice(description, model=instance)
        assert instance.state is State.IDLE
        first = synthesize("first", model=instance, voice=description)
        speaker.samples.fill(0.25)
        second = synthesize("second", model=instance, voice=description)
        data = create_voice(VoiceClone(first), model=instance)
        assert first.data != second.data
        np.testing.assert_allclose(speaker.references[0].samples()[100:-100], 1.0, atol=1e-5)
        speaker.samples.fill(0)
        with pytest.raises(ResultError):
            synthesize("new", model=instance, voice=data)
        speaker.samples.fill(0.5)
        synthesize("new", model=instance, voice=data)
        assert speaker.extractions == 1 and len(speaker.requests) == 4
        assert speaker.requests[-1]["prompt_cache"]["mode"] == "reference"


def test_extraction_and_release_failure_preserve_primary_error(
    tmp_path: Path, speaker, recording: Audio, monkeypatch: pytest.MonkeyPatch, caplog, capsys
) -> None:
    from speechio._adapters.voxcpm import VoxCPM

    model = LocalModel(MODEL, tmp_path)
    saved = create_voice(VoiceClone(recording), model=model)
    snapshot = saved.data
    attempts = []

    def fail(**kwargs):
        attempts.append("extract")
        raise RuntimeError(kwargs["prompt_text"])

    def fail_release(self):
        attempts.append("release")
        raise OSError("private resource")

    speaker.build_prompt_cache = fail
    clone = VoiceClone(recording, "private caption")
    script = "private script"
    instance = model.open()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(VoxCPM, "close", fail_release)
            with pytest.raises(ExecutionError) as caught, instance:
                synthesize(script, model=instance, voice=clone)
        assert type(caught.value) is ExecutionError and instance.state == State.FAILED
        assert "RuntimeError" in str(caught.value)
        assert any("release" in note and "OSError" in note for note in caught.value.__notes__)
        with pytest.raises(ClosedError):
            synthesize("retry", model=instance)
    finally:
        instance.close()
    captured = capsys.readouterr()
    diagnostics = "".join(traceback.format_exception(caught.value)) + caplog.text
    assert "private" not in diagnostics + captured.out + captured.err + repr(clone)
    assert not speaker.requests and attempts == ["extract", "release"]
    assert saved.data == snapshot and not list(tmp_path.iterdir())


@pytest.mark.parametrize("creating", [False, True])
def test_busy_and_closing_rejected_before_reading_reference(
    tmp_path: Path, speaker, recording: Audio, creating: bool
) -> None:
    started, finish = Event(), Event()
    original = speaker.build_prompt_cache

    def hold(**kwargs):
        started.set()
        assert finish.wait(timeout=5)
        return original(**kwargs)

    speaker.build_prompt_cache = hold
    with LocalModel(MODEL, tmp_path).open() as instance, ThreadPoolExecutor() as pool:

        def submit(create: bool, voice: VoiceClone):
            if create:
                return create_voice(voice, model=instance)
            return synthesize("test", model=instance, voice=voice)

        pending = pool.submit(submit, creating, VoiceClone(recording))
        missing = VoiceClone(tmp_path / "must-not-open.wav")
        try:
            assert started.wait(timeout=5)
            with pytest.raises(BusyError):
                submit(not creating, missing)
            instance.close()
            assert instance.state is State.CLOSING
            with pytest.raises(ClosedError):
                submit(not creating, missing)
        finally:
            finish.set()
        result = pending.result(timeout=5)
        assert result.data and instance.state is State.CLOSED
        assert speaker.extractions == 1


@pytest.mark.parametrize("close", [False, True])
def test_recheck_state_after_preparing_audio(
    tmp_path: Path, speaker, recording: Audio, monkeypatch: pytest.MonkeyPatch, close: bool
) -> None:
    started, resume = Event(), Event()
    original = Audio.samples

    def hold(audio):
        started.set()
        assert resume.wait(timeout=5)
        return original(audio)

    monkeypatch.setattr(Audio, "samples", hold)
    with LocalModel(MODEL, tmp_path).open() as instance, ThreadPoolExecutor() as pool:
        pending = pool.submit(create_voice, VoiceClone(recording), model=instance)
        try:
            assert started.wait(timeout=5)
            if close:
                instance.close()
                resume.set()
                with pytest.raises(ClosedError):
                    pending.result(timeout=5)
            else:
                with instance.acquire(), pytest.raises(BusyError):
                    resume.set()
                    pending.result(timeout=5)
        finally:
            resume.set()
        assert not speaker.extractions


def test_unknown_format_damage_and_model_mismatch(
    tmp_path: Path, speaker, recording: Audio
) -> None:
    model = LocalModel(MODEL, tmp_path)
    good = create_voice(VoiceClone(recording), model=model)
    unknown = b"SIOV\x02" + good.data[5:-4]
    for bad in [
        recording.data,
        unknown + crc32(unknown).to_bytes(4, "little"),
        good.data[:-1],
        good.data[:60] + bytes([good.data[60] ^ 1]) + good.data[61:],
    ]:
        with pytest.raises(CompatibilityError):
            VoiceData(bad)
    for invalid in [pack("another", good.codec, b"x"), pack(MODEL, "v0", b"x")]:
        with pytest.raises(CompatibilityError):
            synthesize("no", model=model, voice=invalid)
    assert not speaker.requests


@pytest.mark.parametrize("failure", [MemoryError, RuntimeError])
def test_voice_restore_resource_failure_is_not_corruption(
    tmp_path: Path, speaker, recording: Audio, monkeypatch: pytest.MonkeyPatch, failure
) -> None:
    model = LocalModel(MODEL, tmp_path)
    voice = create_voice(VoiceClone(recording), model=model)

    def fail(payload):
        raise failure("private")

    with model.open() as instance, monkeypatch.context() as patch:
        patch.setattr("safetensors.numpy.load", fail)
        with pytest.raises(ExecutionError, match=failure.__name__) as error:
            synthesize("ok", model=instance, voice=voice)
        assert type(error.value) is ExecutionError and error.value.__context__ is None
        assert instance.state == State.FAILED and not speaker.requests
    assert synthesize("ok", model=model, voice=voice).frames == 7680
    assert speaker.extractions == 1


def test_reject_malformed_features_without_fallback(
    tmp_path: Path, speaker, recording: Audio
) -> None:
    with LocalModel(MODEL, tmp_path).open() as model:
        good = create_voice(VoiceClone(recording), model=model)
        for invalid in [
            b"not features",
            save({"other": np.ones(1)}),
            save({"ref_audio_feat": np.zeros((1, 4, 64))}),
            save({"ref_audio_feat": np.full((1, 4, 64), np.inf, dtype=np.float32)}),
            save({"ref_audio_feat": np.ones((189, 4, 64), dtype=np.float32)}),
        ]:
            with pytest.raises(CompatibilityError):
                synthesize("no", model=model, voice=pack(MODEL, good.codec, invalid))
        assert not speaker.requests and model.state == State.READY
        synthesize("yes", model=model, voice=good)
        assert len(speaker.requests) == 1
