"""Exercise reference, continuation and voice compatibility through the public entry points."""

from pathlib import Path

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
from speechio.errors import CompatibilityError, InputError, UnsupportedError
from speechio.voice.data import pack

MODEL = "OpenBMB/VoxCPM2"


@pytest.fixture
def recording() -> Audio:
    return Audio.from_samples(np.ones(48000) * 0.1, 48000)


@pytest.mark.parametrize("caption", [None, "一段私密的测试文本"])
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
    assert cache.get("prompt_text") == caption
    direct = speaker.requests[0]["prompt_cache"]
    original = direct["ref_audio_feat"].numpy()
    assert not original.flags.c_contiguous and original[0, 0, 1] == 28
    np.testing.assert_array_equal(cache["ref_audio_feat"].numpy(), original)
    if caption:
        np.testing.assert_array_equal(cache["audio_feat"].numpy(), direct["audio_feat"].numpy())
    assert data.data == loaded.data == path.read_bytes()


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


def test_unknown_format_damage_and_model_mismatch(
    tmp_path: Path, speaker, recording: Audio
) -> None:
    model = LocalModel(MODEL, tmp_path)
    good = create_voice(VoiceClone(recording), model=model)
    for bad in [
        recording.data,
        b"SIOV\x02" + good.data[5:],
        good.data[:-1],
        good.data[:60] + bytes([good.data[60] ^ 1]) + good.data[61:],
    ]:
        with pytest.raises(CompatibilityError):
            VoiceData(bad)
    for invalid in [pack("another", good.codec, b"x"), pack(MODEL, "v0", b"x")]:
        with pytest.raises(CompatibilityError):
            synthesize("no", model=model, voice=invalid)
    assert not speaker.requests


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
