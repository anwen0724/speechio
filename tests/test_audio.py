"""Compare Audio against independent PCM and file-system observations."""

import io
import wave
from pathlib import Path

import numpy as np
import pytest

from speechio import Audio
from speechio.audio.adapt import mono_samples
from speechio.errors import InputError, StorageError


def pcm() -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((2, 2, 8000, 0, "NONE", ""))
        wav.writeframes(bytes.fromhex("0000 0040 0080 0020"))
    return out.getvalue()


def test_header_contents_and_snapshot(tmp_path: Path) -> None:
    source = tmp_path / "wrong.mp3"
    source.write_bytes(pcm())
    audio = Audio(source)
    source.unlink()
    assert audio == Audio(pcm())
    assert (audio.format, audio.subtype, audio.channels) == ("WAV", "PCM_16", 2)
    assert (audio.frames, audio.sample_rate, audio.duration) == (2, 8000, 2 / 8000)
    np.testing.assert_array_equal(audio.samples(), [[0, 0.5], [-1, 0.25]])
    audio.save(source)
    assert source.read_bytes() == pcm()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_samples_are_independent(dtype: type[np.float32] | type[np.float64]) -> None:
    values = np.array([[0.3, -0.7], [0, 0.000000123]], dtype=dtype)
    original = values.copy()
    audio = Audio.from_samples(values, 48000)
    values.fill(0)
    audio.samples().fill(1)
    np.testing.assert_array_equal(audio.samples(), original)


@pytest.mark.parametrize("source", [b"", b"bad input", pcm()[:-1], pcm()[:8]])
def test_bad_audio(source: bytes) -> None:
    with pytest.raises(InputError):
        Audio(source)


def test_reject_non_finite_invalid_shape_and_rate() -> None:
    for values in [np.zeros(0), np.zeros((1, 9)), np.array([np.nan]), np.array([np.inf])]:
        with pytest.raises(InputError):
            Audio.from_samples(values, 16000)
    with pytest.raises(InputError):
        Audio.from_samples(np.zeros(1), 0)


def test_reject_oversized_input_before_read(tmp_path: Path) -> None:
    path = tmp_path / "big.wav"
    with path.open("wb") as file:
        file.truncate(64 * 1024 * 1024 + 1)
    with pytest.raises(InputError, match="exceeds"):
        Audio(path)


def test_save_failure_preserves_existing_file_and_allows_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "existing.wav"
    target.write_bytes(b"previous")
    audio = Audio(pcm())

    def fail_replace(src: Path, dst: Path) -> None:
        assert src.read_bytes() == pcm()
        assert dst == target
        raise PermissionError

    with monkeypatch.context() as patch:
        patch.setattr("os.replace", fail_replace)
        with pytest.raises(StorageError, match="PermissionError"):
            audio.save(target)
    assert target.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [target]
    audio.save(target)
    assert target.read_bytes() == pcm()


def test_unwritable_destination_fails_without_retry_or_deletion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def deny(path: Path, flags: int, mode: int) -> None:
        calls.append(path)
        raise PermissionError

    target = tmp_path / "original"
    target.write_bytes(b"original")
    with monkeypatch.context() as patch:
        patch.setattr("os.open", deny)
        with pytest.raises(StorageError):
            Audio(pcm()).save(target)
    assert len(calls) == 1
    assert target.read_bytes() == b"original"


def test_mixing_requires_consent() -> None:
    audio = Audio(pcm())
    with pytest.raises(InputError, match="mix_down"):
        mono_samples(audio, 8000, mix_down=False)
    np.testing.assert_array_equal(mono_samples(audio, 8000, mix_down=True), [0.25, -0.375])
    assert audio.data == pcm()


def test_model_resample_preserves_frequency_and_duration() -> None:
    tone = np.sin(np.arange(48000) * (2 * np.pi * 400 / 48000))
    converted = mono_samples(Audio.from_samples(tone, 48000), 16000, mix_down=False)
    assert converted.shape == (16000,)
    assert converted.dtype == np.float32
    assert np.argmax(np.abs(np.fft.rfft(converted))) == 400
    np.testing.assert_allclose(converted[100:-100], tone[::3][100:-100], atol=1e-5)
