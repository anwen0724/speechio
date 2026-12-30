"""Audio snapshot boundaries, including the input seen by each speech task."""

import io
import struct
import sys
from pathlib import Path
from typing import Literal

import av
import numpy as np
import pytest

from speechio import Audio, LocalModel, VoiceReference, create_voice, recognize, synthesize
from speechio._adapters import sensevoice
from speechio.audio import _codec
from speechio.audio.adapt import mono_samples
from speechio.errors import DependencyError, ExecutionError, InputError


def chunk(name: bytes, payload: bytes) -> bytes:
    return name + struct.pack("<I", len(payload)) + payload + bytes(len(payload) % 2)


def riff(body: bytes) -> bytes:
    return b"RIFF" + struct.pack("<I", len(body) + 4) + b"WAVE" + body


STEREO = chunk(b"fmt ", struct.pack("<HHIIHH", 1, 2, 16000, 64000, 4, 16))
FRAME = struct.pack("<hh", 16384, -32768)


@pytest.mark.parametrize(
    "damage",
    [
        b"data" + struct.pack("<I", 8) + FRAME,
        chunk(b"data", FRAME + b"\x00\x01"),
        chunk(b"data", FRAME + b"\x00\x01\x02"),  # padding cannot complete a frame
    ],
)
def test_invalid_inner_length_with_correct_riff_size(damage: bytes) -> None:
    with pytest.raises(InputError):
        Audio(riff(STEREO + damage))


def test_chunk_boundaries_and_alignment() -> None:
    body = STEREO + chunk(b"JUNK", b"odd") + chunk(b"data", FRAME)
    raw = riff(body)
    np.testing.assert_array_equal(Audio(raw).samples(), [[0.5, -1]])
    # The payload is in the file but extends past the declared RIFF boundary.
    with pytest.raises(InputError):
        Audio(riff(body[:-2]) + body[-2:])
    misaligned = chunk(b"fmt ", struct.pack("<HHIIHH", 1, 2, 16000, 64000, 2, 16))
    with pytest.raises(InputError):
        Audio(riff(misaligned + chunk(b"data", FRAME)))


def test_extensible_pcm_distinguishes_frames_from_padding() -> None:
    pcm_guid = bytes.fromhex("01000000 0000 1000 8000 00aa00389b71")
    fmt = chunk(
        b"fmt ", struct.pack("<HHIIHHHHI", 65534, 2, 16000, 64000, 4, 16, 22, 16, 3) + pcm_guid
    )
    raw = riff(fmt + chunk(b"data", FRAME))
    audio = Audio(raw)
    assert audio.format == "WAVEX"
    np.testing.assert_array_equal(audio.samples(), [[0.5, -1]])
    with pytest.raises(InputError):
        Audio(riff(fmt + chunk(b"data", FRAME + FRAME[:3])))


@pytest.mark.parametrize("dtype, subtype", [(np.float32, "FLOAT"), (np.float64, "DOUBLE")])
def test_non_native_float_view_preserves_values(dtype, subtype: str) -> None:
    values = np.array([[1.25, -2], [0, 0.125]], dtype=np.dtype(dtype).newbyteorder("S"))
    original = values.tobytes()
    audio = Audio.from_samples(values[::-1], 16000)
    assert audio.subtype == subtype and values.tobytes() == original
    np.testing.assert_array_equal(audio.samples(), [[0, 0.125], [1.25, -2]])


def test_independent_size_and_decode_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    small = io.BytesIO()
    with av.open(small, "w", format="flac", options={"metadata_header_padding": "0"}) as dst:
        stream = dst.add_stream("flac", rate=16000)
        stream.codec_context.layout = "stereo"
        frame = av.AudioFrame.from_ndarray(
            np.zeros((1, 8192), dtype=np.int16), format="s16", layout="stereo"
        )
        frame.sample_rate = 16000
        for packet in stream.encode(frame) + stream.encode(None):
            dst.mux(packet)
    compressed = small.getvalue()
    assert len(compressed) < 4096
    monkeypatch.setattr("speechio.audio._MAX_SAMPLES", 8192)
    assert Audio(compressed).frames == 4096
    monkeypatch.setattr("speechio.audio._MAX_SAMPLES", 8191)
    with pytest.raises(InputError):
        Audio(compressed)


def test_oversize_payload_rejected_before_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*args, **kwargs):
        pytest.fail("Known oversized input reached the encoder")

    monkeypatch.setattr(_codec, "encode", unexpected)
    values = np.broadcast_to(np.float64(0.5), 8_388_609)
    with pytest.raises(InputError):
        Audio.from_samples(values, 16000)


def test_decode_error_preserves_snapshot(tmp_path: Path) -> None:
    floating = chunk(b"fmt ", struct.pack("<HHIIHH", 3, 1, 16000, 64000, 4, 32))
    data = riff(floating + chunk(b"data", struct.pack("<ff", 0.5, float("nan"))))
    audio = Audio(data)
    assert audio.frames == 2
    with pytest.raises(InputError):
        audio.samples()
    target = tmp_path / "copy.mp3"
    audio.save(target)
    assert target.read_bytes() == audio.data == data


@pytest.mark.parametrize("hidden", [0.25, np.nan])
def test_mask_cannot_hide_input(hidden: float) -> None:
    samples = np.ma.array([0.5, hidden], mask=[False, True])
    with pytest.raises(InputError):
        Audio.from_samples(samples, 16000)
    np.testing.assert_array_equal(samples.data, [0.5, hidden])
    np.testing.assert_array_equal(samples.mask, [False, True])


def test_exact_encoded_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    samples = np.arange(64, dtype=np.float64)[::-2]
    reference = Audio.from_samples(samples, 192000).data
    assert reference[:4] == b"RIFF" and reference[8:12] == b"WAVE"
    size = int.from_bytes(reference[4:8], "little") + 8
    assert size == len(reference)
    # Move only the budget; the real encoder still writes and finalizes its header.
    monkeypatch.setattr("speechio.audio._MAX_BYTES", size)
    for audio in (Audio(reference), Audio.from_samples(samples, 192000)):
        assert len(audio.data) == size and audio.subtype == "DOUBLE"
        np.testing.assert_array_equal(audio.samples(), samples[:, None])
    monkeypatch.setattr("speechio.audio._MAX_BYTES", size - 1)
    with pytest.raises(InputError):
        Audio.from_samples(samples, 192000)


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("policy", ["raise", "ignore", "warn"])
def test_conversion_failure_is_an_input_error(
    channels: int, policy: Literal["raise", "ignore", "warn"]
) -> None:
    audio = Audio.from_samples(np.full((4, channels), np.finfo(np.float64).max), 16000)
    with np.errstate(all=policy):
        previous = np.geterr()
        with pytest.raises(InputError):
            mono_samples(audio, 16000, mix_down=True)
        assert np.geterr() == previous


def test_small_valid_samples_are_not_errors() -> None:
    audio = Audio.from_samples(np.array([1e-42, 0.25]), 16000)
    with np.errstate(all="raise"):
        converted = mono_samples(audio, 16000, mix_down=False)
    assert converted[0] > 0 and converted[1] == 0.25


def test_resampling_dependency_is_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "soxr", None)
    audio = Audio.from_samples(np.ones(16), 16000)
    with pytest.raises(DependencyError):
        mono_samples(audio, 8000, mix_down=False)
    assert Audio(audio.data).samples().shape == (16, 1)
    np.testing.assert_array_equal(mono_samples(audio, 16000, mix_down=False), np.ones(16))


def test_deferred_decode_and_short_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = riff(STEREO + chunk(b"data", FRAME * 2))
    calls = []

    def short_read(data, wave):
        calls.append(wave.frames)
        yield av.AudioFrame.from_ndarray(
            np.zeros((1, 2), dtype=np.int16), format="s16", layout="stereo"
        )

    monkeypatch.setattr(_codec, "_wave_frames", short_read)
    audio = Audio(data)
    target = tmp_path / "copy.wav"
    audio.save(target)
    assert audio.frames == 2 and target.read_bytes() == data and not calls
    with pytest.raises(InputError):
        audio.samples()
    assert calls == [2]


def test_task_boundaries_and_independent_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, speaker
) -> None:
    """A05: observe both inputs after the real task and adapter conversions."""
    seen = []

    def infer(samples, language, timed):
        seen.append(samples.copy())
        return [{"text": "ok"}]

    monkeypatch.setattr(sensevoice, "_load", lambda settings: infer)
    listener = LocalModel("iic/SenseVoiceSmall", tmp_path)
    talker = LocalModel("OpenBMB/VoxCPM2", tmp_path)
    stereo = np.tile([0.75, -0.25], (48000, 1))
    audio = Audio.from_samples(stereo, 48000)
    original = audio.data
    bad_header = riff(STEREO + b"data" + struct.pack("<I", 64004) + FRAME * 16000)
    floating = chunk(b"fmt ", struct.pack("<HHIIHH", 3, 1, 16000, 64000, 4, 32))
    bad_signal = riff(floating + chunk(b"data", struct.pack("<f", np.nan) * 16000))
    with listener.open() as asr, talker.open() as tts:
        for source in (bad_header, bad_signal, audio):
            with pytest.raises(InputError):
                recognize(source, model=asr)
            with pytest.raises(InputError):
                create_voice(model=tts, reference=VoiceReference(source))
            with pytest.raises(InputError):
                synthesize("text", model=tts, reference=VoiceReference(source))
        assert not seen and not speaker.requests and not speaker.references
        assert recognize(audio, model=asr, mix_down=True).text == "ok"
        with pytest.raises(InputError):
            create_voice(model=tts, reference=VoiceReference(audio))
        assert not speaker.references
        voice = VoiceReference(audio, mix_down=True)
        create_voice(model=tts, reference=voice)
        first = synthesize("text", model=tts, reference=voice)
        assert len(seen) == 1 and len(speaker.references) == 2
        for signal in [seen[0], *(ref.samples()[:, 0] for ref in speaker.references)]:
            assert signal.shape == (16000,)
            np.testing.assert_allclose(signal[100:-100], 0.25, atol=1e-5)
        with pytest.raises(InputError):
            recognize(audio, model=asr)
        with pytest.raises(InputError):
            synthesize("text", model=tts, reference=VoiceReference(audio))
        assert len(seen) == 1 and len(speaker.references) == 2
        delivered = first.data
        recognize(first, model=asr)
        assert seen[-1].shape == (2560,)
        speaker.samples.fill(0.5)
        synthesize("next", model=tts)
        speaker.fail = True
        with pytest.raises(ExecutionError):
            synthesize("last", model=tts)
    for snapshot, expected in [(audio, original), (first, delivered)]:
        path = tmp_path / "saved.wav"
        snapshot.save(path)
        assert path.read_bytes() == expected and snapshot.sample_rate == 48000
    np.testing.assert_array_equal(audio.samples(), stereo)
    np.testing.assert_array_equal(first.samples(), np.ones((7680, 1)))
