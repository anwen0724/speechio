"""Audio A01-A03/A05: real containers, known signals, independent WAVE fixtures."""

import io
import struct
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from speechio import Audio
from speechio.audio import _codec
from speechio.audio.adapt import mono_samples
from speechio.errors import InputError


def tones():
    t = np.arange(48000) / 48000
    return np.rint(12000 * np.sin(2 * np.pi * t[:, None] * [377, 640])).astype(np.int16)


def recording(container, codec, *, tracks=1, video=False):
    buf = io.BytesIO()
    with av.open(buf, "w", format=container) as dst:
        streams = [dst.add_stream(codec, rate=48000) for _ in range(tracks)]
        for track in streams:
            track.codec_context.layout = "stereo"
            if codec == "vorbis":
                track.codec_context.options = {"strict": "experimental"}
        if video:
            movie = dst.add_stream("mpeg4", rate=25)
            movie.codec_context.width = movie.codec_context.height = 16
            picture = av.VideoFrame.from_ndarray(
                np.zeros((16, 16, 3), dtype=np.uint8), format="rgb24"
            )
            for packet in movie.encode(picture) + movie.encode(None):
                dst.mux(packet)
        for track in streams:
            frame = av.AudioFrame.from_ndarray(
                tones().reshape(1, -1), format="s16", layout="stereo"
            )
            frame.sample_rate = 48000
            frame.pts = 0
            frame.time_base = Fraction(1, 48000)
            for packet in track.encode(frame) + track.encode(None):
                dst.mux(packet)
    return buf.getvalue()


FORMATS = [
    ("flac", "flac", "FLAC", "PCM_16"),
    ("mp3", "libmp3lame", "MP3", "MPEG_LAYER_III"),
    ("mp4", "aac", "M4A", "AAC"),
    ("mp4", "alac", "M4A", "ALAC"),
    ("adts", "aac", "AAC", "AAC"),
    ("webm", "libopus", "WEBM", "OPUS"),
    ("ogg", "libopus", "OGG", "OPUS"),
    ("ogg", "vorbis", "OGG", "VORBIS"),
]


@pytest.mark.parametrize(("container", "codec", "fmt", "subtype"), FORMATS)
def test_container_signal_and_snapshot(tmp_path: Path, container, codec, fmt, subtype):
    data = recording(container, codec)
    path = tmp_path / "wrong.wav"
    path.write_bytes(data)
    audio = Audio(path)
    path.unlink()
    assert audio == Audio(data)
    assert (audio.format, audio.subtype, audio.channels, audio.sample_rate) == (
        fmt,
        subtype,
        2,
        48000,
    )
    audio.save(path)
    assert path.read_bytes() == data
    y = audio.samples()
    assert y.dtype == np.float64 and y.shape == (audio.frames, 2)
    assert audio.duration == len(y) / 48000
    if fmt == "AAC":
        # ADTS has no gapless information. One delay frame plus 47 AAC-LC frames.
        assert audio.frames == 48 * 1024
    elif subtype == "VORBIS":
        assert abs(audio.frames - 48000) < 1024
    else:
        assert audio.frames == 48000
    if codec in ("flac", "alac"):
        np.testing.assert_array_equal(y, tones() / 32768)
    peaks = np.argmax(abs(np.fft.rfft(y, axis=0)), axis=0) / audio.duration
    np.testing.assert_allclose(peaks, [377, 640], atol=1)
    assert np.all(np.max(abs(y[-2048:]), axis=0) > 0.2)
    with pytest.raises(InputError):
        mono_samples(audio, 16000, mix_down=False)
    mixed = mono_samples(audio, 16000, mix_down=True)
    assert abs(len(mixed) - 16000 * audio.duration) <= 1
    with pytest.raises(InputError):
        Audio(data[:-1]).samples()


def test_count_does_not_persist_buffers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data = recording("webm", "libopus")
    monkeypatch.setattr("speechio.audio._MAX_SAMPLES", 95999)
    with pytest.raises(InputError):
        Audio(data)
    monkeypatch.setattr("speechio.audio._MAX_SAMPLES", 96000)
    audio = Audio(data)
    with monkeypatch.context() as patch:
        patch.setattr(_codec, "_open", lambda *_: pytest.fail("unexpected second probe"))
        assert audio.frames == 48000 and audio.duration == 1
        audio.save(tmp_path / "copy")
    with ThreadPoolExecutor(max_workers=4) as pool:
        copies = list(pool.map(lambda _: audio.samples(), range(4)))
    for copy in copies[1:]:
        np.testing.assert_array_equal(copies[0], copy)
        assert not np.shares_memory(copies[0], copy)


def test_track_policy_and_container_identity():
    for data in (
        recording("mp4", "aac", tracks=2),
        recording("mp4", "aac", tracks=0, video=True),
        recording("mp4", "aac", video=True),
        recording("matroska", "libopus"),
        recording("ogg", "flac"),
        b"#EXTM3U\n#EXT-X-TARGETDURATION:3\n#EXTINF:3,\nother.aac\n#EXT-X-ENDLIST\n",
    ):
        with pytest.raises(InputError):
            Audio(data)


@pytest.mark.parametrize(
    ("bits", "tag", "code", "dtype"),
    [
        (16, 1, "PCM_16", "i2"),
        (32, 1, "PCM_32", "i4"),
        (32, 3, "FLOAT", "f4"),
        (64, 3, "DOUBLE", "f8"),
    ],
)
def test_rifx_endianness(bits, tag, code, dtype):
    values = np.array([[0.5, -1], [0, 0.25]])
    scale = 1 << (bits - 1) if tag == 1 else 1
    data = (values * scale).astype(">" + dtype).tobytes()
    width = bits // 4
    head = struct.pack(
        ">4sI4s4sIHHIIHH4sI",
        b"RIFX",
        36 + len(data),
        b"WAVE",
        b"fmt ",
        16,
        tag,
        2,
        8000,
        8000 * width,
        width,
        bits,
        b"data",
        len(data),
    )
    a = Audio(head + data)
    assert a.subtype == code
    np.testing.assert_array_equal(a.samples(), values)


def test_unsupported_wave_encoding():
    data = bytearray(Audio.from_samples(np.ones(80), 8000).data)
    data[20:22] = b"\x38\x00"  # NMS ADPCM must not be guessed as AMR.
    with pytest.raises(InputError):
        Audio(bytes(data))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("channels", range(1, 9))
def test_float_layout_and_tail(dtype, channels):
    x = np.linspace(-1.5, 1.5, channels * 16385, dtype=dtype).reshape(-1, channels)
    audio = Audio.from_samples(x, 192000)
    assert audio.format == "WAVEX"
    np.testing.assert_array_equal(audio.samples(), x)


def test_mp4_track_must_use_its_own_data():
    data = bytearray(recording("mp4", "aac"))
    ref = data.index(b"dref")
    assert data[ref + 16 : ref + 24] == b"url \x00\x00\x00\x01"
    data[ref + 23] = 0
    with pytest.raises(InputError, match="self-contained"):
        Audio(bytes(data))


def test_mp3_declared_frame_loss():
    data = recording("mp3", "libmp3lame")
    with av.open(io.BytesIO(data), mode="r") as source:
        sizes = [p.size for p in source.demux(audio=0) if p.size]
    assert b"Info" in data or b"Xing" in data
    with pytest.raises(InputError, match="Incomplete MP3"):
        Audio(data[: -sizes[-1]])


def test_mp3_with_cover():
    # ID3v2.3 APIC: one black 1x1 RGB pixel, no video timeline.
    png = bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
        "0000000c49444154789c63606060000000040001f61738550000000049454e44ae426082"
    )
    body = b"\x00image/png\x00\x03\x00" + png
    tag = b"APIC" + len(body).to_bytes(4, "big") + bytes(2) + body
    data = recording("mp3", "libmp3lame")
    assert data.startswith(b"ID3") and data[6:9] == bytes(3)
    covered = b"ID3\x03" + bytes(5) + bytes([len(tag)]) + tag + data[10 + data[9] :]
    with av.open(io.BytesIO(covered), mode="r") as source:
        assert len(source.streams.video) == 1
    np.testing.assert_array_equal(Audio(covered).samples(), Audio(data).samples())
