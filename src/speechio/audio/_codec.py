"""In-memory audio boundary. Only this module exposes media to FFmpeg."""

import io
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from typing import NamedTuple

import av
import numpy as np
from av import AudioFrame
from av.container import InputContainer
from av.error import FFmpegError
from numpy.typing import NDArray

from ..errors import InputError
from . import _containers, _wav


class Info(NamedTuple):
    format: str
    subtype: str
    rate: int
    channels: int
    frames: int


@contextmanager
def _media_errors() -> Generator[None]:
    try:
        yield
    except (FFmpegError, ValueError, TypeError, OverflowError, OSError, EOFError):
        raise InputError("Invalid or unsupported audio") from None


def check_shape(rate: int, frames: int, channels: int, limit: int) -> None:
    if type(rate) is not int or not 1 <= rate <= 192000:
        raise InputError("Expected a sample rate of 1-192000 Hz")
    if not 1 <= channels <= 8 or not 0 < frames * channels <= limit:
        raise InputError("Expected 1-8 channels and 1-16000000 samples in total")


def _deny_external(*_: object) -> None:
    raise InputError("External media references are not supported")


def _open(data: bytes) -> InputContainer:
    return av.open(
        io.BytesIO(data),
        mode="r",
        io_open=_deny_external,
        container_options={
            "protocol_whitelist": "none",
            "format_whitelist": "flac,mp3,mov,mp4,m4a,3gp,3g2,mj2,aac,matroska,webm,ogg",
            "max_streams": "16",
        },
    )


def _track(container: InputContainer) -> av.AudioStream:
    if len(container.streams.audio) != 1 or any(
        not stream.disposition & stream.disposition.attached_pic
        for stream in container.streams.video
    ):
        raise InputError("Expected one audio track without video")
    stream = container.streams.audio[0]
    if not stream.codec_context:
        raise InputError("Unsupported audio codec")
    return stream


def _format(data: bytes, container: InputContainer, stream: av.AudioStream) -> tuple[str, str]:
    ctx = stream.codec_context
    family = container.format.name.split(",")[0]
    codec = ctx.name
    if family == "flac" and codec == "flac":
        subtype = {8: "PCM_S8", 16: "PCM_16", 24: "PCM_24"}.get(ctx.bits_per_raw_sample)
        if subtype:
            return "FLAC", subtype
    elif family == "mp3" and codec in ("mp3", "mp3float"):
        return "MP3", "MPEG_LAYER_III"
    elif family == "mov" and codec in ("aac", "alac"):
        _containers.check_mp4(data)
        return "M4A", codec.upper()
    elif family == "aac" and codec == "aac":
        return "AAC", "AAC"
    elif family == "matroska" and codec == "opus":
        _containers.check_webm(data)
        return "WEBM", "OPUS"
    elif family == "ogg" and codec in ("opus", "vorbis"):
        _containers.check_ogg(data)
        return "OGG", codec.upper()
    raise InputError("Unsupported container or audio encoding")


def _frames(
    container: InputContainer, stream: av.AudioStream, fmt: str, expected_packets: int | None = None
) -> Iterator[AudioFrame]:
    ctx = stream.codec_context
    rate = ctx.sample_rate
    layout = ctx.layout.name
    ctx.options = {"err_detect": "crccheck+bitstream+buffer+explode"}
    packets = 0
    for packet in container.demux(stream):
        if packet.is_corrupt:
            raise InputError("Corrupt audio packet")
        if packet.size and fmt in ("MP3", "AAC"):
            packets += 1
            _containers.check_packet(fmt, bytes(packet)[:7], packet.size)
        for frame in packet.decode():
            if frame.is_corrupt or frame.sample_rate != rate or frame.layout.name != layout:
                raise InputError("Damaged audio or inconsistent audio format")
            yield frame
    if expected_packets is not None and packets != expected_packets:
        raise InputError("Incomplete MP3 recording")


def inspect(data: bytes, limit: int) -> Info:
    wave = _wav.parse(data)
    if wave:
        check_shape(wave.rate, wave.frames, wave.channels, limit)
        return Info(wave.format, wave.subtype, wave.rate, wave.channels, wave.frames)
    with _media_errors(), _open(data) as container:
        stream = _track(container)
        ctx = stream.codec_context
        rate, channels = ctx.sample_rate, ctx.channels
        check_shape(rate, 1, channels, limit)
        fmt, subtype = _format(data, container, stream)
        # STREAMINFO specifies exact samples per channel (zero means unknown).
        if fmt == "FLAC" and ctx.extradata and len(ctx.extradata) >= 18:
            total = int.from_bytes(ctx.extradata[13:18], "big") & ((1 << 36) - 1)
            if total:
                check_shape(rate, total, channels, limit)
                return Info(fmt, subtype, rate, channels, total)
        # Packet counts and duration estimates are not sample counts. The decoder
        # already applies declared priming and end padding. Do not trim them twice.
        total = 0
        expected = _containers.mp3_packet_count(data) if fmt == "MP3" else None
        for frame in _frames(container, stream, fmt, expected):
            total += frame.samples
            check_shape(rate, total, channels, limit)
        check_shape(rate, total, channels, limit)
        return Info(fmt, subtype, rate, channels, total)


def _wave_frames(data: bytes, wave: _wav.Wave) -> Iterator[AudioFrame]:
    # A generic WAV demuxer can map RIFX to little-endian PCM. Feed the verified
    # payload to its explicit decoder, excluding RIFF headers and alignment bytes.
    decoder = av.CodecContext.create(wave.codec, "r")
    if not isinstance(decoder, av.AudioCodecContext):
        raise InputError("Expected an audio decoder")
    decoder.sample_rate = wave.rate
    decoder.layout = f"{wave.channels}c"
    end = wave.offset + wave.frames * wave.width
    step = 16384 * wave.width
    for start in range(wave.offset, end, step):
        yield from decoder.decode(av.Packet(data[start : min(end, start + step)]))
    yield from decoder.decode(None)


def _fill(out: NDArray[np.float64], blocks: Iterator[AudioFrame]) -> None:
    start = 0
    for frame in blocks:
        stop = start + frame.samples
        channels = len(frame.layout.channels)
        if stop > len(out) or channels != out.shape[1]:
            raise InputError("Unexpected audio dimensions")
        values = frame.to_ndarray()
        target = out[start:stop]
        target[:] = values.T if frame.format.is_planar else values.reshape(-1, channels)
        if values.dtype.kind == "u":
            target -= 128
            target /= 128
        elif values.dtype.kind == "i":
            target /= float(1 << (values.itemsize * 8 - 1))
        if not np.isfinite(target).all():
            raise InputError("Non-finite audio samples")
        start = stop
    if start != len(out):
        raise InputError("Incomplete audio")


def decode(data: bytes, fmt: str, frames: int, channels: int) -> NDArray[np.float64]:
    out = np.empty((frames, channels), dtype=np.float64)
    with _media_errors():
        wave = _wav.parse(data)
        if wave:
            _fill(out, _wave_frames(data, wave))
        else:
            with _open(data) as container:
                _fill(out, _frames(container, _track(container), fmt))
    return out


def encode(samples: NDArray[np.float32 | np.float64], rate: int) -> bytes:
    channels = 1 if samples.ndim == 1 else samples.shape[1]
    single = samples.dtype.itemsize == 4
    buffer = io.BytesIO()
    with (
        _media_errors(),
        av.open(buffer, "w", format="wav", options={"fflags": "+bitexact"}) as dst,
    ):
        stream = dst.add_stream("pcm_f32le" if single else "pcm_f64le", rate=rate)
        layout = f"{channels}c"
        stream.codec_context.layout = layout
        for i in range(0, len(samples), 16384):
            block = samples[i : i + 16384]
            if single:
                row32 = np.ascontiguousarray(block, dtype=np.float32).reshape(1, -1)
                frame = AudioFrame.from_ndarray(row32, format="flt", layout=layout)
            else:
                row64 = np.ascontiguousarray(block, dtype=np.float64).reshape(1, -1)
                frame = AudioFrame.from_ndarray(row64, format="dbl", layout=layout)
            frame.sample_rate = rate
            for packet in stream.encode(frame):
                dst.mux(packet)
        for packet in stream.encode(None):
            dst.mux(packet)
    return buffer.getvalue()
