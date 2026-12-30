"""Check boundaries that media players may intentionally tolerate at EOF."""

from collections.abc import Iterator

from ..errors import InputError


def _boxes(data: bytes, pos: int, end: int) -> Iterator[tuple[bytes, int, int]]:
    """Visit just one level; sizes include the box header."""
    while pos < end:
        size = int.from_bytes(data[pos : pos + 4], "big")
        kind = data[pos + 4 : pos + 8]
        header = 8
        if size == 1:
            size = int.from_bytes(data[pos + 8 : pos + 16], "big")
            header = 16
        elif size == 0:
            size = end - pos
        if size < header or pos + size > end:
            raise InputError("Incomplete MP4 box")
        yield kind, pos + header, pos + size
        pos += size


def _check_references(data: bytes, start: int, end: int) -> None:
    if end - start < 8:
        raise InputError("Incomplete MP4 data references")
    expected = int.from_bytes(data[start + 4 : start + 8], "big")
    found = 0
    for kind, ref, stop in _boxes(data, start + 8, end):
        # The self-contained flag means the track references its own file.
        if kind != b"url " or stop - ref < 4 or not data[ref + 3] & 1:
            raise InputError("Expected self-contained MP4 audio")
        found += 1
    if not found or expected != found:
        raise InputError("Incomplete MP4 data references")


def check_mp4(data: bytes) -> None:
    brand = False
    for kind, start, end in _boxes(data, 0, len(data)):
        if kind == b"ftyp":
            brand = data[start : start + 4].startswith((b"M4A ", b"isom", b"iso", b"mp4", b"dash"))
        if kind == b"moov":
            _check_track_boxes(data, start, end, (b"trak", b"mdia", b"minf", b"dinf", b"dref"))
    if not brand:
        raise InputError("Expected audio MP4")


def _check_track_boxes(data: bytes, start: int, end: int, path: tuple[bytes, ...]) -> None:
    if not path:
        _check_references(data, start, end)
        return
    for kind, begin, stop in _boxes(data, start, end):
        if kind == path[0]:
            _check_track_boxes(data, begin, stop, path[1:])


def mp3_packet_count(data: bytes) -> int | None:
    """Xing/Info declares the original frame count, excluding the tag frame."""
    pos = 0
    if data.startswith(b"ID3") and len(data) >= 10:
        pos = 10
        for i, value in enumerate(data[6:10]):
            pos += value << (7 * (3 - i))
    header = data[pos : pos + 4]
    if len(header) != 4 or header[0] != 255:
        return None
    mono = header[3] >> 6 == 3
    mpeg1 = header[1] & 0x18 == 0x18
    side_size = (17 if mono else 32) if mpeg1 else (9 if mono else 17)
    mark = pos + 4 + side_size
    if (
        data[mark : mark + 4] in (b"Xing", b"Info")
        and len(data) >= mark + 12
        and data[mark + 7] & 1
    ):
        return int.from_bytes(data[mark + 8 : mark + 12], "big") or None
    return None


def check_ogg(data: bytes) -> None:
    pos = 0
    ended = False
    while pos < len(data):
        if ended or pos + 27 > len(data) or data[pos : pos + 4] != b"OggS":
            raise InputError("Invalid or chained Ogg recording")
        ended = bool(data[pos + 5] & 4)
        start = pos + 27
        payload = start + data[pos + 26]
        pos = payload + sum(data[start:payload])
    if pos != len(data) or not ended:
        raise InputError("Missing final Ogg page")


def _ebml_size(data: bytes, pos: int) -> tuple[int, int | None]:
    if pos >= len(data) or not data[pos]:
        raise InputError("Invalid WebM element")
    width = 9 - data[pos].bit_length()
    stop = pos + width
    if stop > len(data):
        raise InputError("Truncated WebM size")
    mask = (1 << (7 * width)) - 1
    size = int.from_bytes(data[pos:stop], "big") & mask
    return stop, None if size == mask else size


def check_webm(data: bytes) -> None:
    # FFmpeg shares its demuxer between WebM and Matroska. Inspect the EBML DocType.
    start, size = _ebml_size(data, 4)
    if not size or b"\x42\x82\x84webm" not in data[start : start + size]:
        raise InputError("Expected WebM")
    pos = start + size
    if data[pos : pos + 4] != b"\x18\x53\x80\x67":
        raise InputError("Missing WebM segment")
    pos, size = _ebml_size(data, pos + 4)
    end = len(data) if size is None else pos + size
    if end != len(data):
        raise InputError("Incomplete or multiple WebM segments")
    # Live browser recordings may omit the length of the segment or cluster.
    # For an open cluster, continue checking its child elements individually.
    while pos < end:
        width = 9 - data[pos].bit_length()
        if width > 4:
            raise InputError("Invalid WebM element ID")
        element = data[pos : pos + width]
        pos, length = _ebml_size(data, pos + width)
        if length is None:
            if element != b"\x1f\x43\xb6\x75":
                raise InputError("Unknown WebM element length")
        else:
            pos += length
        if pos > end:
            raise InputError("Truncated WebM element")


def check_packet(fmt: str, header: bytes, size: int) -> None:
    """Check complete ADTS and Layer III frames even when the decoder accepts a prefix."""
    if fmt == "AAC":
        if len(header) < 7 or header[0] != 255 or header[1] & 0xF6 != 0xF0:
            raise InputError("Invalid ADTS header")
        expected = (int.from_bytes(header[3:6], "big") >> 5) & 0x1FFF
    else:
        if len(header) < 4 or header[0] != 255 or header[1] & 0xE6 != 0xE2:
            raise InputError("Invalid MP3 header")
        version = (header[1] >> 3) & 3
        rate = (header[2] >> 2) & 3
        index = header[2] >> 4
        if version == 1 or rate == 3 or index in (0, 15):
            raise InputError("Invalid MP3 frame parameters")
        rates = (44100, 48000, 32000)
        frequency = rates[rate] >> {3: 0, 2: 1, 0: 2}[version]
        kbps = (
            (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
            if version == 3
            else (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)
        )
        expected = (144000 if version == 3 else 72000) * kbps[index] // frequency + (
            (header[2] >> 1) & 1
        )
    if size != expected:
        raise InputError("Incomplete audio packet")
