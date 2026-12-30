"""Audio A04 and TTS A06: check both public writers against actual directory contents."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from speechio import Audio, LocalModel, VoiceReference, create_voice
from speechio.errors import InputError, StorageError


@pytest.fixture(params=["audio", "voice"])
def outputs(request, tmp_path: Path, speaker):
    if request.param == "audio":
        return Audio.from_samples(np.ones(8), 8000), Audio.from_samples(np.zeros(8), 16000)
    first = Audio.from_samples(np.ones(2560), 16000)
    model = LocalModel("OpenBMB/VoxCPM2", tmp_path)
    return create_voice(model=model, reference=VoiceReference(first)), create_voice(
        model=model, reference=VoiceReference(first, "test")
    )


def test_missing_filename_cannot_replace_or_create_a_file(tmp_path: Path, outputs) -> None:
    output, _ = outputs
    existing = tmp_path / "original"
    existing.write_bytes(b"old")
    for target in (existing, tmp_path / "new"):
        for separator in {os.sep, "/"}:
            for last in ("", ".", ".."):
                with pytest.raises(InputError):
                    output.save(f"{target}{separator}{last}")
                assert existing.read_bytes() == b"old"
                assert list(tmp_path.iterdir()) == [existing]
    output.save(str(existing))
    assert existing.read_bytes() == output.data


@pytest.mark.parametrize("existing", [True, False])
@pytest.mark.parametrize("failure", ["wrap", "short", "write", "flush", "close", "replace"])
def test_failed_save_is_not_visible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: bool, failure: str, outputs
) -> None:
    output, _ = outputs
    target = tmp_path / "output.bin"
    if existing:
        target.write_bytes(b"old")
    fdopen = os.fdopen
    descriptors = []

    class FaultyWriter:
        def __init__(self, fd: int, mode: str, *, closefd: bool = True) -> None:
            descriptors.append(fd)
            if failure == "wrap":
                raise OSError("stream construction failed")
            self.file = fdopen(fd, mode, closefd=closefd)

        def __enter__(self):
            return self

        def write(self, data: bytes) -> int:
            if failure == "write":
                raise OSError("private content")
            return self.file.write(data[:-1] if failure == "short" else data)

        def __exit__(self, *args: object) -> None:
            try:
                if failure == "flush":
                    raise OSError("flush")
            finally:
                self.file.close()
            if failure == "close":
                raise OSError("close")

    def refuse(src: Path, dst: Path) -> None:
        assert src.read_bytes() == output.data
        assert dst == target
        raise PermissionError("private content")

    with monkeypatch.context() as patch:
        if failure == "replace":
            patch.setattr(os, "replace", refuse)
        else:
            patch.setattr(os, "fdopen", FaultyWriter)
        with pytest.raises(StorageError) as error:
            output.save(target)
    assert "private content" not in str(error.value)
    if failure == "replace":
        assert "PermissionError" in str(error.value)
    else:
        [fd] = descriptors
        with pytest.raises(OSError):
            os.fstat(fd)
    assert list(tmp_path.iterdir()) == ([target] if existing else [])
    if existing:
        assert target.read_bytes() == b"old"
    output.save(target)
    assert target.read_bytes() == output.data
    assert type(output)(target).data == output.data


def test_cleanup_failure_reports_both_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outputs
) -> None:
    target = tmp_path / "output.bin"
    target.write_bytes(b"old")
    other = tmp_path / ".speechio-other.tmp"
    other.write_bytes(b"other")
    output, _ = outputs

    def refuse_replace(src: Path, dst: Path) -> None:
        raise PermissionError("private reason")

    def refuse_unlink(path: Path) -> None:
        assert path != target and path != other
        raise OSError("private path")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", refuse_replace)
        patch.setattr(Path, "unlink", refuse_unlink)
        with pytest.raises(StorageError, match="PermissionError") as caught:
            output.save(target)
    message = str(caught.value)
    assert "temporary file may remain" in message and "private" not in message
    assert target.read_bytes() == b"old" and other.read_bytes() == b"other"
    [leftover] = set(tmp_path.iterdir()) - {target, other}
    assert leftover.read_bytes() == output.data
    output.save(target)
    assert target.read_bytes() == output.data and leftover.exists()


@pytest.mark.parametrize("reject_last", [False, True])
def test_last_successful_replace_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reject_last: bool, outputs
) -> None:
    target = tmp_path / "shared.bin"
    slow, fast = outputs
    ready = Event()
    resume = Event()
    replace = os.replace

    def ordered(src: Path, dst: Path) -> None:
        if src.read_bytes() == slow.data:
            ready.set()
            assert resume.wait(timeout=5)
            if reject_last:
                raise PermissionError
        replace(src, dst)

    monkeypatch.setattr(os, "replace", ordered)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(slow.save, target)
        try:
            assert ready.wait(timeout=5)
            fast.save(target)
            assert target.read_bytes() == fast.data
        finally:
            resume.set()
        if reject_last:
            with pytest.raises(StorageError):
                pending.result(timeout=5)
        else:
            pending.result(timeout=5)
    assert target.read_bytes() == (fast.data if reject_last else slow.data)
    assert list(tmp_path.iterdir()) == [target]
