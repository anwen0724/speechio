"""A04: exercise the real directory and observe the last successful replacement."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from speechio import Audio
from speechio.errors import StorageError


@pytest.mark.parametrize("existing", [True, False])
@pytest.mark.parametrize("failure", ["wrap", "short", "write", "flush", "close", "replace"])
def test_failed_save_is_not_visible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: bool, failure: str
) -> None:
    audio = Audio.from_samples(np.ones(8), 8000)
    target = tmp_path / "output.wav"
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
        raise PermissionError("private content")

    with monkeypatch.context() as patch:
        if failure == "replace":
            patch.setattr(os, "replace", refuse)
        else:
            patch.setattr(os, "fdopen", FaultyWriter)
        with pytest.raises(StorageError) as error:
            audio.save(target)
    assert "private content" not in str(error.value)
    if failure != "replace":
        [fd] = descriptors
        with pytest.raises(OSError):
            os.fstat(fd)
    assert list(tmp_path.iterdir()) == ([target] if existing else [])
    if existing:
        assert target.read_bytes() == b"old"
    audio.save(target)
    assert target.read_bytes() == audio.data


def test_cleanup_failure_reports_both_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "output.wav"
    target.write_bytes(b"old")
    other = tmp_path / ".speechio-other.tmp"
    other.write_bytes(b"other")
    audio = Audio.from_samples(np.ones(8), 8000)

    def refuse_replace(src: Path, dst: Path) -> None:
        raise PermissionError("private reason")

    def refuse_unlink(path: Path) -> None:
        assert path != target and path != other
        raise OSError("private path")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", refuse_replace)
        patch.setattr(Path, "unlink", refuse_unlink)
        with pytest.raises(StorageError, match="PermissionError") as caught:
            audio.save(target)
    message = str(caught.value)
    assert "temporary file may remain" in message and "private" not in message
    assert target.read_bytes() == b"old" and other.read_bytes() == b"other"
    [leftover] = set(tmp_path.iterdir()) - {target, other}
    assert leftover.read_bytes() == audio.data
    audio.save(target)
    assert target.read_bytes() == audio.data and leftover.exists()


@pytest.mark.parametrize("reject_last", [False, True])
def test_last_successful_replace_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reject_last: bool
) -> None:
    target = tmp_path / "shared.wav"
    slow = Audio.from_samples(np.ones(4), 16000)
    fast = Audio.from_samples(np.zeros(8), 16000)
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
