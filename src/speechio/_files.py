"""Bounded binary input and same-directory file replacement."""

import os
import stat
from pathlib import Path
from uuid import uuid4

from .errors import InputError, StorageError


def read_bytes(source: object, limit: int) -> bytes:
    if isinstance(source, bytes):
        data = source
    elif isinstance(source, (str, Path)):
        path = Path(source)
        try:
            entry = path.stat()
            if not stat.S_ISREG(entry.st_mode):
                raise InputError("Expected a regular file")
            if entry.st_size > limit:
                raise InputError(f"File exceeds {limit} bytes")
            with path.open("rb") as stream:
                data = stream.read(entry.st_size + 1)
                if len(data) != entry.st_size:
                    raise StorageError("File size changed during read")
        except (OSError, ValueError) as exc:
            raise StorageError(f"Cannot read file ({type(exc).__name__})") from None
    else:
        raise InputError("Expected a local path or encoded bytes")
    if not data or len(data) > limit:
        raise InputError(f"Expected between 1 and {limit} bytes")
    return data


def save_bytes(target: object, data: bytes) -> None:
    if not isinstance(target, (str, Path)):
        raise InputError("Expected a destination path")
    # Path would silently turn "file/" and "file/." into the existing file.
    if os.path.basename(target) in ("", ".", ".."):
        raise InputError("Expected a file name")
    path = Path(target)
    temporary = path.with_name(f".speechio-{uuid4().hex}.tmp")
    pending = False
    try:
        # Use a single exclusive create. On Windows tempfile can keep retrying
        # name generation on PermissionError in a write-protected directory.
        fd = os.open(
            temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600
        )
        pending = True
        # Own the descriptor even if construction of the buffered stream fails.
        try:
            with os.fdopen(fd, "wb", closefd=False) as stream:
                if stream.write(data) != len(data):
                    raise StorageError("Incomplete write")
        finally:
            os.close(fd)
        os.replace(temporary, path)
    except BaseException as exc:
        # Clean up even on interruption, but translate only storage failures.
        warning = ""
        if pending:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                warning = "; a temporary file may remain in the destination directory"
        if isinstance(exc, StorageError):
            raise StorageError(f"{exc}{warning}") from None
        if isinstance(exc, (OSError, ValueError)):
            raise StorageError(f"Cannot save file ({type(exc).__name__}){warning}") from None
        raise
