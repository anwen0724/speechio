# Only the libsndfile interface used by Audio.
from io import BytesIO
from typing import Self

import numpy as np
from numpy.typing import NDArray

class SoundFileError(Exception): ...

class SoundFile:
    format: str
    subtype: str
    frames: int
    channels: int
    samplerate: int
    def __init__(self, file: BytesIO) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(self, *args: object) -> None: ...
    def read(self, frames: int, *, dtype: str, always_2d: bool) -> NDArray[np.float64]: ...

def write(
    file: BytesIO,
    data: NDArray[np.float32 | np.float64],
    samplerate: int,
    *,
    format: str,
    subtype: str,
) -> None: ...
