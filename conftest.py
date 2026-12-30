"""A narrow model double; keep real SDK orchestration, codecs and audio conversions."""

import io
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from speechio import Audio
from speechio._adapters import voxcpm


class ArrayTensor:
    def __init__(self, values: np.ndarray) -> None:
        self.values = values
        self.shape = values.shape

    def __len__(self) -> int:
        return len(self.values)

    def cpu(self) -> "ArrayTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self.values

    def squeeze(self, dim: int) -> "ArrayTensor":
        return ArrayTensor(self.values.squeeze(dim))


class Speaker:
    def __init__(self) -> None:
        self.extractions = 0
        self.references: list[Audio] = []
        self.requests: list[dict[str, Any]] = []
        self.samples = np.ones((1, 7680), dtype=np.float32)
        self.count = 1
        self.fail = False

    def text_tokenizer(self, text: str) -> list[str]:
        return list(text)

    def build_prompt_cache(
        self,
        reference_wav_path: io.BytesIO,
        prompt_text: str | None,
        prompt_wav_path: io.BytesIO | None,
    ) -> dict[str, Any]:
        self.extractions += 1
        audio = Audio(reference_wav_path.read())
        self.references.append(audio)
        assert audio.channels == 1 and audio.sample_rate == 16000
        # VoxCPM2 returns a permuted view, not C-contiguous samples.
        count = (audio.frames + 2559) // 2560
        values = (
            np.arange(64 * count * 4, dtype=np.float32).reshape(64, count, 4).transpose(1, 2, 0)
        )
        cache: dict[str, Any] = {"mode": "reference", "ref_audio_feat": ArrayTensor(values)}
        if prompt_text is not None:
            assert prompt_wav_path and prompt_wav_path.read() == audio.data
            cache.update(
                mode="ref_continuation", audio_feat=ArrayTensor(-values), prompt_text=prompt_text
            )
        else:
            assert prompt_wav_path is None
        return cache

    def generate_with_prompt_cache(self, **kwargs: Any) -> tuple[ArrayTensor, None, np.ndarray]:
        self.requests.append(kwargs)
        if self.fail:
            raise RuntimeError("sensitive text")
        return ArrayTensor(self.samples), None, np.zeros((self.count, 4, 64), dtype=np.float32)


@pytest.fixture
def speaker(monkeypatch: pytest.MonkeyPatch) -> Speaker:
    backend = Speaker()
    monkeypatch.setattr(voxcpm, "_load", lambda settings: backend)

    def use_test_tensor(name: str) -> Any:
        if name == "torch":
            return SimpleNamespace(from_numpy=ArrayTensor)
        return import_module(name)

    monkeypatch.setattr(voxcpm.features, "import_module", use_test_tensor)
    return backend
