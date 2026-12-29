"""Local VoxCPM2 synthesis and voice creation, without hub resolution or auto-retries."""

import json
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .._runtime.contracts import ModelSupport, Settings
from ..errors import (
    ConfigurationError,
    DependencyError,
    ExecutionError,
    InputError,
    ResultError,
    SpeechIOError,
)
from ..tts.contracts import SynthesisSupport, VoxCPMOptions
from ..voice.contracts import PreparedVoice, Reference, VoiceData, VoiceDesign
from . import _vox_features as features

_SYNTHESIS = SynthesisSupport(48000, True, 2000, (4, 20), VoxCPMOptions().steps)
SUPPORT = ModelSupport(
    "OpenBMB/VoxCPM2", "voxcpm==2.0.3", ("cpu", "cuda"), synthesis=_SYNTHESIS, voice=features.VOICE
)
_LOCAL = f"{SUPPORT.model_id} (local)"


def _load(settings: Settings) -> Any:
    try:
        if version("voxcpm") != "2.0.3":
            raise DependencyError(f"{_LOCAL}: requires {SUPPORT.library}")
        torch = import_module("torch")
        import_module("safetensors.numpy")
        model_type = import_module("voxcpm.model.voxcpm2").VoxCPM2Model
    except (ImportError, PackageNotFoundError, OSError, RuntimeError) as exc:
        raise DependencyError(
            f"{_LOCAL}: install speechio[voxcpm] and matching PyTorch "
            f"({getattr(exc, 'name', None) or type(exc).__name__})"
        ) from None
    if settings.device == "cuda" and not torch.cuda.is_available():
        raise ConfigurationError(f"{_LOCAL}: CUDA unavailable; check PyTorch and the driver")
    path = settings.directory
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors",
        "audiovae.pth",
    ):
        if not (path / name).is_file():
            raise ConfigurationError(f"{_LOCAL}: missing {name}")
    cfg = json.loads((path / "config.json").read_bytes())
    vae = cfg["audio_vae_config"]
    if (
        cfg["architecture"],
        cfg["max_length"],
        cfg["patch_size"],
        cfg["feat_dim"],
        vae["sample_rate"],
        vae["out_sample_rate"],
    ) != ("voxcpm2", 8192, 4, 64, 16000, 48000):
        raise ConfigurationError(f"{_LOCAL}: incompatible configuration")
    model = model_type.from_local(str(path), device=settings.device, optimize=False)
    if (
        str(model.device),
        model.sample_rate,
        model._encode_sample_rate,
        model._decode_chunk_size,
    ) != (
        settings.device,
        _SYNTHESIS.sample_rate,
        features.VOICE.sample_rate,
        1920,
    ):
        raise ConfigurationError(f"{_LOCAL}: unexpected device or sampling configuration")
    return model


def _target(text: str, voice: PreparedVoice, instruction: str | None) -> str:
    controls: list[str] = []
    if isinstance(voice, VoiceDesign):
        controls.append(voice.description)
    if instruction is not None:
        controls.append(instruction)
    if any("(" in c or ")" in c for c in controls):
        raise InputError("VoxCPM2: omit parentheses in voice description and instruction")
    target = f"({', '.join(controls)}){text}" if controls else text
    features.check_text(target)
    return target


def _generate(model: Any, target: str, voice: PreparedVoice, steps: int) -> NDArray[np.float32]:
    size = len(model.text_tokenizer(target))
    if not 1 <= size <= _SYNTHESIS.max_tokens:
        raise InputError(f"{_LOCAL}: expected 1-{_SYNTHESIS.max_tokens} target tokens")
    budget = min(6 * size + 10, 2000)
    cache = None
    if isinstance(voice, Reference):
        cache = features.extract(model, voice)
    elif isinstance(voice, VoiceData):
        cache = features.unpack(voice)
    if cache is not None:
        prompt = cache.get("prompt_text", "")
        length = len(model.text_tokenizer(prompt + target)) + 1
        length += len(cache["ref_audio_feat"]) + 2 + len(cache.get("audio_feat", ()))
        if length + budget > 8192:
            raise InputError(f"{_LOCAL}: combined input exceeds model context")
    wav, _, generated = model.generate_with_prompt_cache(
        target_text=target,
        prompt_cache=cache,
        inference_timesteps=steps,
        max_len=2000,
        retry_badcase=False,
    )
    count = generated.shape[0]
    if count >= budget:
        raise ResultError(f"{_LOCAL}: generation limit reached; try a shorter text")
    if count < 1 or wav.shape != (1, count * 7680):
        raise ResultError(f"{_LOCAL}: incomplete waveform")
    samples: NDArray[np.float32] = wav.squeeze(0).cpu().numpy()
    if samples.dtype != np.float32:
        raise ResultError(f"{_LOCAL}: unexpected waveform format")
    return samples


class VoxCPM:
    def __init__(self) -> None:
        self._model: Any = None

    def load(self, settings: Settings) -> None:
        try:
            self._model = _load(settings)
        except SpeechIOError:
            raise
        except Exception as exc:
            raise ConfigurationError(
                f"{_LOCAL}: check weights and {settings.device} resources ({type(exc).__name__})"
            ) from None

    def create_voice(self, reference: Reference) -> VoiceData:
        try:
            return features.pack(SUPPORT.model_id, features.extract(self._model, reference))
        except SpeechIOError:
            raise
        except Exception as exc:
            raise ExecutionError(
                f"{_LOCAL}: voice extraction failed ({type(exc).__name__}); reopen the instance"
            ) from None

    def synthesize(
        self,
        text: str,
        voice: PreparedVoice,
        instruction: str | None,
        options: VoxCPMOptions | None,
    ) -> NDArray[np.float32]:
        target = _target(text, voice, instruction)
        try:
            return _generate(self._model, target, voice, (options or VoxCPMOptions()).steps)
        except SpeechIOError:
            raise
        except Exception as exc:
            raise ExecutionError(
                f"{_LOCAL}: synthesis failed ({type(exc).__name__}); reopen the instance"
            ) from None

    def close(self) -> None:
        self._model = None
