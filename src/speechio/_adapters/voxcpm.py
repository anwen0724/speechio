"""Local VoxCPM2 synthesis and voice creation, without hub resolution or auto-retries."""

import json
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import Any, TypeGuard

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
    UnsupportedError,
)
from ..tts.contracts import SynthesisSupport, Target, VoxCPMOptions
from ..tts.voice.contracts import Reference, VoiceData
from . import _vox_features as features


class _VoxSynthesis(SynthesisSupport):
    __slots__ = ()

    def check_options(self, model_id: str, options: VoxCPMOptions) -> None:
        if type(options) is not VoxCPMOptions or self.steps is None:
            raise UnsupportedError(f"{model_id}: expected VoxCPMOptions")
        low, high = self.steps
        if type(options.steps) is not int or not low <= options.steps <= high:
            raise InputError(f"{model_id}: expected {low}-{high} synthesis steps")

    @staticmethod
    def prepare_target(text: str, description: str | None, instruction: str | None) -> Target:
        target = features.control_prefix(description, instruction) + text
        features.check_text(target)
        return Target(target)


_SYNTHESIS = _VoxSynthesis(48000, True, features.MAX_TEXT_TOKENS, (4, 20), VoxCPMOptions().steps)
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

    # VoxCPM 2.0.3 builds cls in from_local, then discards the result of
    # load_state_dict(strict=False). Inspect that result on this instance
    # only; optional buffers are not required model parameters.
    class CheckedModel(model_type):
        weights_checked = False

        def load_state_dict(self, *args: Any, **kwargs: Any) -> Any:
            report = model_type.load_state_dict(self, *args, **kwargs)
            missing: set[str] = set(report.missing_keys)
            if any(name in missing for name, _ in self.named_parameters()):
                raise ConfigurationError(f"{_LOCAL}: missing required model parameters")
            self.weights_checked = True
            return report

    model = CheckedModel.from_local(str(path), device=settings.device, optimize=False)
    if not isinstance(model, CheckedModel) or not model.weights_checked:
        raise ConfigurationError(f"{_LOCAL}: cannot verify loaded model parameters")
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


def _is_tuple(value: object) -> TypeGuard[tuple[Any, ...]]:
    return isinstance(value, tuple)


def _shape(tensor: object) -> tuple[int, ...]:
    shape = getattr(tensor, "shape", None)
    if not _is_tuple(shape) or not all(type(dim) is int for dim in shape):
        raise ResultError(f"{_LOCAL}: invalid tensor shape")
    return shape


def _is_array(value: object) -> TypeGuard[NDArray[Any]]:
    return isinstance(value, np.ndarray)


def _generate(
    model: Any, target: str, voice: Reference | VoiceData | None, steps: int
) -> NDArray[np.float32]:
    size = len(model.text_tokenizer(target))
    if not 1 <= size <= _SYNTHESIS.max_tokens:
        raise InputError(f"{_LOCAL}: expected 1-{_SYNTHESIS.max_tokens} target tokens")
    budget = min(6 * size + 10, 2000)
    cache = None
    if isinstance(voice, Reference):
        cache, _ = features.extract(model, voice)
    elif isinstance(voice, VoiceData):
        cache = features.unpack(model, voice)
    if cache is not None:
        prompt = cache.get("prompt_text", "")
        length = len(model.text_tokenizer(prompt + target)) + 1
        length += len(cache["ref_audio_feat"]) + 2 + len(cache.get("audio_feat", ()))
        if length + budget > 8192:
            raise InputError(f"{_LOCAL}: combined input exceeds model context")
    response = model.generate_with_prompt_cache(
        target_text=target,
        prompt_cache=cache,
        inference_timesteps=steps,
        max_len=2000,
        retry_badcase=False,
    )
    if not _is_tuple(response) or len(response) != 3:
        raise ResultError(f"{_LOCAL}: malformed synthesis response")
    wav, _, generated = response
    shape = _shape(generated)
    if len(shape) != 3 or shape[1:] != (4, 64):
        raise ResultError(f"{_LOCAL}: invalid generation features")
    count = shape[0]
    if count >= budget:
        raise ResultError(f"{_LOCAL}: generation limit reached; try a shorter text")
    if count < 1 or _shape(wav) != (1, count * 7680):
        raise ResultError(f"{_LOCAL}: incomplete waveform")
    try:
        samples = wav.squeeze(0).cpu().numpy()
    except (AttributeError, TypeError, ValueError):
        raise ResultError(f"{_LOCAL}: malformed waveform") from None
    if (
        not _is_array(samples)
        or np.ma.isMaskedArray(samples)
        or samples.dtype != np.float32
        or samples.shape != (count * 7680,)
    ):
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

    def create_voice(self, *, reference: Reference | None, description: str | None) -> VoiceData:
        if reference is None or description is not None:
            raise ResultError(f"{_LOCAL}: invalid creation conditions")
        try:
            _, arrays = features.extract(self._model, reference)
            return features.pack(SUPPORT.model_id, arrays)
        except SpeechIOError:
            raise
        except Exception as exc:
            raise ExecutionError(
                f"{_LOCAL}: voice extraction failed ({type(exc).__name__}); reopen the instance"
            ) from None

    def synthesize(
        self,
        target: Target,
        *,
        voice: VoiceData | None,
        reference: Reference | None,
        options: VoxCPMOptions | None,
    ) -> NDArray[np.float32]:
        try:
            return _generate(
                self._model,
                target.text,
                reference if reference is not None else voice,
                (options or VoxCPMOptions()).steps,
            )
        except SpeechIOError:
            raise
        except Exception as exc:
            raise ExecutionError(
                f"{_LOCAL}: synthesis failed ({type(exc).__name__}); reopen the instance"
            ) from None

    def close(self) -> None:
        self._model = None
