"""VoxCPM2's two voice formats. Only data, never executable model objects."""

import io
from importlib import import_module
from typing import Any, TypeGuard

import numpy as np
from numpy.typing import NDArray

from ..errors import (
    CompatibilityError,
    DependencyError,
    ExecutionError,
    InputError,
    ResultError,
    UnsupportedError,
)
from ..tts.voice import data
from ..tts.voice.contracts import Reference, VoiceData, VoiceReference, VoiceSupport

type Cache = dict[str, Any]
type Arrays = dict[str, NDArray[Any]]
MAX_TEXT_TOKENS = 2000
_REFERENCE = {"ref_audio_feat"}
_WITH_TEXT = _REFERENCE | {"audio_feat", "prompt_text"}


def check_text(text: str, *, reserve: int = 0) -> None:
    if not text.strip() or len(text) + reserve > 8192 or "<|" in text or "\0" in text:
        raise InputError("VoxCPM2: check text length or reserved control markers")
    try:
        text.encode("utf-8")
    except UnicodeError:
        raise InputError("VoxCPM2: invalid Unicode text") from None


def control_prefix(description: str | None, instruction: str | None) -> str:
    controls = [c for c in (description, instruction) if c is not None]
    return f"({', '.join(controls)})" if controls else ""


class _VoxVoice(VoiceSupport):
    __slots__ = ()
    check_reference = staticmethod(check_text)

    def accepts_codec(self, codec: str) -> bool:
        return codec in (self.reference_codec, self.with_text_codec)

    def created_codec(self, reference: VoiceReference | None, description: str | None) -> str:
        if reference is None or description is not None:
            raise ResultError("VoxCPM2: invalid creation conditions")
        return self.clone_codec(reference.text is not None)

    def clone_codec(self, with_text: bool) -> str:
        codec = self.with_text_codec if with_text else self.reference_codec
        if codec is None:
            raise ResultError("VoxCPM2: missing feature format")
        return codec

    def check_combination(
        self,
        model_id: str,
        *,
        creating: bool,
        voice: VoiceData | None,
        reference: VoiceReference | None,
        description: str | None,
        instruction: str | None,
    ) -> None:
        if voice is not None and reference is not None:
            raise UnsupportedError(f"{model_id}: cannot combine voice and reference")
        if description is not None and (reference is not None or voice is not None):
            source = "reference" if reference is not None else "voice data"
            raise UnsupportedError(f"{model_id}: cannot combine {source} and description")
        with_text = (reference is not None and reference.text is not None) or (
            voice is not None and voice.codec == self.with_text_codec
        )
        if with_text and instruction is not None and not self.instruction_with_text:
            raise UnsupportedError(f"{model_id}: cannot combine reference text and instruction")
        for control in (description, instruction):
            if control is not None and ("(" in control or ")" in control):
                raise InputError(
                    f"{model_id}: omit parentheses in voice description and instruction"
                )
        prefix = control_prefix(description, instruction)
        if prefix:
            # Even the shortest valid target needs one character after the controls.
            check_text(prefix, reserve=1)


VOICE = _VoxVoice(
    direct=("unspecified", "design", "reference", "with_text"),
    creation=("reference", "with_text"),
    presets=(),
    sample_rate=16000,
    min_seconds=0.16,
    max_seconds=30,
    reference_codec="vox2-ref-1",
    with_text_codec="vox2-ref-text-1",
    instruction_with_text=False,
)


def _check_tokens(model: Any, text: str) -> None:
    if len(model.text_tokenizer(text)) > MAX_TEXT_TOKENS:
        raise InputError(f"VoxCPM2: reference text exceeds {MAX_TEXT_TOKENS} tokens")


def _is_cache(value: object) -> TypeGuard[Cache]:
    return isinstance(value, dict)


def extract(model: Any, reference: Reference) -> tuple[Cache, Arrays]:
    text = reference.text
    if text is not None:
        _check_tokens(model, text)
    wav = reference.audio.data
    cache = model.build_prompt_cache(
        reference_wav_path=io.BytesIO(wav),
        prompt_text=text,
        prompt_wav_path=io.BytesIO(wav) if text is not None else None,
    )
    mode = "ref_continuation" if text is not None else "reference"
    if not _is_cache(cache) or not isinstance(cache.get("mode"), str) or cache["mode"] != mode:
        raise ResultError("VoxCPM2: unexpected voice mode")
    expected = (reference.audio.frames + 2559) // 2560
    # Direct synthesis consumes the original tensors. Validate their logical
    # values here too, before either generation or serialization can use them.
    try:
        keys = _WITH_TEXT if text is not None else _REFERENCE
        if cache.keys() != keys | {"mode"}:
            raise ValueError
        if text is not None and (
            not isinstance(cache["prompt_text"], str) or cache["prompt_text"] != text
        ):
            raise ValueError
        arrays: Arrays = {"ref_audio_feat": cache["ref_audio_feat"].cpu().numpy()}
        if text is not None:
            arrays["audio_feat"] = cache["audio_feat"].cpu().numpy()
            arrays["prompt_text"] = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
        _validate_features(arrays)
        if len(arrays["ref_audio_feat"]) != expected:
            raise ValueError
    except (AttributeError, KeyError, TypeError, ValueError, InputError):
        raise ResultError("VoxCPM2: invalid extracted features") from None
    return cache, arrays


def _validate_features(arrays: Arrays) -> None:
    ref = arrays["ref_audio_feat"]
    if ref.ndim != 3 or not 1 <= len(ref) <= 188 or ref.shape[1:] != (4, 64):
        raise ValueError
    for key in arrays.keys() - {"prompt_text"}:
        value = arrays[key]
        if value.shape != ref.shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError


def _decode_text(encoded: NDArray[Any]) -> str:
    if encoded.ndim != 1 or encoded.dtype != np.uint8 or len(encoded) > 32768:
        raise ValueError
    text = encoded.tobytes().decode("utf-8")
    check_text(text)
    return text


def pack(model_id: str, arrays: Arrays) -> VoiceData:
    # The encoder permutes its axes. The serializer consumes dense C-order
    # memory, not the logical axis order of a strided NumPy view.
    dense = {key: np.ascontiguousarray(value) for key, value in arrays.items()}
    payload = import_module("safetensors.numpy").save(dense)
    codec = VOICE.clone_codec("prompt_text" in arrays)
    return data.pack(model_id, codec, payload)


def unpack(model: Any, voice: VoiceData) -> Cache:
    with_text = voice.codec == VOICE.with_text_codec
    try:
        format_error = import_module("safetensors").SafetensorError
        codec = import_module("safetensors.numpy")
    except (ImportError, OSError):
        raise DependencyError("OpenBMB/VoxCPM2 (local): cannot load safetensors") from None
    try:
        arrays: Arrays = codec.load(data.payload(voice))
        if arrays.keys() != (_WITH_TEXT if with_text else _REFERENCE):
            raise ValueError
        _validate_features(arrays)
        text = _decode_text(arrays["prompt_text"]) if with_text else None
    except MemoryError:
        raise ExecutionError(
            "OpenBMB/VoxCPM2 (local): voice restoration failed (MemoryError); "
            "free memory and reopen the instance"
        ) from None
    except (format_error, KeyError, ValueError, InputError):
        raise CompatibilityError("VoxCPM2: invalid or incompatible voice features") from None
    if text is not None:
        try:
            _check_tokens(model, text)
        except InputError:
            raise CompatibilityError("VoxCPM2: incompatible reference text length") from None
    torch = import_module("torch")
    cache: Cache = {
        "mode": "reference",
        "ref_audio_feat": torch.from_numpy(arrays["ref_audio_feat"].copy()),
    }
    if text is not None:
        cache.update(
            mode="ref_continuation",
            prompt_text=text,
            audio_feat=torch.from_numpy(arrays["audio_feat"].copy()),
        )
    return cache
