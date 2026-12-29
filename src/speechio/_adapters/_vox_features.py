"""VoxCPM2's two voice formats. Only data, never executable model objects."""

import io
from importlib import import_module
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..errors import CompatibilityError, InputError, ResultError
from ..voice import data
from ..voice.contracts import Reference, VoiceData, VoiceSupport

VOICE = VoiceSupport(True, 16000, 0.16, 30, "vox2-ref-1", "vox2-ref-text-1", False)
type Cache = dict[str, Any]
type Arrays = dict[str, NDArray[Any]]


def check_text(text: str) -> None:
    if not text.strip() or len(text) > 8192 or "<|" in text or "\0" in text:
        raise InputError("VoxCPM2: check text length or reserved control markers")
    try:
        text.encode("utf-8")
    except UnicodeError:
        raise InputError("VoxCPM2: invalid Unicode text") from None


def extract(model: Any, reference: Reference) -> Cache:
    text = reference.text
    if text is not None:
        check_text(text)
        if len(model.text_tokenizer(text)) > 2000:
            raise InputError("VoxCPM2: reference text exceeds 2000 tokens")
    wav = reference.audio.data
    cache: Cache = model.build_prompt_cache(
        reference_wav_path=io.BytesIO(wav),
        prompt_text=text,
        prompt_wav_path=io.BytesIO(wav) if text is not None else None,
    )
    if cache.get("mode") != ("ref_continuation" if text is not None else "reference"):
        raise ResultError("VoxCPM2: unexpected voice mode")
    expected = (reference.audio.frames + 2559) // 2560
    if cache.get("prompt_text") != text or cache["ref_audio_feat"].shape[0] != expected:
        raise ResultError("VoxCPM2: incomplete reference")
    return cache


def _validate(arrays: Arrays, with_text: bool) -> str | None:
    keys = {"ref_audio_feat"}
    if with_text:
        keys.update(("audio_feat", "prompt_text"))
    if set(arrays) != keys:
        raise ValueError
    ref = arrays["ref_audio_feat"]
    if ref.ndim != 3 or not 1 <= len(ref) <= 188 or ref.shape[1:] != (4, 64):
        raise ValueError
    for key in keys - {"prompt_text"}:
        value = arrays[key]
        if value.shape != ref.shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError
    if not with_text:
        return None
    encoded = arrays["prompt_text"]
    if encoded.ndim != 1 or encoded.dtype != np.uint8 or len(encoded) > 32768:
        raise ValueError
    text = encoded.tobytes().decode("utf-8")
    check_text(text)
    return text


def pack(model_id: str, cache: Cache) -> VoiceData:
    with_text = cache["mode"] == "ref_continuation"
    arrays: Arrays = {"ref_audio_feat": cache["ref_audio_feat"].cpu().numpy()}
    if with_text:
        arrays["audio_feat"] = cache["audio_feat"].cpu().numpy()
        arrays["prompt_text"] = np.frombuffer(cache["prompt_text"].encode("utf-8"), dtype=np.uint8)
    try:
        _validate(arrays, with_text)
    except (ValueError, InputError):
        raise ResultError("VoxCPM2: invalid extracted features") from None
    # The encoder permutes its axes. The serializer consumes dense C-order
    # memory, not the logical axis order of a strided NumPy view.
    dense = {key: np.ascontiguousarray(value) for key, value in arrays.items()}
    payload = import_module("safetensors.numpy").save(dense)
    codec = VOICE.with_text_codec if with_text else VOICE.reference_codec
    return data.pack(model_id, codec, payload)


def unpack(voice: VoiceData) -> Cache:
    with_text = voice.codec == VOICE.with_text_codec
    try:
        arrays: Arrays = import_module("safetensors.numpy").load(data.payload(voice))
        text = _validate(arrays, with_text)
    except Exception:
        raise CompatibilityError("VoxCPM2: invalid or incompatible voice features") from None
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
