"""Voice materials and static admission, independent of model resources."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from ...audio import Audio, AudioSource
from ...errors import CompatibilityError, InputError, UnsupportedError
from .._text import normalize
from .data import VoiceData as VoiceData


@dataclass(frozen=True, slots=True, repr=False)
class VoiceReference:
    """A recording and its optional transcript. Paths are read only when used."""

    audio: AudioSource
    text: str | None = None
    mix_down: bool = field(default=False, kw_only=True)


def _check_source(source: object, mix_down: object) -> None:
    if not isinstance(source, (Audio, str, Path, bytes)):
        raise InputError("Expected audio, a local path or encoded audio bytes")
    if type(mix_down) is not bool:
        raise InputError("Expected a boolean mix_down")


type VoiceCondition = Literal["unspecified", "design", "reference", "with_text"]


@dataclass(frozen=True, slots=True)
class VoiceSupport(ABC):
    direct: tuple[VoiceCondition, ...]
    creation: tuple[VoiceCondition, ...]
    presets: tuple[str, ...]
    sample_rate: int
    min_seconds: float
    max_seconds: float
    reference_codec: str | None = None
    with_text_codec: str | None = None
    instruction_with_text: bool = False
    design: bool = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "design", "design" in self.direct)

    @abstractmethod
    def check_combination(
        self,
        model_id: str,
        *,
        creating: bool,
        voice: VoiceData | None,
        reference: VoiceReference | None,
        description: str | None,
        instruction: str | None,
    ) -> None: ...

    @abstractmethod
    def accepts_codec(self, codec: str) -> bool: ...

    @abstractmethod
    def created_codec(self, reference: VoiceReference | None, description: str | None) -> str: ...

    @staticmethod
    @abstractmethod
    def check_reference(text: str) -> None: ...


def check_conditions(
    support: VoiceSupport | None,
    model_id: str,
    *,
    creating: bool,
    voice: object,
    reference: object,
    description: str | None,
    instruction: str | None,
) -> None:
    """Check the requested result and materials without opening the recording."""
    if description is not None:
        description = normalize(description, "voice description")
    if creating and reference is None and description is None:
        raise InputError("Supply a reference or description to create voice data")
    if creating and (support is None or not support.creation):
        raise UnsupportedError(f"{model_id}: voice creation is not supported")
    if support is None:
        if voice is not None or reference is not None or description is not None:
            raise UnsupportedError(f"{model_id}: voice selection is not supported")
        return
    allowed = support.creation if creating else support.direct
    if voice is not None:
        if not isinstance(voice, VoiceData):
            raise InputError("Expected VoiceData for voice")
        if voice.model_id != model_id or not support.accepts_codec(voice.codec):
            raise CompatibilityError(f"{model_id}: incompatible voice model or format")
    if reference is not None:
        if not isinstance(reference, VoiceReference):
            raise InputError("Expected VoiceReference for reference")
        _check_source(reference.audio, reference.mix_down)
        if reference.text is not None:
            text = normalize(reference.text, "reference text")
            if "with_text" not in allowed:
                raise UnsupportedError(f"{model_id}: reference with text is not supported")
            support.check_reference(text)
        elif "reference" not in allowed:
            if "with_text" in allowed:
                raise InputError(f"{model_id}: supply reference text for this task")
            raise UnsupportedError(f"{model_id}: reference audio is not supported")
    elif voice is None:
        if description is not None and "design" not in allowed:
            raise UnsupportedError(f"{model_id}: description alone is not supported for this task")
        if description is None and "unspecified" not in allowed:
            raise InputError(f"{model_id}: supply a voice condition")
    support.check_combination(
        model_id,
        creating=creating,
        voice=voice,
        reference=reference,
        description=description,
        instruction=instruction,
    )


@dataclass(frozen=True, slots=True, repr=False)
class Reference:
    """Validated mono audio and normalized transcript, private to one call."""

    audio: Audio
    text: str | None


@runtime_checkable
class VoiceCreator(Protocol):
    def create_voice(
        self, *, reference: Reference | None, description: str | None
    ) -> VoiceData: ...
