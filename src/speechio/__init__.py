"""SpeechIO: speech processing for Python applications."""

from typing import TYPE_CHECKING

from .audio import Audio
from .errors import SpeechIOError

if TYPE_CHECKING:
    from ._api import create_voice, recognize, synthesize
    from ._runtime.contracts import ModelSupport
    from ._runtime.create import LocalModel, list_models, support
    from ._runtime.lifecycle import Instance, State
    from .asr import Recognition, TimeSpan
    from .tts import VoxCPMOptions
    from .tts.voice import VoiceClone, VoiceData, VoiceDesign

__all__ = [
    "Audio",
    "Instance",
    "LocalModel",
    "ModelSupport",
    "Recognition",
    "SpeechIOError",
    "State",
    "TimeSpan",
    "VoiceClone",
    "VoiceData",
    "VoiceDesign",
    "VoxCPMOptions",
    "create_voice",
    "list_models",
    "recognize",
    "support",
    "synthesize",
]


def __getattr__(name: str) -> object:
    # Importing a feature's data types must not assemble the entire SDK.
    if name in {"list_models", "support", "LocalModel"}:
        from ._runtime import create

        return getattr(create, name)
    if name in {"Instance", "State"}:
        from ._runtime import lifecycle

        return getattr(lifecycle, name)
    if name == "ModelSupport":
        from ._runtime.contracts import ModelSupport

        return ModelSupport
    if name in {"Recognition", "TimeSpan"}:
        from . import asr

        return getattr(asr, name)
    if name in {"VoiceClone", "VoiceData", "VoiceDesign"}:
        from .tts import voice

        return getattr(voice, name)
    if name == "VoxCPMOptions":
        from .tts import VoxCPMOptions

        return VoxCPMOptions
    if name in {"recognize", "synthesize", "create_voice"}:
        from . import _api

        return getattr(_api, name)
    raise AttributeError(name)
