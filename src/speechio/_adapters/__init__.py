"""Static model declarations and selection. No model libraries at import time."""

from collections.abc import Callable

from .._runtime.contracts import Backend, ModelSupport
from ..errors import ConfigurationError
from . import sensevoice, voxcpm

type Binding = tuple[ModelSupport, Callable[[], Backend]]


def bindings() -> tuple[Binding, ...]:
    return (
        (sensevoice.SUPPORT, sensevoice.SenseVoice),
        (voxcpm.SUPPORT, voxcpm.VoxCPM),
    )


def lookup(model_id: object) -> Binding:
    if not isinstance(model_id, str):
        raise ConfigurationError("Expected a local model ID string")
    for info, build in bindings():
        if info.model_id == model_id:
            return info, build
    raise ConfigurationError("Unknown model; check the local model ID and spelling")
