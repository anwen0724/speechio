"""Static model declarations and selection. No model libraries at import time."""

from collections.abc import Callable

from .._runtime.contracts import Backend, ModelSupport
from ..errors import ConfigurationError
from . import sensevoice, voxcpm


def lookup(model_id: str) -> tuple[ModelSupport, Callable[[], Backend]]:
    if model_id == sensevoice.SUPPORT.model_id:
        return sensevoice.SUPPORT, sensevoice.SenseVoice
    if model_id == voxcpm.SUPPORT.model_id:
        return voxcpm.SUPPORT, voxcpm.VoxCPM
    raise ConfigurationError("Unknown model; check the local model ID and spelling")
