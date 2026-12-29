"""Selection and ownership of local models."""

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .._adapters import bindings, lookup
from ..errors import ConfigurationError
from .contracts import ModelSupport, Settings
from .lifecycle import Instance


def list_models() -> tuple[ModelSupport, ...]:
    """List all models supported by this SDK version, regardless of local availability."""
    return tuple(info for info, _ in bindings())


def support(model_id: str) -> ModelSupport:
    """Query the SDK's support for a model without loading its optional libraries."""
    return lookup(model_id)[0]


@dataclass(frozen=True, slots=True)
class LocalModel:
    """Explicit local execution. Provide the trusted model directory, not a URL."""

    model_id: str
    directory: str | Path
    device: str = "cpu"

    def open(self) -> Instance:
        capabilities, build = lookup(self.model_id)
        if self.device not in capabilities.devices:
            raise ConfigurationError(
                f"{self.model_id} (local): available devices: {capabilities.devices}"
            )
        if not self.directory:
            raise ConfigurationError(f"{self.model_id} (local): specify a model directory")
        try:
            directory = Path(self.directory).resolve(strict=True)
            if not directory.is_dir():
                raise NotADirectoryError
        except (OSError, TypeError, ValueError, RuntimeError):
            raise ConfigurationError(f"{self.model_id} (local): invalid model directory") from None
        return Instance(capabilities, Settings(directory, self.device), build())


@contextmanager
def using(model: LocalModel | Instance) -> Generator[Instance, None, None]:
    if isinstance(model, Instance):
        yield model
    elif type(model) is LocalModel:
        with model.open() as instance:
            yield instance
    else:
        raise ConfigurationError("Expected a LocalModel or its open instance")
