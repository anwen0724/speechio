"""Exceptions safe to report without reproducing task inputs."""


class SpeechIOError(Exception):
    """Base class for failures reported by SpeechIO."""


class InputError(SpeechIOError):
    """Correct the task input before trying again."""


class StorageError(SpeechIOError):
    """Reading or committing a local file failed."""


class DependencyError(SpeechIOError):
    """A required optional dependency is missing or cannot be loaded."""


class ConfigurationError(SpeechIOError):
    """Review the local model, files and device selection."""


class UnsupportedError(SpeechIOError):
    """An explicitly requested capability or combination is not supported."""


class CompatibilityError(SpeechIOError):
    """Voice data is damaged or incompatible with the selected model or format."""


class BusyError(SpeechIOError):
    """This instance is already in use. No task was queued."""


class ClosedError(SpeechIOError):
    """The instance is closing, closed or no longer safe to reuse."""


class ExecutionError(SpeechIOError):
    """Model execution or resource management failed."""


class ResultError(ExecutionError):
    """The returned result does not fulfill the task contract."""
