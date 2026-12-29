"""One exclusive resource per instance; never hold the state lock during inference."""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from enum import StrEnum
from functools import wraps
from threading import Lock
from typing import Self

from ..errors import BusyError, ClosedError, ExecutionError, ResultError, SpeechIOError
from .contracts import Backend, ModelSupport, Settings


def model_boundary[**P, T](operation: Callable[P, T]) -> Callable[P, T]:
    """Detach SDK frames only after the task and its cleanup have unwound."""

    @wraps(operation)
    def call(*args: P.args, **kwargs: P.kwargs) -> T:
        try:
            return operation(*args, **kwargs)
        except SpeechIOError as error:
            # "from None" only suppresses display. A retained traceback or
            # original exception can keep the model and private inputs alive.
            # Python 3.12 reraises with the edited traceback, keeping notes.
            error.__context__ = error.__cause__ = error.__traceback__ = None
            raise

    return call


class State(StrEnum):
    IDLE = "idle"
    READY = "ready"
    BUSY = "busy"
    CLOSING = "closing"
    CLOSED = "closed"
    FAILED = "failed"


def check_available(state: State, model_id: str) -> None:
    """Reject a snapshot without reserving anything. acquire repeats this under the lock."""
    if state is State.BUSY:
        raise BusyError(f"{model_id}: instance busy")
    if state not in (State.IDLE, State.READY):
        raise ClosedError(f"Instance {state}; open a new instance")


class Instance:
    """Use LocalModel.open() to obtain an instance; ownership stays with the caller."""

    def __init__(self, support: ModelSupport, settings: Settings, backend: Backend):
        self._support = support
        self._settings = settings
        self._backend = backend
        self._state = State.IDLE
        self._lock = Lock()

    @property
    def capabilities(self) -> ModelSupport:
        return self._support

    @property
    def device(self) -> str:
        return self._settings.device

    @property
    def state(self) -> State:
        with self._lock:
            return self._state

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: BaseException | None, tb: object) -> None:
        try:
            self.close()
        except ExecutionError as cleanup:
            if exc is None:
                raise
            exc.add_note(str(cleanup))

    @model_boundary
    def prepare(self) -> None:
        """Load now, instead of at first use."""
        with self.acquire():
            pass

    def _release(self, final: State, primary: BaseException | None = None) -> None:
        try:
            self._backend.close()
        except BaseException as cause:
            with self._lock:
                self._state = State.FAILED
            if not isinstance(cause, Exception):
                # An interrupted release has no pending worker to finish it.
                raise
            message = f"{self._support.model_id}: release failed ({type(cause).__name__})"
            if primary is None:
                raise ExecutionError(message) from None
            primary.add_note(message)
        else:
            with self._lock:
                self._state = State.CLOSED if self._state is State.CLOSING else final

    @model_boundary
    def close(self) -> None:
        """Stop admission immediately. An in-flight user releases the model on exit."""
        with self._lock:
            if self._state in (State.CLOSED, State.CLOSING):
                return
            if self._state is State.IDLE:
                self._state = State.CLOSED
                return
            occupied = self._state is State.BUSY
            self._state = State.CLOSING
        if not occupied:
            self._release(State.CLOSED)

    @contextmanager
    def acquire(self) -> Generator[Backend, None, None]:
        """Internal lease for one SDK task."""
        with self._lock:
            previous = self._state
            check_available(previous, self._support.model_id)
            self._state = State.BUSY

        if previous is State.IDLE:
            try:
                self._backend.load(self._settings)
            except BaseException as exc:
                self._release(State.IDLE, exc)
                raise

        failure: BaseException | None = None
        try:
            yield self._backend
        except BaseException as exc:
            failure = exc
            raise
        finally:
            self._finish(failure)

    def _finish(self, failure: BaseException | None) -> None:
        # A rejected option or incomplete response does not invalidate the engine.
        damaged = isinstance(
            failure, (ExecutionError, KeyboardInterrupt, SystemExit)
        ) and not isinstance(failure, ResultError)
        with self._lock:
            if self._state is not State.CLOSING:
                self._state = State.FAILED if damaged else State.READY
                return
        self._release(State.CLOSED, failure)
