"""Controlled interleavings for ARCH sections 2.3 and 7.2."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from speechio._runtime.contracts import ModelSupport, Settings
from speechio._runtime.lifecycle import Instance, State
from speechio.errors import BusyError, ClosedError, ConfigurationError, ExecutionError


class Resource:
    def __init__(self) -> None:
        self.loads = self.releases = 0
        self.fail_load = self.fail_close = False
        self.started = Event()
        self.resume = Event()
        self.resume.set()

    def load(self, settings: Settings) -> None:
        self.loads += 1
        self.started.set()
        assert self.resume.wait(timeout=5)
        if self.fail_load:
            raise ConfigurationError("bad load")

    def close(self) -> None:
        self.releases += 1
        if self.fail_close:
            raise RuntimeError("sensitive")


def make_instance(resource: Resource) -> Instance:
    return Instance(ModelSupport("test", "fake", ("cpu",)), Settings(Path.cwd(), "cpu"), resource)


def test_concurrent_first_use_and_close_while_loading() -> None:
    resource = Resource()
    resource.resume.clear()
    instance = make_instance(resource)
    with ThreadPoolExecutor() as pool:
        first = pool.submit(instance.prepare)
        try:
            assert resource.started.wait(timeout=5)
            assert instance.state is State.BUSY
            with pytest.raises(BusyError):
                instance.prepare()
            instance.close()
            instance.close()
            assert instance.state is State.CLOSING
            with pytest.raises(ClosedError):
                instance.prepare()
            assert resource.releases == 0
        finally:
            resource.resume.set()
        first.result(timeout=5)
    instance.close()
    assert resource.loads == resource.releases == 1
    assert instance.state is State.CLOSED


@pytest.mark.parametrize("during", ["ready", "busy", "loading"])
def test_interrupt_during_release_is_retryable(during: str) -> None:
    class Interrupted(Resource):
        def close(self) -> None:
            super().close()
            if self.releases == 1:
                raise KeyboardInterrupt

    backend = Interrupted()
    instance = make_instance(backend)
    with pytest.raises(KeyboardInterrupt) as interrupted:
        if during == "busy":
            with instance.acquire():
                instance.close()
        elif during == "loading":
            backend.fail_load = True
            instance.prepare()
        else:
            instance.prepare()
            instance.close()
    if during == "loading":
        assert isinstance(interrupted.value.__context__, ConfigurationError)
    assert instance.state == State.FAILED
    with pytest.raises(ClosedError):
        instance.prepare()
    instance.close()
    instance.close()
    assert backend.releases == 2 and instance.state == State.CLOSED


def test_setup_retry_reuse_and_fatal_failure() -> None:
    resource = Resource()
    resource.fail_load = True
    instance = make_instance(resource)
    with pytest.raises(ConfigurationError):
        instance.prepare()
    assert instance.state is State.IDLE and resource.releases == 1
    resource.fail_load = False
    with instance:
        instance.prepare()
        instance.prepare()
        assert resource.loads == 2 and instance.state is State.READY
        with pytest.raises(ExecutionError), instance.acquire():
            raise ExecutionError("bad inference")
        assert instance.state is State.FAILED
        with pytest.raises(ClosedError):
            instance.prepare()
    assert instance.state is State.CLOSED


def test_preserve_original_error_on_cleanup_failure() -> None:
    resource = Resource()
    resource.fail_load = resource.fail_close = True
    instance = make_instance(resource)
    with pytest.raises(ConfigurationError, match="bad load") as failure:
        instance.prepare()
    assert "release failed" in failure.value.__notes__[0]
    assert "sensitive" not in failure.value.__notes__[0]
    assert instance.state is State.FAILED
    resource.fail_close = False
    instance.close()
    assert instance.state is State.CLOSED
