"""Python examples demonstrate the public API without relying on application code."""

from pathlib import Path

from tools.verification import unexpected_example_imports


def test_examples_use_public_api() -> None:
    files = list(Path("examples").rglob("*.py"))
    assert files
    for path in files:
        assert not unexpected_example_imports(path.read_text(encoding="utf-8")), path


def test_example_import_rules() -> None:
    assert unexpected_example_imports("from speechio._api import synthesize") == {"speechio._api"}
    assert not unexpected_example_imports("from speechio import synthesize")
    assert unexpected_example_imports(
        "from importlib import import_module as load; load('voxcpm')"
    ) == {"voxcpm"}
    assert unexpected_example_imports(
        "import importlib as lib; lib.import_module('speechio._api')"
    ) == {"speechio._api"}
    assert unexpected_example_imports("import voxcpm; from speechio import _adapters") == {
        "voxcpm",
        "speechio._adapters",
    }
