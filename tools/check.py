"""Check the SDK by default, or the Playground including Chrome with --playground."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

ROOT = Path(__file__).resolve().parents[1]
SDK_PATHS = ("src", "tests", "tools", "examples", "typings", "conftest.py")


class RequiredTests:
    """A skipped test is not a pass in either required suite."""

    def __init__(self) -> None:
        self.skipped: set[str] = set()

    def pytest_report_teststatus(self, report: pytest.TestReport | pytest.CollectReport) -> None:
        if report.skipped:
            self.skipped.add(report.nodeid)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--playground", action="store_true", help="check only the example app")
    playground = parser.parse_args().playground
    paths = ("apps/playground", "conftest.py") if playground else SDK_PATHS
    tests = "apps/playground/tests" if playground else "tests"

    # Use the locked Node.js and Pyright, without checking for updates on every run.
    os.chdir(ROOT)
    os.environ.update(PYRIGHT_PYTHON_GLOBAL_NODE="0", PYRIGHT_PYTHON_IGNORE_WARNINGS="1")
    os.environ.pop("PYRIGHT_PYTHON_FORCE_VERSION", None)
    os.environ.pop("PYRIGHT_PYTHON_PYLANCE_VERSION", None)
    for command in (
        ("ruff", "format", "--check", *paths),
        ("ruff", "check", *paths),
        ("pyright", *paths),
    ):
        print("+", *command, flush=True)
        result = subprocess.run(  # noqa: S603 - only the fixed checks above
            [sys.executable, "-m", *command], check=False
        )
        if result.returncode:
            return result.returncode

    print("+ pytest", tests, flush=True)
    os.environ.pop("PYTEST_ADDOPTS", None)
    required = RequiredTests()
    with TemporaryDirectory(prefix="speechio-tests-") as temp:
        status = pytest.main([tests, "--basetemp", str(Path(temp) / "data")], plugins=[required])
    if required.skipped:
        print("Required tests skipped:", *sorted(required.skipped), file=sys.stderr)
        return 1
    return status


if __name__ == "__main__":
    sys.exit(main())
