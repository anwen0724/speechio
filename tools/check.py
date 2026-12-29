"""Run the mandatory local checks, stopping at the first failure."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKS = (
    ("ruff", "format", "--check", "src", "tests", "tools", "apps", "examples", "typings"),
    ("ruff", "check", "src", "tests", "tools", "apps", "examples", "typings"),
    ("pyright",),
)


class RequiredTests:
    """The default suite contains only required, environment-independent tests."""

    def __init__(self) -> None:
        self.skipped: set[str] = set()

    def pytest_report_teststatus(self, report: pytest.TestReport | pytest.CollectReport) -> None:
        if report.skipped:
            self.skipped.add(report.nodeid)


def main() -> int:
    # Use the locked Node.js and Pyright, without checking for updates on every run.
    os.chdir(ROOT)
    os.environ.update(PYRIGHT_PYTHON_GLOBAL_NODE="0", PYRIGHT_PYTHON_IGNORE_WARNINGS="1")
    os.environ.pop("PYRIGHT_PYTHON_FORCE_VERSION", None)
    os.environ.pop("PYRIGHT_PYTHON_PYLANCE_VERSION", None)
    for command in CHECKS:
        print("+", *command, flush=True)
        result = subprocess.run(  # noqa: S603 - only the fixed checks above
            [sys.executable, "-m", *command], check=False
        )
        if result.returncode:
            return result.returncode

    print("+ pytest", flush=True)
    os.environ.pop("PYTEST_ADDOPTS", None)
    required = RequiredTests()
    with TemporaryDirectory(prefix="speechio-tests-") as temp:
        status = pytest.main(["--basetemp", str(Path(temp) / "data")], plugins=[required])
    if required.skipped:
        print("Required tests skipped:", *sorted(required.skipped), file=sys.stderr)
        return 1
    return status


if __name__ == "__main__":
    sys.exit(main())
