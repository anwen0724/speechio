"""Small, independently testable checks used by the engineering entry points."""

import subprocess
from collections import Counter
from pathlib import Path

from packaging.metadata import Metadata
from packaging.requirements import Requirement


def run_probe(python: Path, work: Path, *args: str | Path) -> None:
    result = subprocess.run(  # noqa: S603 - fixed probe or test script, no shell
        [python, "-I", *args],
        cwd=work,
        stdout=subprocess.PIPE,
        check=True,
        timeout=15,
    )
    if b"SPEECHIO_PROBE_COMPLETE" not in result.stdout.splitlines():
        raise RuntimeError(f"Probe exited without completing its checks: {args[0]}")


def check_files(
    archive: Path, actual: list[str], required: set[str], optional: set[str] | None = None
) -> None:
    missing = required.difference(actual)
    extra = set(actual) - required - (optional or set())
    duplicates = {name for name, count in Counter(actual).items() if count > 1}
    if missing or extra or duplicates:
        raise ValueError(
            f"{archive.name}: missing={sorted(missing)}, unexpected={sorted(extra)}, "
            f"duplicates={sorted(duplicates)}"
        )


def check_dependencies(
    archive: Path, data: bytes, expected: list[Requirement], extras: set[str]
) -> None:
    metadata = Metadata.from_email(data)
    actual = Counter(metadata.requires_dist or [])
    declared = Counter(expected)
    provided = set(metadata.provides_extra or [])
    if actual != declared or provided != extras:
        raise ValueError(
            f"{archive.name}: release dependency mismatch: "
            f"missing={list((declared - actual).elements())}, "
            f"unexpected={list((actual - declared).elements())}, "
            f"expected extras={sorted(extras)}, actual extras={sorted(provided)}"
        )
