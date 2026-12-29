"""Regression cases for the local check and distribution gates."""

import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from tools.verification import check_dependencies, check_files, release_requirements, run_probe


def test_early_success_is_not_completion(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="without completing"):
        run_probe(Path(sys.executable), tmp_path, "-c", "raise SystemExit(0)")


@pytest.mark.parametrize("files", [["required"], ["required", "auxiliary"]])
def test_build_helper_is_optional(files: list[str]) -> None:
    check_files(Path("source.tar.gz"), files, {"required"}, {"auxiliary"})


@pytest.mark.parametrize(
    ("files", "reason"),
    [
        (["auxiliary"], "missing=.*required"),
        (["required", "private.txt"], "unexpected=.*private.txt"),
        (["required", "required"], "duplicates=.*required"),
    ],
)
def test_archive_rejects_wrong_inventory(files: list[str], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        check_files(Path("source.tar.gz"), files, {"required"}, {"auxiliary"})


REQUIREMENTS = [Requirement("audio_core>=2"), Requirement('codec; extra == "wav"')]
METADATA = b"""Metadata-Version: 2.4
Name: speechio
Version: 0.5.0.dev0
Provides-Extra: wav
Requires-Dist: audio-core >= 2
Requires-Dist: codec; extra == 'wav'
"""


def test_declared_runtime_and_optional_requirements() -> None:
    expected = release_requirements(["audio_core>=2"], {"wav": ["codec"]})
    assert expected == REQUIREMENTS
    check_dependencies(Path("example.whl"), METADATA, expected, {"wav"})


def test_optional_dependency_keeps_its_platform_condition() -> None:
    (req,) = release_requirements([], {"wav": ['codec; sys_platform == "win32"']})
    assert req.marker is not None
    assert req.marker.evaluate({"extra": "wav", "sys_platform": "win32"})
    assert not req.marker.evaluate({"extra": "", "sys_platform": "win32"})
    assert not req.marker.evaluate({"extra": "wav", "sys_platform": "linux"})
    with pytest.raises(ValueError, match="non-registry"):
        release_requirements([], {"wav": ["codec @ file:///local/codec.whl"]})


@pytest.mark.parametrize(
    "metadata",
    [
        METADATA + b"Requires-Dist: pytest\n",
        METADATA.replace(b"codec;", b"codec @ https://example.invalid/codec.whl ;"),
        METADATA.replace(b"; extra == 'wav'", b""),
        METADATA.replace(b"Provides-Extra: wav\n", b""),
        METADATA.replace(b">= 2", b">= 3"),
    ],
)
def test_undeclared_or_changed_requirements(metadata: bytes) -> None:
    with pytest.raises(ValueError, match="release dependency mismatch"):
        check_dependencies(Path("example.whl"), metadata, REQUIREMENTS, {"wav"})
