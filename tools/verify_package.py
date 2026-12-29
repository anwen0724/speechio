"""Build an sdist and wheel, then test the wheel outside the source tree."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import venv
from pathlib import Path
from tarfile import TarFile
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from verification import check_dependencies, check_files, run_probe

ROOT = Path(__file__).resolve().parents[1]


def release_requirements() -> list[Requirement]:
    # uv run --locked checks pyproject.toml first. Use its normalized declarations,
    # not the installed versions, transitive dependencies or development groups.
    with (ROOT / "uv.lock").open("rb") as lock:
        (project,) = (p for p in tomllib.load(lock)["package"] if p["name"] == "speechio")
    requirements = []
    for entry in project["metadata"].get("requires-dist", []):
        if entry.keys() - {"name", "extras", "specifier", "marker"}:
            raise ValueError(f"Review non-registry dependency before installation: {entry['name']}")
        text = entry["name"]
        if entry.get("extras"):
            text += "[" + ",".join(entry["extras"]) + "]"
        text += entry.get("specifier", "")
        if entry.get("marker"):
            text += "; " + entry["marker"]
        requirements.append(Requirement(text))
    return requirements


def verify_contents(sdist: Path, wheel: Path, version: str, extras: set[str]) -> None:
    requirements = release_requirements()
    # Review new data file types explicitly before distributing them.
    src = ROOT / "src"
    package = {
        path.relative_to(src).as_posix()
        for path in (src / "speechio").rglob("*")
        if path.is_file() and path.suffix in {".py", ".pyi"}
    }
    package.update({"speechio/__init__.py", "speechio/py.typed"})
    base = f"speechio-{version}"
    with TarFile.open(sdist) as source:
        files = [entry.name for entry in source if not entry.isdir()]
        expected = {"LICENSE", "README.md", "PKG-INFO", "pyproject.toml"}
        expected.update(f"src/{path}" for path in package)
        check_files(
            sdist, files, {f"{base}/{path}" for path in expected}, {f"{base}/pyproject.toml.orig"}
        )
        info = source.extractfile(f"{base}/PKG-INFO")
        if info is None:
            raise ValueError(f"{sdist.name}: unreadable PKG-INFO")
        check_dependencies(sdist, info.read(), requirements, extras)

    with ZipFile(wheel) as binary:
        files = [entry.filename for entry in binary.infolist() if not entry.is_dir()]
        metadata = {"WHEEL", "METADATA", "RECORD", "licenses/LICENSE"}
        check_files(wheel, files, package | {f"{base}.dist-info/{path}" for path in metadata})
        check_dependencies(wheel, binary.read(f"{base}.dist-info/METADATA"), requirements, extras)


def run(cwd: Path, *command: str | Path) -> None:
    # Only resolved tools and the isolated consumer interpreter; never invoke a shell.
    subprocess.run(command, cwd=cwd, check=True, timeout=180)  # noqa: S603


def verify(work: Path, wheelhouse: Path | None) -> None:
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("Install uv to build SpeechIO.")
    with (ROOT / "pyproject.toml").open("rb") as config:
        project = tomllib.load(config)["project"]
    version = project["version"]
    extras: set[str] = {
        canonicalize_name(name) for name in project.get("optional-dependencies", {})
    }

    artifacts = work / "artifacts"
    # Without --wheel, uv builds the sdist first and uses it as the wheel source.
    run(ROOT, uv, "build", "--no-cache", "--no-sources", "-o", artifacts)
    (sdist,) = artifacts.glob("*.tar.gz")
    (wheel,) = artifacts.glob("*.whl")
    verify_contents(sdist, wheel, version, extras)

    consumer = work / "consumer"
    venv.create(consumer, with_pip=True)
    python = consumer / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    pip = [python, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check", "--no-cache-dir"]
    if wheelhouse is None:
        # Fetch the locked base wheels separately. The consumer installation
        # remains offline and must resolve from the published wheel metadata.
        wheelhouse = work / "wheels"
        constraints = work / "base.txt"
        run(
            ROOT,
            uv,
            "export",
            "--no-cache",
            "--frozen",
            "--no-default-groups",
            "--no-emit-project",
            "--quiet",
            "--output-file",
            constraints,
        )
        run(
            work,
            *pip,
            "download",
            "--require-hashes",
            "--only-binary=:all:",
            "--dest",
            wheelhouse,
            "-r",
            constraints,
        )
    run(
        work,
        *pip,
        "install",
        "--no-index",
        "--only-binary=:all:",
        "--find-links",
        wheelhouse,
        wheel,
    )
    run(work, *pip, "check")
    probe = shutil.copy2(ROOT / "tests" / "packaging" / "installed.py", work)
    run_probe(python, work, probe, version)

    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    for artifact in (sdist, wheel):
        shutil.copy2(artifact, dist)
        print(f"Verified: dist/{artifact.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheelhouse", type=Path, help="Local wheels for base dependencies")
    args = parser.parse_args()
    wheelhouse = args.wheelhouse.resolve() if args.wheelhouse else None
    if wheelhouse and not wheelhouse.is_dir():
        parser.error(f"Not a wheel directory: {wheelhouse}")

    scratch = Path(tempfile.gettempdir()).resolve()
    try:
        if scratch.is_relative_to(ROOT):
            # tempfile falls back to the working directory on restricted hosts.
            scratch = ROOT / "artifacts"
            scratch.mkdir(exist_ok=True)
            print(f"Using isolated project scratch space: {scratch}", file=sys.stderr)
        with tempfile.TemporaryDirectory(dir=scratch, prefix="speechio-package-") as temp:
            os.environ.update(TMPDIR=temp, TEMP=temp, TMP=temp)
            verify(Path(temp), wheelhouse)
    except OSError as exc:
        raise SystemExit(f"Package verification failed (temporary root {scratch}): {exc}") from exc
    except (ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"Package verification failed: {exc}") from exc


if __name__ == "__main__":
    main()
