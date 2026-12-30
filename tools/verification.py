"""Small, independently testable checks used by the engineering entry points."""

import ast
import subprocess
import sys
from collections import Counter
from pathlib import Path

from packaging.markers import Marker
from packaging.metadata import Metadata
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def dynamic_imports(tree: ast.AST) -> set[str]:
    """Collect literal dynamic imports, including aliases used in the SDK and examples."""
    loaders = {"__import__", "import_module"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in {"importlib", "builtins"}:
            loaders.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name in {"import_module", "__import__"}
            )

    dependencies: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (
            (isinstance(func, ast.Name) and func.id in loaders)
            or (isinstance(func, ast.Attribute) and func.attr in {"import_module", "__import__"})
        ):
            continue
        name = (
            node.args[0]
            if node.args
            else next((kw.value for kw in node.keywords if kw.arg == "name"), None)
        )
        if (
            not isinstance(name, ast.Constant)
            or not isinstance(name.value, str)
            or name.value.startswith(".")
        ):
            raise ValueError("Review dynamic import target: expected an absolute literal name")
        dependencies.add(name.value)
    return dependencies


def unexpected_example_imports(source: str) -> set[str]:
    """Return imports outside the SDK public API, NumPy and the standard library."""
    tree = ast.parse(source)
    modules = dynamic_imports(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "speechio":
                modules.update(
                    "speechio." + alias.name for alias in node.names if alias.name.startswith("_")
                )
            modules.add("." * node.level + (node.module or ""))
    return {
        name
        for name in modules
        if name.split(".")[0] not in sys.stdlib_module_names
        and name not in {"numpy", "speechio", "speechio.errors"}
    }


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


def release_requirements(base: list[str], optional: dict[str, list[str]]) -> list[Requirement]:
    # One published requirement can be split across several platform indexes in uv.lock.
    requirements = [Requirement(item) for item in base]
    for extra, entries in optional.items():
        for entry in entries:
            requirement = Requirement(entry)
            condition = f'extra == "{canonicalize_name(extra)}"'
            if requirement.marker:
                condition = f"({requirement.marker}) and {condition}"
            requirement.marker = Marker(condition)
            requirements.append(requirement)
    for requirement in requirements:
        if requirement.url:
            raise ValueError(
                f"Review non-registry dependency before installation: {requirement.name}"
            )
    return requirements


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
