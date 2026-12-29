"""Import rules from ARCH 4.2, plus a fresh-process check of package initialization."""

import ast
import sys
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

import pytest
from tools.verification import run_probe

ROOT = Path(__file__).resolve().parents[2] / "src"
# Package names may import their own implementation; only these edges cross modules.
SIBLINGS = {
    "audio": set(),
    "asr": {"audio", "_runtime.lifecycle"},
    "tts": {"audio", "voice", "_runtime.lifecycle"},
    "voice": {"audio", "_runtime.lifecycle"},
    "_runtime.create": {"_adapters"},
    "_runtime.lifecycle": set(),
    "_runtime.contracts": {"asr.contracts", "tts.contracts", "voice.contracts"},
    "_adapters": {
        "audio",
        "asr.contracts",
        "tts.contracts",
        "voice.contracts",
        "voice.data",
        "_runtime.contracts",
    },
    "errors": set(),
    "_files": set(),
}


def allowed(source: str, target: str) -> bool:
    if not target.startswith("speechio."):
        if target == "speechio":
            return False
        return target.split(".")[0] not in {
            "torch",
            "torchaudio",
            "funasr",
            "voxcpm",
            "transformers",
            "safetensors",
            "torchcodec",
        } or source.startswith("speechio._adapters.")
    src = source.removeprefix("speechio.")
    dst = target.removeprefix("speechio.")
    if src in {"speechio", "_api"} or dst in {"errors", "_files"}:
        return True
    if src in {"errors", "_files"}:
        return False
    owner = src.split(".")[0]
    if src == "voice.data":
        return False
    if src == "voice.contracts" and dst == "voice.data":
        return True
    if src == "tts.contracts":
        return dst == "voice.contracts"
    if dst.split(".")[0] == owner:
        if src == "_runtime.lifecycle":
            return dst == "_runtime.contracts"
        return not src.endswith(".contracts")
    if src.endswith(".contracts") and dst == "_runtime.lifecycle":
        return False
    edges = SIBLINGS.get(src, SIBLINGS.get(owner, set()))
    return any(dst == edge or dst.startswith(edge + ".") for edge in edges)


def imports(code: str, parent: str, modules: set[str]) -> set[str]:
    result: set[str] = set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            result.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            name = resolve_name("." * node.level + (node.module or ""), parent)
            for alias in node.names:
                child = f"{name}.{alias.name}"
                result.add(child if child in modules else name)
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            if (isinstance(func, ast.Name) and func.id in {"import_module", "__import__"}) or (
                isinstance(func, ast.Attribute) and func.attr == "import_module"
            ):
                assert isinstance(node.args[0], ast.Constant), "Review dynamic import target"
                assert isinstance(node.args[0].value, str)
                result.add(node.args[0].value)
    return result


def test_dependency_graph() -> None:
    files = {}
    for path in (ROOT / "speechio").rglob("*.py"):
        module = ".".join(path.relative_to(ROOT).with_suffix("").parts).removesuffix(".__init__")
        files[module] = path
    graph: TopologicalSorter[str] = TopologicalSorter()
    for module, path in files.items():
        parent = module if path.name == "__init__.py" else module.rpartition(".")[0]
        deps = imports(path.read_text(encoding="utf-8"), parent, set(files))
        blocked = {dep for dep in deps if not allowed(module, dep)}
        assert not blocked, f"ARCH 4.2: {module} must not import {blocked}"
        graph.add(module, *(deps & set(files)))
    tuple(graph.static_order())


@pytest.mark.parametrize(
    ("code", "ok"),
    [
        ("from ..audio import Audio", True),
        ("from .._adapters import sensevoice", False),
        ("import speechio._adapters.sensevoice", False),
        ("from speechio import recognize", False),
        ("from ..tts import task", False),
        ("import_module('funasr')", False),
        ("from .._runtime.lifecycle import Instance", True),
    ],
)
def test_check_distinguishes_legal_and_illegal_asr_edges(code: str, ok: bool) -> None:
    (dep,) = imports(code, "speechio.asr", {"speechio._adapters.sensevoice"})
    assert allowed("speechio.asr.task", dep) is ok


def test_initialization_is_one_way(tmp_path: Path) -> None:
    run_probe(
        Path(sys.executable),
        tmp_path,
        "-c",
        """
import sys
import speechio._runtime.lifecycle
assert 'speechio._runtime.create' not in sys.modules
assert 'speechio._adapters' not in sys.modules
assert 'speechio.asr.task' not in sys.modules
assert 'speechio.tts.task' not in sys.modules
assert 'speechio.voice.task' not in sys.modules
print('SPEECHIO_PROBE_COMPLETE')
""",
    )


@pytest.mark.parametrize(
    ("source", "target", "ok"),
    [
        ("tts.contracts", "voice.contracts", True),
        ("tts.contracts", "voice.task", False),
        ("voice.contracts", "voice.data", True),
        ("voice.contracts", "voice.task", False),
        ("voice.task", "tts.contracts", False),
        ("_adapters.voxcpm", "tts.contracts", True),
        ("_adapters._vox_features", "voice.data", True),
        ("_adapters.voxcpm", "voice.task", False),
    ],
)
def test_synthesis_edges(source: str, target: str, ok: bool) -> None:
    assert allowed("speechio." + source, "speechio." + target) is ok
