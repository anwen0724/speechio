"""Import rules from ARCH 4.2, plus a fresh-process check of package initialization."""

import ast
import sys
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

import pytest
from tools.verification import dynamic_imports, run_probe

ROOT = Path(__file__).resolve().parents[2] / "src"
# Cross-module edges name the permitted entry point, not its private children.
AUDIO = {"audio", "audio.adapt"}
SIBLINGS = {
    "asr": AUDIO | {"_runtime.lifecycle"},
    "tts": AUDIO | {"tts.voice", "tts.voice.task", "tts.voice.contracts", "_runtime.lifecycle"},
    "tts.voice": AUDIO | {"_runtime.lifecycle"},
    "tts.voice.task": AUDIO | {"_runtime.lifecycle", "tts._text"},
    "_runtime.create": {"_adapters"},
    "_runtime.contracts": {"asr.contracts", "tts.contracts", "tts.voice.contracts"},
    "_adapters": AUDIO
    | {
        "asr.contracts",
        "tts.contracts",
        "tts.voice.contracts",
        "tts.voice.data",
        "_runtime.contracts",
    },
}


def owner(module: str) -> str:
    if module == "tts.voice" or module.startswith("tts.voice."):
        return "tts.voice"
    return module.split(".")[0]


def allowed(source: str, target: str) -> bool:
    if not target.startswith("speechio."):
        if target == "speechio" or target.split(".")[0] == "apps":
            return False
        if target.split(".")[0] == "av":
            return source == "speechio.audio._codec"
        if target.split(".")[0] == "soundfile":
            return False
        if target.split(".")[0] == "soxr":
            return source == "speechio.audio.adapt"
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
    if src in {"tts.voice.data", "tts._text"}:
        return False
    if src == "tts.voice.contracts":
        return dst in {"tts.voice.data", "audio", "tts._text"}
    if src == "tts.contracts":
        return dst in {"tts.voice.contracts", "tts._text"}
    if owner(dst) == owner(src):
        if src == "_runtime.lifecycle":
            return dst == "_runtime.contracts"
        return not src.endswith(".contracts")
    if src.endswith(".contracts") and dst == "_runtime.lifecycle":
        return False
    return dst in SIBLINGS.get(src, SIBLINGS.get(owner(src), set()))


def imports(code: str, parent: str, modules: set[str]) -> set[str]:
    tree = ast.parse(code)
    result = dynamic_imports(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            result.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            name = resolve_name("." * node.level + (node.module or ""), parent)
            for alias in node.names:
                child = f"{name}.{alias.name}"
                # A private helper on a package is not necessarily a submodule.
                if name.startswith("speechio.") and alias.name.startswith("_"):
                    result.add(child)
                result.add(child if child in modules else name)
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
        ("from apps import playground", False),
        ("import_module('apps.playground.service')", False),
        ("from ..tts import task", False),
        ("import_module('funasr')", False),
        ("import soxr", False),
        ("from ..audio._wav import declared_frames", False),
        ("from ..audio import _check_shape as check", False),
        ("from ..audio import _wav", False),
        ("from ..audio.adapt import mono_samples", True),
        (
            "from importlib import import_module as load; load('speechio._adapters.sensevoice')",
            False,
        ),
        ("import importlib as lib; lib.import_module('speechio.audio')", True),
        ("from .._runtime.lifecycle import Instance", True),
    ],
)
def test_check_distinguishes_legal_and_illegal_asr_edges(code: str, ok: bool) -> None:
    deps = imports(code, "speechio.asr", {"speechio._adapters.sensevoice"})
    assert deps and all(allowed("speechio.asr.task", dep) for dep in deps) is ok


def test_dynamic_imports_and_audio_ownership() -> None:
    assert allowed("speechio.audio._codec", "av")
    assert not allowed("speechio.tts.task", "av.audio")
    assert not allowed("speechio.audio", "soundfile")
    assert allowed("speechio.audio.adapt", "soxr")
    assert allowed("speechio.audio", "speechio.audio._wav")
    assert not allowed("speechio.tts.voice.task", "soxr")
    assert not allowed("speechio.tts.voice.task", "speechio.audio._wav")
    assert imports(
        "from importlib import import_module as load; load(name='torch')", "speechio.asr", set()
    ) == {"importlib", "torch"}
    with pytest.raises(ValueError, match="dynamic import"):
        imports("from importlib import import_module as load; load(target)", "speechio.asr", set())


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
assert 'speechio.tts.voice.task' not in sys.modules
print('SPEECHIO_PROBE_COMPLETE')
""",
    )


@pytest.mark.parametrize(
    ("source", "target", "ok"),
    [
        ("tts.task", "tts.voice.task", True),
        ("tts.voice.task", "tts._text", True),
        ("tts.voice.data", "tts._text", False),
        ("tts.voice.task", "tts.task", False),
        ("tts.contracts", "tts.voice.contracts", True),
        ("tts.contracts", "tts._text", True),
        ("tts.contracts", "tts.voice.task", False),
        ("tts.voice.contracts", "tts.voice.data", True),
        ("tts.voice.contracts", "tts._text", True),
        ("tts._text", "tts.voice.task", False),
        ("tts.voice.contracts", "tts.voice.task", False),
        ("tts.voice.task", "tts.contracts", False),
        ("_adapters.voxcpm", "tts.contracts", True),
        ("_adapters._vox_features", "tts.voice.data", True),
        ("_adapters.voxcpm", "tts.voice.task", False),
    ],
)
def test_synthesis_edges(source: str, target: str, ok: bool) -> None:
    assert allowed("speechio." + source, "speechio." + target) is ok
