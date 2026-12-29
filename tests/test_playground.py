"""The loopback example must call the public SDK and constrain browser input."""

import ast
import base64
import errno
import json
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from uuid import uuid4

import numpy as np
import pytest
from apps.playground import server as playground
from apps.playground.service import MAX_REQUEST, Playground, message
from tools.verification import dynamic_imports

from speechio import Audio, State
from speechio._adapters import sensevoice
from speechio.errors import (
    BusyError,
    CompatibilityError,
    ConfigurationError,
    InputError,
    UnsupportedError,
)


@pytest.fixture
def app(tmp_path: Path):
    tool = Playground(tmp_path, "cpu", tmp_path / "storage")
    for task in ("tts", "asr"):
        tool.directory(task).mkdir()
    session = tool.configuration()["session"]

    class Tab:
        def run(self, task, data):
            return tool.run(task, {"session": session, **data})

        def __getattr__(self, key):
            return getattr(tool, key)

    yield Tab()
    tool.close()


@pytest.fixture
def encoded() -> str:
    return base64.b64encode(Audio.from_samples(np.ones(6400), 16000).data).decode("ascii")


def demo_imports(source: str) -> set[str]:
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
        and name
        not in {
            "numpy",
            "speechio",
            "speechio.errors",
            ".server",
            ".service",
            ".library",
        }
    }


def test_demo_only_imports_public_api() -> None:
    root = Path(playground.__file__).parent
    files = [p for p in root.rglob("*.py") if not p.is_relative_to(root / "tests")]
    assert files
    for path in [*files, *Path("examples").rglob("*.py")]:
        assert not demo_imports(path.read_text(encoding="utf-8")), path
    assert demo_imports("from speechio._api import synthesize") == {"speechio._api"}
    assert not demo_imports("from speechio import synthesize")
    assert demo_imports("from importlib import import_module as load; load('voxcpm')") == {"voxcpm"}
    assert demo_imports("import importlib as lib; lib.import_module('speechio._api')") == {
        "speechio._api"
    }
    assert demo_imports("import voxcpm; from speechio import _adapters") == {
        "voxcpm",
        "speechio._adapters",
    }


def test_ui_modes_use_public_tasks_and_release_previous_model(
    app, encoded: str, speaker, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = {"text": "<|zh|>test", "words": ["test"], "timestamp": [[0, 300]]}
    monkeypatch.setattr(sensevoice, "_load", lambda settings: lambda *args: [raw])
    info = app.run("inspect", {"file": encoded})
    assert info["channels"] == 1 and info["duration"] == 0.4 and max(info["peaks"]) == 1
    assert app.instance is None
    data = {"file": encoded, "device": "cpu", "language": "zh", "timing": True}
    result = app.run("asr", data)
    assert result["text"] == "test" and result["units"] == [["test", 0, 300]]
    assert result["language"] == "zh" and result["source"] == "SenseVoiceSmall CTC"
    plain = app.run("asr", data | {"timing": False})
    assert plain["text"] == "test" and plain["units"] == [] and plain["source"] is None
    previous = app.instance
    assert previous is not None
    clone = {
        "steps": 8,
        "text": "target",
        "device": "cpu",
        "reference": "test",
        "file": encoded,
    }
    with pytest.raises(UnsupportedError):
        app.run("clone", clone | {"instruction": "slow"})
    assert previous.state == State.CLOSED and not speaker.requests
    response = app.run("clone", clone)
    assert Audio(base64.b64decode(response["file"])).sample_rate == response["rate"] == 48000
    assert speaker.requests[0]["prompt_cache"]["prompt_text"] == "test"
    current = app.instance
    assert current is not None
    with pytest.raises(playground.FormError, match="声音描述"):
        app.run("design", SAY | {"text": "target", "description": "(warm)"})
    app.run("design", SAY | {"text": "target", "description": "warm"})
    app.run("tts", SAY | {"choice": "plain", "text": "target"})
    assert app.instance is current
    assert speaker.requests[1]["target_text"] == "(warm)target"
    assert speaker.requests[2]["target_text"] == "target"
    assert speaker.requests[2]["prompt_cache"] is None
    app.close()
    assert current.state == State.CLOSED


def test_direct_speech_uses_requested_material_without_creating_voices(
    app, encoded, speaker, monkeypatch
):
    def unexpected(**kwargs):
        pytest.fail("Direct synthesis must not create a reusable voice")

    monkeypatch.setattr("apps.playground.service.create_voice", unexpected)
    conditions = app.configuration()["sound"]
    assert conditions["plain"] == {"description": True, "instruction": True}
    assert conditions["reference"] == {"description": False, "instruction": True}
    assert conditions["paired"] == {"description": False, "instruction": False}

    app.run("tts", SAY | {"choice": "plain", "description": "warm"})
    assert speaker.requests[-1]["target_text"] == "(warm)" + SAY["text"]
    direct = SAY | {"choice": "reference", "file": encoded}
    app.run("tts", direct | {"instruction": "soft"})
    assert speaker.requests[-1]["target_text"] == "(soft)" + SAY["text"]
    assert speaker.requests[-1]["prompt_cache"] is not None
    app.run("tts", direct | {"reference": "spoken"})
    assert speaker.requests[-1]["prompt_cache"]["prompt_text"] == "spoken"
    for extra in ({"description": "warm"}, {"reference": "spoken", "instruction": "soft"}):
        with pytest.raises(UnsupportedError):
            app.run("tts", direct | extra)
    for extra in ({"id": 1}, {"token": "secret"}, {"choice": "plain"}, {"choice": "clone"}):
        with pytest.raises(playground.FormError):
            app.run("tts", direct | extra)
    with pytest.raises(playground.FormError):
        app.run("design", direct | {"description": "warm"})
    assert len(speaker.requests) == 3
    assert all(not tab.takes for tab in app.sessions.values())
    assert not app.run("list", {})["items"]


def test_no_queue_or_path_resolution(app, encoded: str) -> None:
    with app.lock, pytest.raises(BusyError):
        app.run("asr", {"device": "cpu"})
    with pytest.raises(playground.FormError):
        app.run("inspect", {"file": "../../recording.wav"})
    with pytest.raises(playground.FormError):
        app.run("asr", {"device": "cpu", "file": encoded, "timing": "false"})
    with pytest.raises(InputError):
        app.run("inspect", {"file": "YWJj"})
    with pytest.raises(playground.FormError):
        app.run("tts", {"device": "cpu", "mode": "remote", "steps": 10})
    assert "secret" not in message(ConfigurationError("secret"))[1]


@pytest.mark.parametrize("override", [False, True])
def test_first_access_uses_only_selected_library(tmp_path: Path, monkeypatch, override: bool):
    monkeypatch.setattr(playground, "__file__", str(tmp_path / "apps/playground/server.py"))
    args = ["playground", "--port", "0"]
    if override:
        args.extend(["--data", str(tmp_path / "custom")])
    monkeypatch.setattr(sys, "argv", args)

    def first_access(server):
        expected = tmp_path / ("custom" if override else ".data/playground")
        assert server.app.library.directory == expected
        assert server.app.library.items() == []
        assert (expected / "voices.sqlite3").is_file()
        assert not (tmp_path / ".runtime").exists()
        if override:
            assert not (tmp_path / ".data").exists()

    monkeypatch.setattr(playground.Server, "serve_forever", first_access)
    playground.main()


def test_launch_opens_bound_address_only_after_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    opened: list[str] = []
    listening: list[str] = []
    monkeypatch.setattr(playground.webbrowser, "open", opened.append)
    monkeypatch.setattr(
        playground.Server, "serve_forever", lambda server: listening.append(server.host)
    )
    args = ["playground", "--data", str(tmp_path), "--open-browser", "--port"]
    monkeypatch.setattr(sys, "argv", [*args, "0"])
    playground.main()
    assert opened == [f"http://{listening[0]}/"]
    assert "Open the address" in capsys.readouterr().out

    with playground.Server(Playground(tmp_path, "cpu", tmp_path), 0) as running:
        monkeypatch.setattr(sys, "argv", [*args, str(running.server_port)])
        with pytest.raises(SystemExit, match="2"):
            playground.main()
        assert "Try another --port" in capsys.readouterr().err
    assert len(opened) == len(listening) == 1


def test_http_is_loopback_only_with_fixed_routes_and_bounded_data(app, encoded: str) -> None:
    with playground.Server(app, 0) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:

            def request(path: str, **overrides: str):
                client = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                try:
                    headers = {
                        "Origin": "http://" + server.host,
                        "Content-Type": "application/json",
                    } | overrides
                    client.request("POST", path, json.dumps({"file": encoded}), headers)
                    response = client.getresponse()
                    return response.status, response.read()
                finally:
                    client.close()

            good, body = request("/inspect")
            assert good == 200 and json.loads(body)["rate"] == 16000
            assert request("/inspect", Origin="https://other.invalid")[0] == 403
            assert request("/inspect", Host="other.invalid")[0] == 403
            assert request("/inspect", **{"Content-Type": "text/plain"})[0] == 415
            assert request("/inspect", **{"Content-Length": str(MAX_REQUEST + 1)})[0] == 413
            assert request("/../pyproject.toml")[0] == 404
            assert request("/remote")[0] == 404
        finally:
            server.shutdown()
            thread.join(timeout=5)
        assert not thread.is_alive()


SAY = {"device": "cpu", "steps": 8, "text": "first"}


def test_extraction_retry_and_owned_takes(app, speaker, encoded):
    speaker.fail = True
    partial = app.run("clone", SAY | {"file": encoded})
    assert partial["retry"] and "sensitive" not in partial["reason"]
    with pytest.raises(playground.FormError):
        app.run("save", {"token": partial["retry"], "name": "test", "operation": str(uuid4())})
    speaker.fail = False
    first = app.run("preview", SAY | {"token": partial["retry"]})
    other = app.configuration()["session"]
    with pytest.raises(playground.FormError):
        app.run("preview", SAY | {"token": first["token"], "session": other})
    app.run("tts", SAY | {"choice": "temporary", "token": first["token"]})
    assert speaker.extractions == 1 and speaker.requests[-1]["prompt_cache"] is not None
    app.run("keep", {"discard": [first["token"]]})
    with pytest.raises(playground.FormError):
        app.run("tts", SAY | {"choice": "temporary", "token": first["token"]})


def test_store_restart_identity_and_exchange(app, speaker, encoded, tmp_path):
    result = app.run("clone", SAY | {"file": encoded, "reference": "spoken"})
    command = {"token": result["token"], "name": "  narrator ", "operation": str(uuid4())}
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(lambda _: app.run("save", command), range(2))
    assert a == b == app.run("lookup", command)
    (item,) = app.run("list", {})["items"]
    assert item["name"] == "narrator" and item["paired"]
    assert app.run("sample", a)["file"] == result["file"]
    file = app.run("export", a)
    with pytest.raises(playground.FormError):
        app.run("save", command | {"operation": str(uuid4())})
    app.close()
    with closing(Playground(tmp_path, "cpu", tmp_path / "storage")) as other:
        assert other.instance is None
        key = other.configuration()["session"]

        def call(action, data):
            return other.run(action, data | {"session": key})

        assert call("list", {})["items"] == [item]
        imported = call("open-file", file)
        new = call(
            "save", {"name": "imported", "token": imported["token"], "operation": str(uuid4())}
        )
        assert new != a and not call("list", {})["items"][0]["has_sample"]
        assert call("export", new) == file and other.instance is None
        call("rename", item | {"name": "changed"})
        with pytest.raises(playground.FormError):
            call("delete", item)
        call("tts", SAY | new | {"choice": "saved"})
        assert speaker.requests[-1]["prompt_cache"]["prompt_text"] == "spoken"
        with pytest.raises(UnsupportedError):
            call("tts", SAY | new | {"choice": "saved", "instruction": "loud"})
        call("delete", new | {"version": 1})
        recreated = call(
            "save", {"name": "imported", "token": imported["token"], "operation": str(uuid4())}
        )
        assert recreated != new
        with pytest.raises(playground.FormError):
            call("tts", SAY | new | {"choice": "saved"})
        with pytest.raises(CompatibilityError):
            call("open-file", {"file": "QUJD"})
        assert len(call("list", {})["items"]) == 2
    assert speaker.extractions == 1


def test_directory_denied_does_not_block_plain_speech(app, speaker, monkeypatch, caplog):
    mkdir = Path.mkdir

    def deny_storage(path, *args, **kwargs):
        if path == app.library.directory:
            raise PermissionError(errno.EACCES, "private reason", "private path")
        return mkdir(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "mkdir", deny_storage)
        with pytest.raises(playground.FormError, match="没有权限") as error:
            app.run("list", {})
        assert "PermissionError" in caplog.text and f"errno={errno.EACCES}" in caplog.text
        assert "private" not in str(error.value) + caplog.text
        assert app.run("tts", SAY | {"choice": "plain"})["file"]
    assert app.run("list", {})["items"] == []


def test_unreadable_library_is_not_replaced(app, caplog):
    app.library.directory.mkdir()
    dbfile = app.library.directory / "voices.sqlite3"
    dbfile.mkdir()
    with pytest.raises(playground.FormError, match="无法打开"):
        app.run("list", {})
    dbfile.rmdir()
    dbfile.write_bytes(b"not a database")
    with pytest.raises(playground.FormError, match="损坏"):
        app.run("list", {})
    assert dbfile.read_bytes() == b"not a database"
    assert "SQLITE_NOTADB" in caplog.text and str(dbfile) not in caplog.text


def test_locked_library_can_be_read_after_release(app, monkeypatch):
    app.run("list", {})
    connect = sqlite3.connect
    with closing(connect(app.library.directory / "voices.sqlite3")) as db:
        db.execute("BEGIN EXCLUSIVE")
        monkeypatch.setattr(sqlite3, "connect", lambda path: connect(path, timeout=0))
        with pytest.raises(playground.FormError, match="占用"):
            app.run("list", {})
    assert app.run("list", {})["items"] == []


def test_failed_storage_preserves_candidate_and_existing_entries(app, speaker, encoded, tmp_path):
    result = app.run("clone", SAY | {"file": encoded})
    command = {"token": result["token"], "name": "narrator", "operation": str(uuid4())}
    app.run("save", command)
    dbfile = tmp_path / "storage" / "voices.sqlite3"
    with closing(sqlite3.connect(dbfile)) as db:
        db.execute("PRAGMA user_version=2")
        with pytest.raises(playground.FormError, match="版本不兼容"):
            app.run("list", {})
        retry = command | {"name": "second", "operation": str(uuid4())}
        with pytest.raises(playground.FormError):
            app.run("save", retry)
        db.execute("PRAGMA user_version=1")
        db.execute(
            "CREATE TRIGGER stop_insert AFTER INSERT ON voices BEGIN SELECT RAISE(ABORT, 'stop'); END"
        )
        with pytest.raises(playground.FormError):
            app.run("save", retry)
        assert [row["name"] for row in app.run("list", {})["items"]] == ["narrator"]
        db.execute("DROP TRIGGER stop_insert")
    app.run("save", retry)
    assert len(app.run("list", {})["items"]) == 2 and speaker.extractions == 1
    with closing(sqlite3.connect(dbfile)) as db, db:
        db.execute("UPDATE voices SET features=? WHERE name='second'", (b"",))
    broken, healthy = app.run("list", {})["items"]
    assert broken["unavailable"] and healthy["name"] == "narrator"
    assert app.run("sample", healthy)["file"] == result["file"]


def test_import_preview_and_file_boundaries(app, speaker, encoded):
    direct = app.run("clone", SAY | {"file": encoded, "from_design": True})
    key = app.run("save", {"token": direct["token"], "name": "design", "operation": str(uuid4())})
    raw = app.run("export", key)
    opened = app.run("open-file", raw)
    speaker.samples = np.full((1, 7680), 0.5, dtype=np.float32)
    sample = app.run("preview", SAY | opened)
    assert sample["file"] != direct["file"]
    imported = app.run(
        "save", {"token": sample["token"], "name": "import", "operation": str(uuid4())}
    )
    assert app.run("export", imported) == raw
    assert app.run("sample", imported)["file"] == sample["file"]
    assert app.run("sample", key)["file"] == direct["file"]
    with pytest.raises(playground.FormError):
        app.run("open-file", {"file": base64.b64encode(bytes(1048577)).decode()})
    with pytest.raises(playground.FormError):
        app.run("tts", SAY | {"choice": "plain", "id": key["id"]})
    before = len(speaker.requests)
    app.run("leave", {})
    with pytest.raises(playground.FormError):
        app.run("tts", SAY | {"choice": "temporary", "token": sample["token"]})
    assert len(speaker.requests) == before
