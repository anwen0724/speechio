"""Per-user voice library. No SDK model or browser session is needed to open it."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any
from uuid import UUID

from speechio import VoiceData, support
from speechio.errors import CompatibilityError, InputError

TTS = "OpenBMB/VoxCPM2"


class FormError(ValueError):
    """Safe local message. Never include untrusted values."""


def paired(voice: VoiceData) -> bool:
    spec = support(TTS).voice
    if (
        not spec
        or voice.model_id != TTS
        or voice.codec not in (spec.reference_codec, spec.with_text_codec)
    ):
        raise CompatibilityError("Incompatible voice")
    return voice.codec == spec.with_text_codec and not spec.instruction_with_text


def checked_name(value: object) -> str:
    if not isinstance(value, str) or not value.strip() or not value.strip().isprintable():
        raise FormError("请填写有效的单行音色名称。")
    return value.strip()


class Library:
    def __init__(self, directory: Path):
        self.directory = directory

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        try:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.directory / "voices.sqlite3")) as db, db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA trusted_schema=OFF")
                version = db.execute("PRAGMA user_version").fetchone()[0]
                if version == 0:
                    db.execute("BEGIN IMMEDIATE")
                    if not db.execute("PRAGMA user_version").fetchone()[0]:
                        if db.execute("SELECT 1 FROM sqlite_master").fetchone():
                            raise FormError("无法识别已有音色库。请保留原文件并检查版本。")
                        db.execute("""
                            CREATE TABLE voices (
                                id INTEGER PRIMARY KEY AUTOINCREMENT,
                                operation TEXT UNIQUE NOT NULL,
                                version INTEGER NOT NULL DEFAULT 1,
                                name TEXT NOT NULL UNIQUE CHECK(length(name)>0),
                                created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                                source TEXT NOT NULL,
                                features BLOB NOT NULL,
                                sample BLOB,
                                CHECK(sample IS NOT NULL OR source='文件导入')
                            ) STRICT
                        """)
                        db.execute("PRAGMA user_version=1")
                    db.commit()
                if db.execute("PRAGMA user_version").fetchone()[0] != 1:
                    raise FormError("音色库版本不兼容。请使用对应版本的应用。")
                yield db
        except (sqlite3.Error, OSError) as exc:
            raise FormError("无法读写本机音色库。请检查文件、权限和磁盘空间后刷新核对。") from exc

    def items(self) -> list[dict[str, Any]]:
        with self.connect() as db:
            result = []
            for row in db.execute(
                "SELECT id, name, version, source, created, features, sample IS NOT NULL AS has_sample "
                "FROM voices ORDER BY id DESC"
            ):
                item = dict(row)
                raw = item.pop("features")
                try:
                    voice = VoiceData(raw)
                    item.update(model=voice.model_id, paired=paired(voice))
                except (CompatibilityError, InputError):
                    item.update(unavailable=True)
                result.append(item)
            return result

    def read(self, key: int) -> VoiceData:
        with self.connect() as db:
            row = db.execute("SELECT features FROM voices WHERE id=?", (key,)).fetchone()
            if not row:
                raise FormError("音色已不存在。请刷新并重新选择。")
            voice = VoiceData(row[0])
            paired(voice)
            return voice

    def sample(self, key: int) -> bytes:
        with self.connect() as db:
            row = db.execute("SELECT sample FROM voices WHERE id=?", (key,)).fetchone()
            if not row or row[0] is None:
                raise FormError("没有可播放的样音。请刷新音色列表。")
            return row[0]

    def save(
        self, operation: str, name: str, source: str, voice: VoiceData, sample: bytes | None
    ) -> int:
        name = checked_name(name)
        paired(voice)
        try:
            UUID(operation)
        except ValueError as exc:
            raise FormError("请重新打开保存窗口。") from exc
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT id,name,source,features,sample FROM voices WHERE operation=?", (operation,)
            ).fetchone()
            if existing:
                if (
                    existing["features"],
                    existing["sample"],
                    existing["name"],
                    existing["source"],
                ) != (voice.data, sample, name, source):
                    raise FormError("此操作已经完成。请刷新核对。")
                return existing["id"]
            try:
                return db.execute(
                    "INSERT INTO voices(operation,name,source,features,sample) VALUES(?,?,?,?,?) RETURNING id",
                    (operation, name, source, voice.data, sample),
                ).fetchone()[0]
            except sqlite3.IntegrityError as exc:
                if exc.sqlite_errorcode != sqlite3.SQLITE_CONSTRAINT_UNIQUE:
                    raise
                raise FormError("名称已被使用。请换个名称。不会覆盖原音色。") from exc

    def change(self, key: int, version: int, name: str | None) -> None:
        with self.connect() as db:
            if name is None:
                cursor = db.execute("DELETE FROM voices WHERE id=? AND version=?", (key, version))
            else:
                try:
                    cursor = db.execute(
                        "UPDATE voices SET name=?,version=version+1 WHERE id=? AND version=?",
                        (checked_name(name), key, version),
                    )
                except sqlite3.IntegrityError as exc:
                    if exc.sqlite_errorcode != sqlite3.SQLITE_CONSTRAINT_UNIQUE:
                        raise
                    raise FormError("名称已被使用。请换个名称。") from exc
            if cursor.rowcount != 1:
                raise FormError("音色已被更改或删除。请刷新再操作。")

    def lookup(self, operation: str) -> int | None:
        with self.connect() as db:
            row = db.execute("SELECT id FROM voices WHERE operation=?", (operation,)).fetchone()
            return row[0] if row else None
