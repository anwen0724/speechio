"""Coordinate one model, a local voice library and per-tab audition results."""

import base64
import binascii
from dataclasses import dataclass, field
from pathlib import Path
from secrets import token_urlsafe
from threading import Lock
from time import monotonic
from typing import Any

import numpy as np

from speechio import (
    Audio,
    Instance,
    LocalModel,
    SpeechIOError,
    State,
    VoiceData,
    VoiceReference,
    VoxCPMOptions,
    create_voice,
    recognize,
    support,
    synthesize,
)
from speechio.errors import (
    BusyError,
    ClosedError,
    CompatibilityError,
    ConfigurationError,
    DependencyError,
    ExecutionError,
    InputError,
    ResultError,
    UnsupportedError,
)

from .library import TTS, FormError, Library, controls, voice_info

MODELS = {"asr": "iic/SenseVoiceSmall", "tts": TTS}
MAX_AUDIO = 16 * 1024 * 1024
MAX_REQUEST = 23 * 1024 * 1024
ROUTES = {
    "inspect",
    "asr",
    "tts",
    "design",
    "clone",
    "preview",
    "open-file",
    "list",
    "save",
    "lookup",
    "rename",
    "delete",
    "sample",
    "export",
    "keep",
    "leave",
}


def recording(encoded: object) -> Audio:
    if not isinstance(encoded, str) or not encoded:
        raise FormError("请选择录音。")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise FormError("录音传输不完整。请重新选择文件。") from None
    if len(raw) > MAX_AUDIO:
        raise FormError("录音过大。请选择不超过 16 MiB 的文件。")
    return Audio(raw)


def describe(audio: Audio) -> dict[str, Any]:
    values = np.abs(audio.samples()).max(axis=1)
    peaks = np.maximum.reduceat(
        values, np.linspace(0, len(values) - 1, min(140, len(values)), dtype=int)
    )
    return {
        "rate": audio.sample_rate,
        "channels": audio.channels,
        "format": audio.format,
        "subtype": audio.subtype,
        "duration": audio.duration,
        "peaks": peaks.tolist(),
    }


def text_field(data: dict[str, Any], name: str) -> str:
    value = data.get(name, "")
    if not isinstance(value, str) or len(value) > 8192:
        raise FormError("请检查文字内容。单个输入框上限为 8192 个字符。")
    if any(0xD800 <= ord(c) <= 0xDFFF for c in value):
        raise FormError("请检查输入的文字编码。")
    return value


def mix(data: dict[str, Any], audio: Audio) -> bool:
    if audio.channels > 1 and data.get("mix") is not True:
        raise FormError("多声道录音需要允许混音。也可改用单声道录音。")
    return data.get("mix") is True


def transcribe(instance: Instance, data: dict[str, Any]) -> dict[str, Any]:
    audio = recording(data.get("file"))
    if type(data.get("timing")) is not bool:
        raise FormError("请选择是否返回时间信息。")
    result = recognize(
        audio,
        model=instance,
        language=text_field(data, "language"),
        timestamps="token" if data["timing"] else None,
        mix_down=mix(data, audio),
    )
    return {
        "text": result.text,
        "language": result.language,
        "source": result.time_source,
        "units": [[unit.text, unit.start_ms, unit.end_ms] for unit in result.timestamps or ()],
    }


def message(exc: SpeechIOError) -> tuple[int, str]:
    if isinstance(exc, CompatibilityError):
        return 422, "音色数据损坏或与 VoxCPM2 不兼容。请选择其他音色。"
    if isinstance(exc, BusyError):
        return 409, "本机正在处理其他任务。请等它结束后重试。"
    if isinstance(exc, DependencyError):
        return 503, "当前 Python 环境缺少模型依赖。请按安装说明补齐依赖并重启工具。"
    if isinstance(exc, ConfigurationError):
        return 503, "模型尚未加载。请检查模型目录、权重和所选设备是否可用。"
    if isinstance(exc, ResultError):
        return 422, "未得到完整结果。请缩短输入或更换录音后重试。"
    if isinstance(exc, InputError):
        return 422, "输入不符合要求。请检查音频格式、时长、文本长度和控制符。"
    if isinstance(exc, UnsupportedError):
        return 422, "模型不支持这组选项。请检查语言、声音与表达设置。"
    if isinstance(exc, (ClosedError, ExecutionError)):
        return 503, "本次执行失败。请检查内存或显存后重试。下次调用会重新准备模型。"
    return 500, "处理失败。请检查本地配置。"


def number(data: dict[str, Any], field: str) -> int:
    value = data.get(field)
    if type(value) is not int or not 0 < value < 2**63:
        raise FormError("无效的音色记录。请重新选择。")
    return value


def encoded(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def audio_result(clip: Audio) -> dict[str, Any]:
    return {**describe(clip), "file": encoded(clip.data)}


@dataclass(frozen=True)
class Take:
    voice: VoiceData
    source: str
    sample: bytes | None = None


@dataclass
class Session:
    touched: float = field(default_factory=monotonic)
    takes: dict[str, Take] = field(default_factory=dict)
    lock: Lock = field(default_factory=Lock)

    def hold(self, take: Take) -> str:
        with self.lock:
            if (
                sum(len(t.sample or b"") + len(t.voice.data) for t in (*self.takes.values(), take))
                > 128 << 20
            ):
                raise FormError("临时音色已满。请移除不再使用的试听结果。")
            key = token_urlsafe()
            self.takes[key] = take
            return key

    def get(self, key: str) -> Take:
        with self.lock:
            if key not in self.takes:
                raise FormError("临时音色已失效。请重新创建或导入。")
            return self.takes[key]


def open_file(session: Session, raw: object) -> dict[str, Any]:
    if not isinstance(raw, str) or len(raw) > 1398104:
        raise FormError("请选择不超过 1 MiB 的 .siov 文件。")
    try:
        content = base64.b64decode(raw, validate=True)
    except ValueError as exc:
        raise FormError("音色文件传输不完整。") from exc
    if not 0 < len(content) <= 1 << 20:
        raise FormError("音色文件为空或超过 1 MiB。")
    voice = VoiceData(content)
    return {**voice_info(voice), "token": session.hold(Take(voice, "文件导入"))}


class Playground:
    def __init__(self, root: Path, device: str, storage: Path):
        self.root, self.device = root, device
        self.library = Library(storage)
        self.instance: Instance | None = None
        self.lock = Lock()
        self.sessions: dict[str, Session] = {}
        self.sessions_lock = Lock()

    def expire(self) -> None:
        with self.sessions_lock:
            cutoff = monotonic() - 3600
            for key in list(self.sessions):
                if self.sessions[key].touched < cutoff:
                    del self.sessions[key]

    def directory(self, task: str) -> Path:
        return self.root / MODELS[task].split("/")[1]

    def configuration(self) -> dict[str, Any]:
        info = support(TTS)
        if not info.voice or not info.synthesis:
            raise ConfigurationError("Expected a speech model with voice support")
        key = token_urlsafe()
        with self.sessions_lock:
            self.sessions[key] = Session()
        return {
            "session": key,
            "device": self.device,
            "sound": {
                "plain": controls(),
                "reference": controls(reference=VoiceReference("reference.wav")),
                "paired": controls(reference=VoiceReference("reference.wav", "原文")),
                "min": info.voice.min_seconds,
                "max": info.voice.max_seconds,
                "steps": info.synthesis.steps,
                "defaultSteps": info.synthesis.default_steps,
            },
            "models": {
                task: {
                    "id": name,
                    "directory": (Path(".runtime/models") / self.directory(task).name).as_posix()
                    if self.root.is_absolute()
                    else self.directory(task).as_posix(),
                    "devices": support(name).devices,
                }
                for task, name in MODELS.items()
            },
        }

    def close(self) -> None:
        if self.instance is not None:
            self.instance.close()
            self.instance = None

    def run(self, task: str, data: dict[str, Any]) -> dict[str, Any]:
        if task == "inspect":
            return describe(recording(data.get("file")))
        key = text_field(data, "session")
        with self.sessions_lock:
            if task == "leave":
                self.sessions.pop(key, None)
                return {}
            session = self.sessions.get(key)
            if not session:
                raise FormError("会话已失效。请先下载所需结果。再刷新页面。")
            session.touched = monotonic()
        if task == "keep":
            discard = data.get("discard", [])
            if not isinstance(discard, list) or not all(isinstance(k, str) for k in discard):
                raise FormError("无效的临时记录。")
            with session.lock:
                for k in discard:
                    session.takes.pop(k, None)
            return {}
        if task == "open-file":
            return open_file(session, data.get("file"))
        if task == "list":
            return {"items": self.library.items()}
        if task == "lookup":
            return {"id": self.library.lookup(text_field(data, "operation"))}
        if task == "save":
            take = session.get(text_field(data, "token"))
            if take.sample is None and take.source != "文件导入":
                raise FormError("请先完成试听。")
            return {
                "id": self.library.save(
                    text_field(data, "operation"),
                    text_field(data, "name"),
                    take.source,
                    take.voice,
                    take.sample,
                )
            }
        if task in {"rename", "delete"}:
            self.library.change(
                number(data, "id"),
                number(data, "version"),
                None if task == "delete" else text_field(data, "name"),
            )
            return {}
        if task == "sample":
            return audio_result(Audio(self.library.sample(number(data, "id"))))
        if task == "export":
            return {"file": encoded(self.library.read(number(data, "id")).data)}
        if task not in {"asr", "tts", "design", "clone", "preview"}:
            raise FormError("未知操作。")
        model = "asr" if task == "asr" else "tts"
        device = text_field(data, "device")
        if device not in support(MODELS[model]).devices:
            raise FormError("请选择可用的运行设备。")
        if not self.lock.acquire(blocking=False):
            raise BusyError("Playground busy")
        try:
            current = self.instance
            if current and (
                current.device != device
                or current.capabilities.model_id != MODELS[model]
                or current.state not in (State.IDLE, State.READY)
            ):
                self.close()
            if self.instance is None:
                self.instance = LocalModel(MODELS[model], self.directory(model), device).open()
            if task == "asr":
                return transcribe(self.instance, data)

            return self.speak(session, self.instance, task, data)
        finally:
            self.lock.release()

    def speak(
        self, session: Session, instance: Instance, task: str, data: dict[str, Any]
    ) -> dict[str, Any]:
        steps = data.get("steps")
        limits = instance.capabilities.synthesis
        if (
            not limits
            or limits.steps is None
            or type(steps) is not int
            or not limits.steps[0] <= steps <= limits.steps[1]
        ):
            raise FormError("请检查采样步数是否为允许范围内的整数。")
        instruction = text_field(data, "instruction")
        if "(" in instruction or ")" in instruction:
            raise FormError("请去掉表达指令中的半角括号。")
        text = text_field(data, "text")
        voice: VoiceData | None = None
        description = text_field(data, "description") or None
        if description and ("(" in description or ")" in description):
            raise FormError("请去掉声音描述中的半角括号。")
        take = None
        material = None
        token = text_field(data, "token")
        choice = text_field(data, "choice") if task == "tts" else task
        if task == "tts" and choice not in {"plain", "reference", "saved", "temporary"}:
            raise FormError("请明确选择声音来源。")
        if (
            "mode" in data
            or (task != "tts" and "choice" in data)
            or ("id" in data) != (choice == "saved")
            or ("token" in data) != (choice in {"temporary", "preview"})
            or (choice not in {"clone", "reference"} and {"file", "reference", "mix"} & data.keys())
            or (task != "clone" and "from_design" in data)
            or (task not in {"tts", "design"} and description)
        ):
            raise FormError("声音来源与提交材料不一致。请重新选择。")
        if task == "design" and not description:
            raise FormError("请填写声音描述。")
        if choice in {"reference", "clone"}:
            audio = recording(data.get("file"))
            reference = text_field(data, "reference")
            material = VoiceReference(audio, reference or None, mix_down=mix(data, audio))
        if task == "clone":
            design = data.get("from_design") is True
            if design and material and material.text:
                raise FormError("从试听克隆时不能附加参考文本。")
            instance.capabilities.check_synthesis(
                reference=material, instruction=instruction or None
            )
            voice = create_voice(model=instance, reference=material)
            material = None
            take = Take(voice, "音色设计 · 从试听克隆" if design else "音色克隆")
        elif task == "preview":
            take = session.get(token)
            voice = take.voice
        elif choice == "saved":
            voice = self.library.read(number(data, "id"))
        elif choice == "temporary":
            held = session.get(token)
            if not held.sample:
                raise FormError("尚未完成试听。")
            voice = held.voice
        try:
            clip = synthesize(
                text,
                model=instance,
                voice=voice,
                reference=material,
                description=description,
                instruction=instruction or None,
                options=VoxCPMOptions(steps=steps),
            )
        except SpeechIOError as exc:
            if not take:
                raise
            # Keep the completed extraction, never report the previous preview as this one.
            return {
                "retry": token if task == "preview" else session.hold(take),
                "reason": message(exc)[1],
                "incompatible": isinstance(exc, CompatibilityError),
            }
        result = audio_result(clip)
        if take:
            result.update(
                token=session.hold(Take(take.voice, take.source, clip.data)),
                **voice_info(take.voice),
            )
        return result
