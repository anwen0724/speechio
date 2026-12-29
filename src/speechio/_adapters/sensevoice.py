"""Local SenseVoiceSmall: no hub resolution, remote code or AutoModel defaults."""

import logging
import os
import re
from collections.abc import Callable
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from threading import Lock
from typing import Any, TypeGuard

import numpy as np
from numpy.typing import NDArray

from .._runtime.contracts import ModelSupport, Settings
from ..asr.contracts import Recognition, RecognitionSupport, TimeSpan
from ..errors import ConfigurationError, DependencyError, ExecutionError, ResultError

_LANGUAGES = ("auto", "zh", "yue", "en", "ja", "ko")
SUPPORT = ModelSupport(
    model_id="iic/SenseVoiceSmall",
    library="funasr==1.3.1",
    devices=("cpu", "cuda"),
    recognition=RecognitionSupport(_LANGUAGES, 16_000, 0.025, 30, ("token",)),
)
_LOCAL = f"{SUPPORT.model_id} (local)"
_BPE = "chn_jpn_yue_eng_ko_spectok.bpe.model"
_IMPORT_LOCK = Lock()
# SenseVoice control vocabulary, not arbitrary text enclosed in <| and |>.
_TAG = re.compile(
    r"<\|(zh|en|yue|ja|ko|nospeech|HAPPY|SAD|ANGRY|NEUTRAL|FEARFUL|DISGUSTED|SURPRISED|"
    r"OTHER|EMO_UNKNOWN|/?Speech|/?BGM|/?Applause|/?Laughter|Cry|Sneeze|Breath|Cough|Sing|"
    r"Speech_Noise|GBG|Event_UNK|withitn|woitn)\|>"
)
_FRAMING = {"fs": 16000, "frame_length": 25, "frame_shift": 10, "lfr_m": 7, "lfr_n": 6}


def _model_types() -> tuple[Any, Any, Any]:
    # FunASR's registries call logging.debug() at import time. With no handlers
    # Python would install a permanent stderr handler via basicConfig().
    with _IMPORT_LOCK:
        old = os.environ.get("HYDRA_FULL_ERROR")
        guard = logging.NullHandler()
        logging.root.addHandler(guard)
        try:
            return (
                import_module("funasr.models.sense_voice.model").SenseVoiceSmall,
                import_module("funasr.frontends.wav_frontend").WavFrontend,
                import_module("funasr.tokenizer.sentencepiece_tokenizer").SentencepiecesTokenizer,
            )
        finally:
            logging.root.removeHandler(guard)
            if old is None:
                os.environ.pop("HYDRA_FULL_ERROR", None)
            else:
                os.environ["HYDRA_FULL_ERROR"] = old


type _Infer = Callable[[NDArray[np.float32], str, bool], object]


def _load(settings: Settings) -> _Infer:
    try:
        if version("funasr") != "1.3.1":
            raise DependencyError(f"{_LOCAL}: requires {SUPPORT.library}")
        torch = import_module("torch")
        yaml = import_module("yaml")
        network, frontend, tokenizer = _model_types()
    except (ImportError, PackageNotFoundError, OSError, RuntimeError) as exc:
        raise DependencyError(
            f"{_LOCAL}: install speechio[sensevoice] and matching PyTorch "
            f"({getattr(exc, 'name', None) or type(exc).__name__})"
        ) from None

    if settings.device == "cuda" and not torch.cuda.is_available():
        raise ConfigurationError(f"{_LOCAL}: CUDA unavailable; check PyTorch and the driver")

    path = settings.directory
    for name in ("model.pt", "config.yaml", "am.mvn", _BPE):
        if not (path / name).is_file():
            raise ConfigurationError(f"{_LOCAL}: missing {name}")
    cfg = yaml.safe_load((path / "config.yaml").read_bytes())
    if cfg["model"] != "SenseVoiceSmall" or cfg["encoder"] != "SenseVoiceEncoderSmall":
        raise ConfigurationError(f"{_LOCAL}: incompatible model configuration")
    # The minimum duration and the final CTC frame correction both depend on this geometry.
    params = {"frame_length": 25, "frame_shift": 10, "snip_edges": True} | cfg["frontend_conf"]
    for key, expected in _FRAMING.items():
        if params.get(key) != expected:
            raise ConfigurationError(f"{_LOCAL}: expected frontend {key}={expected}")
    if params["snip_edges"] is not True:
        raise ConfigurationError(f"{_LOCAL}: expected frontend snip_edges=True")
    vocab = tokenizer(path / _BPE)
    features = frontend(**(params | {"cmvn_file": str(path / "am.mvn")}))
    model = network(
        encoder=cfg["encoder"],
        encoder_conf=cfg["encoder_conf"],
        input_size=features.output_size(),
        vocab_size=vocab.get_vocab_size(),
        **cfg["model_conf"],
    )
    weights = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    model.eval().to(settings.device)

    def infer(data: NDArray[np.float32], language: str, timed: bool) -> object:
        with torch.inference_mode():
            results, _ = model.inference(
                data,
                tokenizer=vocab,
                frontend=features,
                device=settings.device,
                language=language,
                use_itn=True,
                output_timestamp=timed,
            )
        return results

    return infer


def _list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def _record(value: object) -> TypeGuard[dict[object, object]]:
    return isinstance(value, dict)


def _parse(results: object, unit: str | None, duration_ms: int) -> Recognition:
    if not _list(results) or len(results) != 1 or not _record(results[0]):
        raise ResultError(f"{_LOCAL}: expected one transcription")
    row = results[0]
    raw = row.get("text")
    if not isinstance(raw, str) or not raw.strip():
        raise ResultError(f"{_LOCAL}: missing transcription")
    first = _TAG.match(raw.lstrip())
    label = first.group(1) if first else None
    language = label if label in _LANGUAGES[1:] else None
    text = _TAG.sub("", raw).strip()
    if not text:
        if label != "nospeech":
            raise ResultError(f"{_LOCAL}: empty response without a no-speech marker")
        for key in ("words", "timestamp"):
            entries = row.get(key, [])
            if not _list(entries) or entries:
                raise ResultError(f"{_LOCAL}: unexpected alignment for no speech")
    if unit is None:
        return Recognition(text, language, None, None, None)
    source = "SenseVoiceSmall CTC"
    if not text:
        return Recognition("", None, (), unit, source)
    words, times = row.get("words"), row.get("timestamp")
    if not _list(words) or not _list(times) or len(words) != len(times):
        raise ResultError(f"{_LOCAL}: missing or unpaired timestamps")
    spans: list[TimeSpan] = []
    for word, pair in zip(words, times, strict=True):
        if (
            not isinstance(word, str)
            or not _list(pair)
            or len(pair) != 2
            or type(pair[0]) is not int
            or type(pair[1]) is not int
        ):
            raise ResultError(f"{_LOCAL}: invalid timestamp entry")
        end = pair[1]
        # A final partial LFR frame can extend by 5 ms (25 ms window,
        # 60 ms stride, 30 ms offset), plus rounding to whole milliseconds.
        if len(spans) == len(times) - 1 and duration_ms < end <= duration_ms + 6:
            end = duration_ms
        spans.append(TimeSpan(word.removeprefix("▁"), pair[0], end))
    return Recognition(text, language, tuple(spans), unit, source)


class SenseVoice:
    def __init__(self) -> None:
        self._infer: _Infer | None = None

    def load(self, settings: Settings) -> None:
        try:
            self._infer = _load(settings)
        except (ConfigurationError, DependencyError):
            raise
        except Exception as exc:
            raise ConfigurationError(
                f"{_LOCAL}: check weights and {settings.device} resources ({type(exc).__name__})"
            ) from None

    def recognize(
        self, samples: NDArray[np.float32], language: str, timestamps: str | None, duration_ms: int
    ) -> Recognition:
        if self._infer is None:
            raise ExecutionError(f"{_LOCAL}: model not loaded")
        try:
            results = self._infer(samples, language, timestamps is not None)
        except Exception as exc:
            raise ExecutionError(
                f"{_LOCAL}: inference failed ({type(exc).__name__}); reopen the instance"
            ) from None
        return _parse(results, timestamps, duration_ms)

    def close(self) -> None:
        self._infer = None
