"""Retaining a public error must not retain an SDK-owned model or its original error."""

import gc
import json
import traceback
from pathlib import Path
from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest

from speechio import Audio, LocalModel, State, VoiceReference, create_voice, recognize, synthesize
from speechio._adapters import sensevoice, voxcpm
from speechio.errors import ConfigurationError, ExecutionError, InputError, SpeechIOError

TTS = "OpenBMB/VoxCPM2"
ASR = "iic/SenseVoiceSmall"


@pytest.mark.parametrize("operation", ["recognize", "synthesize", "create", "prepare", "limit"])
@pytest.mark.parametrize("reuse", [False, True])
def test_retained_error_releases_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str, reuse: bool
):
    models = []

    class Native:
        def __call__(self, *args):
            raise RuntimeError("private input")

        def text_tokenizer(self, text):
            return range(len(text))

        def generate_with_prompt_cache(self, **kwargs):
            raise RuntimeError("private input")

        def build_prompt_cache(self, **kwargs):
            raise RuntimeError("private input")

    def load(settings):
        native = Native()
        models.append(ref(native))
        if operation == "prepare":
            raise RuntimeError("private load")
        return native

    asr = operation == "recognize"
    monkeypatch.setattr(sensevoice if asr else voxcpm, "_load", load)
    config = LocalModel(ASR if asr else TTS, tmp_path)
    audio = Audio.from_samples(np.ones(2560), 16000)

    def invoke(model):
        if operation == "prepare" and reuse:
            model.prepare()
        elif asr:
            recognize(audio, model=model)
        elif operation == "create":
            create_voice(model=model, reference=VoiceReference(audio))
        else:
            synthesize("x" * (2001 if operation == "limit" else 4), model=model)

    def capture() -> SpeechIOError:
        try:
            if reuse:
                with config.open() as instance:
                    invoke(instance)
            else:
                invoke(config)
        except SpeechIOError as exc:
            return exc
        raise AssertionError("Expected failure")

    error = capture()
    expected = {"limit": InputError, "prepare": ConfigurationError}.get(operation, ExecutionError)
    assert type(error) is expected
    frames = traceback.extract_tb(error.__traceback__)
    assert frames and all(
        Path(frame.filename).resolve() == Path(__file__).resolve() for frame in frames
    )
    gc.collect()
    assert len(models) == 1 and models[0]() is None
    assert error.__context__ is None and error.__cause__ is None
    assert "private" not in str(error)


def test_voxcpm_load_checks_required_parameters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for name in ("tokenizer.json", "tokenizer_config.json", "model.safetensors", "audiovae.pth"):
        (tmp_path / name).touch()
    config = dict(
        architecture="voxcpm2",
        max_length=8192,
        patch_size=4,
        feat_dim=64,
        audio_vae_config=dict(sample_rate=16000, out_sample_rate=48000),
    )
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    key = "base_lm.embed_tokens.weight"
    missing = [key]

    class Native:
        device = "cpu"
        sample_rate = 48000
        _encode_sample_rate = 16000
        _decode_chunk_size = 1920

        @classmethod
        def from_local(cls, path, device, optimize):
            obj = cls()
            if not skip_load:
                obj.load_state_dict({}, strict=False)
            return obj

        def named_parameters(self):
            return [(key, object())]

        def load_state_dict(self, state_dict, strict):
            if "wrong shape" in missing:
                raise RuntimeError("size mismatch")
            return SimpleNamespace(missing_keys=missing, unexpected_keys=[])

    monkeypatch.setattr(voxcpm, "version", lambda package: "2.0.3")
    monkeypatch.setattr(voxcpm, "import_module", lambda name: SimpleNamespace(VoxCPM2Model=Native))
    with LocalModel(TTS, tmp_path).open() as instance:
        skip_load = True
        with pytest.raises(ConfigurationError, match="cannot verify"):
            instance.prepare()
        assert instance.state is State.IDLE
        skip_load = False
        with pytest.raises(ConfigurationError, match="missing"):
            instance.prepare()
        assert instance.state is State.IDLE
        missing[:] = ["wrong shape"]
        with pytest.raises(ConfigurationError):
            instance.prepare()
        assert instance.state is State.IDLE
        missing[:] = ["non_parameter_buffer"]
        instance.prepare()
        assert instance.state is State.READY
