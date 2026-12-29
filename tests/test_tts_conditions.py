"""TTS A09-A11: public combinations, tested independently of native inference."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pytest

from speechio import (
    Audio,
    Instance,
    LocalModel,
    ModelSupport,
    State,
    VoiceData,
    VoiceReference,
    VoxCPMOptions,
    create_voice,
    list_models,
    support,
    synthesize,
)
from speechio._runtime.contracts import Settings
from speechio.errors import InputError, ResultError, UnsupportedError
from speechio.tts.contracts import SynthesisSupport, Target
from speechio.tts.voice.contracts import VoiceSupport
from speechio.tts.voice.data import pack

MODEL = "OpenBMB/VoxCPM2"


class Selection(TypedDict):
    voice: VoiceData | None
    reference: VoiceReference | None
    description: str | None
    instruction: str | None


@pytest.fixture
def recording() -> Audio:
    return Audio.from_samples(np.full(3200, 0.25), 16000)


def test_vox_rejects_before_loading_and_only_retries_explicitly(tmp_path: Path, speaker, recording):
    missing = VoiceReference(tmp_path / "unread.wav")
    with LocalModel(MODEL, tmp_path).open() as instance:
        for info in (
            support(MODEL),
            instance.capabilities,
            next(m for m in list_models() if m.model_id == MODEL),
        ):
            info.check_synthesis(description="warm", instruction="slow")
            info.check_synthesis(reference=missing, instruction="slow")
            info.check_voice_creation(reference=missing)
            with pytest.raises(UnsupportedError, match=r"VoxCPM2.*description"):
                info.check_synthesis(reference=missing, description="private", instruction="slow")
            for ref in (missing, None):
                with pytest.raises(UnsupportedError, match="description"):
                    info.check_voice_creation(reference=ref, description="private")
        with pytest.raises(InputError):
            create_voice(model=instance)
        for ref in (None, missing):
            with pytest.raises(UnsupportedError, match="description"):
                create_voice(model=instance, reference=ref, description="private")
        for ref in (missing, VoiceReference(recording)):
            with pytest.raises(UnsupportedError, match=r"VoxCPM2.*description") as exc:
                synthesize(
                    "line", model=instance, reference=ref, description="private", instruction="slow"
                )
            assert "private" not in str(exc.value)
        assert instance.state is State.IDLE and not speaker.extractions and not speaker.requests
        synthesize("line", model=instance, reference=VoiceReference(recording), instruction="slow")
        assert speaker.extractions == len(speaker.requests) == 1
        assert speaker.requests[0]["target_text"] == "(slow)line"
        assert speaker.requests[0]["prompt_cache"]["mode"] == "reference"


@pytest.mark.parametrize("caption", [None, "reference text"])
@pytest.mark.parametrize("stored", [False, True])
def test_vox_reuse_has_the_same_limits_as_direct(tmp_path, speaker, recording, caption, stored):
    reference = VoiceReference(recording, caption)
    model = LocalModel(MODEL, tmp_path)
    voice = create_voice(model=model, reference=reference) if stored else None
    with model.open() as instance:
        info = instance.capabilities
        if voice is not None:
            with pytest.raises(UnsupportedError, match="voice and reference"):
                synthesize(
                    "line", model=instance, voice=voice, reference=VoiceReference("unread.wav")
                )
        for description, instruction in [
            ("warm", None),
            ("warm", "slow"),
            (None, "slow"),
            (None, None),
        ]:
            conditions = Selection(
                voice=voice,
                reference=None if stored else reference,
                description=description,
                instruction=instruction,
            )
            if description or (caption and instruction):
                for check in (
                    info.check_synthesis,
                    lambda **kw: synthesize("line", model=instance, **kw),
                ):
                    with pytest.raises(
                        UnsupportedError, match="description" if description else "instruction"
                    ):
                        check(**conditions)
                assert not speaker.requests and instance.state is State.IDLE
            else:
                info.check_synthesis(**conditions)
                synthesize("line", model=instance, **conditions)
        expected = ["line"] if caption else ["(slow)line", "line"]
        assert [call["target_text"] for call in speaker.requests] == expected
        assert speaker.extractions == (1 if stored else len(expected))


@pytest.mark.parametrize(
    "invalid",
    [
        {"voice": "name"},
        {"reference": "path"},
        {"reference": VoiceReference("unread", "  ")},
        {"description": "  "},
        {"description": "\ud800"},
        {"instruction": " "},
    ],
)
def test_invalid_inputs_are_not_omissions(tmp_path, speaker, invalid: dict[str, Any]):
    with LocalModel(MODEL, tmp_path).open() as instance:
        with pytest.raises(InputError):
            instance.capabilities.check_synthesis(**invalid)
        with pytest.raises(InputError):
            synthesize("line", model=instance, **invalid)
        if invalid.keys() <= {"reference", "description"}:
            with pytest.raises(InputError):
                create_voice(model=instance, **invalid)
        assert instance.state is State.IDLE


@pytest.mark.parametrize("flag", [1, "true", None])
def test_mix_down_requires_explicit_boolean(tmp_path, speaker, flag):
    material = VoiceReference("unread.wav", mix_down=flag)
    with LocalModel(MODEL, tmp_path).open() as instance:
        with pytest.raises(InputError, match="mix_down"):
            create_voice(model=instance, reference=material)
        with pytest.raises(InputError, match="mix_down"):
            synthesize("line", model=instance, reference=material)
        assert instance.state is State.IDLE


def test_preflight_controls_leave_room_for_text(tmp_path, speaker):
    with LocalModel(MODEL, tmp_path).open() as instance:
        for desc, instruction in [("bad<|", None), (None, "bad<|"), ("d" * 8187, "i")]:
            with pytest.raises(InputError):
                instance.capabilities.check_synthesis(description=desc, instruction=instruction)
            with pytest.raises(InputError):
                synthesize("x", model=instance, description=desc, instruction=instruction)
        assert instance.state is State.IDLE
        # 8186 + 1 characters, two parentheses and the comma-space separator leave exactly one.
        desc = "  " + "d" * 8186 + " "
        instance.capabilities.check_synthesis(description=desc, instruction="i")
        speaker.text_tokenizer = lambda text: [text]
        synthesize("x", model=instance, description=desc, instruction="i")
        assert len(speaker.requests[0]["target_text"]) == 8192


class SeparateControls(SynthesisSupport):
    @staticmethod
    def prepare_target(text, description, instruction):
        return Target(text, description, instruction)

    def check_options(self, model_id, options):
        raise UnsupportedError("No model-specific options")


@dataclass(frozen=True, slots=True)
class Conditions(VoiceSupport):
    combined: bool = False

    def check_combination(self, model_id, *, creating, voice, reference, description, instruction):
        if not self.combined and description and (reference or voice):
            raise UnsupportedError(f"{model_id}: cannot add description")

    def accepts_codec(self, codec):
        return codec == "custom"

    def created_codec(self, reference, description):
        return "custom"

    @staticmethod
    def check_reference(text):
        pass


class Capture:
    def __init__(self):
        self.loads = 0
        self.spoken = []
        self.created = []
        self.result: VoiceData | None = pack("test", "custom", b"features")

    def load(self, settings):
        self.loads += 1

    def close(self):
        pass

    def synthesize(self, target, *, voice, reference, options):
        self.spoken.append((target, voice, reference))
        return np.ones(3200, dtype=np.float32)

    def create_voice(self, *, reference, description):
        self.created.append((reference, description))
        return self.result


def controlled(path, engine, *, combined=True, references=("reference", "with_text")):
    voice = Conditions(
        direct=("unspecified", "design", *references),
        creation=(*references, "design") if combined else references,
        presets=(),
        sample_rate=16000,
        min_seconds=0.1,
        max_seconds=1,
        combined=combined,
    )
    info = ModelSupport(
        "test", "test", ("cpu",), voice=voice, synthesis=SeparateControls(16000, True, 100)
    )
    return Instance(info, Settings(path, "cpu"), engine)


@pytest.mark.parametrize("combined", [True, False])
@pytest.mark.parametrize("stored", [True, False])
def test_combination_is_adapter_specific(tmp_path, recording, combined, stored):
    engine = Capture()
    voice = engine.result if stored else None
    assert engine.result is not None
    snapshot = engine.result.data
    ref = None if stored else VoiceReference(recording, "  spoken   words ")
    with controlled(tmp_path, engine, combined=combined) as instance:
        for desc, instruction in [("deep", None), ("deep", "slow"), (None, "slow"), (None, None)]:
            args = Selection(voice=voice, reference=ref, description=desc, instruction=instruction)
            if desc and not combined:
                with pytest.raises(UnsupportedError, match="description"):
                    instance.capabilities.check_synthesis(**args)
                with pytest.raises(UnsupportedError, match="description"):
                    synthesize("body", model=instance, **args)
                assert not engine.loads and not engine.spoken
                continue
            instance.capabilities.check_synthesis(**args)
            synthesize("body", model=instance, **args)
            target, actual, reference = engine.spoken[-1]
            assert (target.text, target.description, target.instruction) == (
                "body",
                desc,
                instruction,
            )
            assert actual is voice
            if stored:
                assert reference is None
            else:
                assert reference.text == "spoken words"
                np.testing.assert_array_equal(reference.audio.samples(), recording.samples())
        assert len(engine.spoken) == (4 if combined else 2)
        assert not engine.created and engine.result.data == snapshot


@pytest.mark.parametrize("combined", [True, False])
def test_independent_creation(tmp_path, recording, combined):
    engine = Capture()
    with controlled(tmp_path, engine, combined=combined) as instance:
        info = instance.capabilities
        info.check_synthesis(description="deep")
        with pytest.raises(UnsupportedError):
            info.check_synthesis(options=VoxCPMOptions())
        for ref in (None, VoiceReference(recording, "caption")):
            if not combined:
                with pytest.raises(UnsupportedError, match="description"):
                    info.check_voice_creation(reference=ref, description="deep")
                with pytest.raises(UnsupportedError, match="description"):
                    create_voice(model=instance, reference=ref, description="deep")
                assert not engine.loads
                continue
            info.check_voice_creation(reference=ref, description="deep")
            data = create_voice(model=instance, reference=ref, description="deep")
            prepared, description = engine.created[-1]
            assert description == "deep"
            if ref:
                assert prepared.text == "caption"
                np.testing.assert_array_equal(prepared.audio.samples(), recording.samples())
            else:
                assert prepared is None
            assert data == engine.result
        data = create_voice(model=instance, reference=VoiceReference(recording))
        assert len(engine.created) == (3 if combined else 1)
        assert not engine.spoken and not list(tmp_path.iterdir())
        synthesize("body", model=instance, voice=data)
        assert engine.spoken[-1][1] is data
        synthesize("body", model=instance, description="deep")
        assert engine.spoken[-1][0].description == "deep"


@pytest.mark.parametrize(
    ("conditions", "caption", "error"),
    [
        (("with_text",), None, InputError),
        (("reference",), "words", UnsupportedError),
        (("reference", "with_text"), None, None),
        (("reference", "with_text"), "words", None),
    ],
)
def test_transcript_policy(tmp_path, recording, conditions, caption, error):
    engine = Capture()
    ref = VoiceReference("unread.wav" if error else recording, caption)
    with controlled(tmp_path, engine, references=conditions) as instance:
        info = instance.capabilities
        if error:
            for operation in (
                info.check_synthesis,
                info.check_voice_creation,
                lambda **kw: create_voice(model=instance, **kw),
                lambda **kw: synthesize("body", model=instance, **kw),
            ):
                with pytest.raises(error):
                    operation(reference=ref)
            assert not engine.loads
        else:
            info.check_voice_creation(reference=ref)
            create_voice(model=instance, reference=ref)
            assert engine.created[-1][0].text == caption


def test_invalid_creation_response_cannot_escape(tmp_path, recording):
    engine = Capture()
    with controlled(tmp_path, engine) as instance:
        for invalid in (None, pack("other", "custom", b"bad"), pack("test", "wrong", b"bad")):
            engine.result = invalid
            with pytest.raises(ResultError):
                create_voice(model=instance, reference=VoiceReference(recording))
            assert instance.state is State.READY and not engine.spoken
