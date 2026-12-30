"""Run only with the consumer interpreter created by tools/verify_package.py."""

import io
import sys
import wave
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path
from zlib import crc32

import numpy as np

import speechio
from speechio.errors import DependencyError, UnsupportedError
from speechio.tts import voice as tts_voice

dist = distribution("speechio")
assert dist.version == sys.argv[1], f"Unexpected installed version: {dist.version}"
assert dist.metadata["Requires-Python"] == ">=3.12"
assert dist.metadata["License-Expression"] == "MIT"

module = Path(speechio.__file__).resolve()
assert module.is_relative_to(Path(sys.prefix).resolve()), f"Imported outside consumer: {module}"
assert module.with_name("py.typed").is_file(), "Missing PEP 561 type marker"

for name in ("VoiceClone", "VoiceDesign"):
    assert not hasattr(speechio, name) and not hasattr(tts_voice, name)
for name in ("VoiceData", "VoiceReference"):
    assert getattr(tts_voice, name) is getattr(speechio, name)
assert "speechio.tts.task" not in sys.modules and "speechio.tts.voice.task" not in sys.modules

assert find_spec("av") is not None and find_spec("soundfile") is None
buffer = io.BytesIO()
with wave.open(buffer, "wb") as recording:
    recording.setparams((1, 2, 16000, 0, "NONE", ""))
    recording.writeframes(b"\0@" * 160)
audio = speechio.Audio(buffer.getvalue())
assert audio.sample_rate == 16000 and audio.duration == 0.01
assert audio.samples()[0, 0] == 0.5
audio.save("copy.wav")
assert Path("copy.wav").read_bytes() == buffer.getvalue()
assert not {"torch", "funasr", "voxcpm", "soxr"}.intersection(sys.modules)
assert "list_models" in speechio.__all__
models = speechio.list_models()
assert {info.model_id for info in models} == {"iic/SenseVoiceSmall", "OpenBMB/VoxCPM2"}
assert all(info == speechio.support(info.model_id) for info in models)
model = speechio.LocalModel("iic/SenseVoiceSmall", Path.cwd())
assert speechio.support(model.model_id).recognition is not None
with model.open() as instance:
    recording_48k = speechio.Audio.from_samples(np.ones(4800), 48000)
    try:
        speechio.recognize(recording_48k, model=instance)
    except DependencyError as error:
        assert model.model_id in str(error) and "local" in str(error) and "soxr" in str(error)
        assert instance.state == speechio.State.IDLE
    else:
        raise AssertionError("Base install unexpectedly resampled audio")
    try:
        instance.prepare()
    except DependencyError as error:
        assert model.model_id in str(error) and "local" in str(error)
    else:
        raise AssertionError("Base install unexpectedly loaded a real model")
tts = speechio.LocalModel("OpenBMB/VoxCPM2", Path.cwd())
assert speechio.support(tts.model_id).synthesis is not None
voice = speechio.support(tts.model_id).voice
assert voice is not None and voice.design and "design" not in voice.creation
# The base install handles the v1 envelope without decoding the opaque feature payload.
for codec in ("vox2-ref-1", "vox2-ref-text-1"):
    body = b"SIOV\x01OpenBMB/VoxCPM2\x00" + codec.encode() + b"\x00opaque"
    envelope = body + crc32(body).to_bytes(4, "little")
    saved = Path(codec + ".siov")
    speechio.VoiceData(envelope).save(saved)
    restored = speechio.VoiceData(saved)
    assert restored.data == envelope and restored.codec == codec
    speechio.support(tts.model_id).check_synthesis(voice=restored)

missing = speechio.VoiceReference("unread.wav")
for info in (next(m for m in models if m.model_id == tts.model_id), speechio.support(tts.model_id)):
    info.check_synthesis(reference=missing, instruction="slow")
    info.check_voice_creation(reference=missing)
    try:
        info.check_synthesis(reference=missing, description="warm", instruction="slow")
    except UnsupportedError as error:
        assert "description" in str(error)
    else:
        raise AssertionError("Unsupported combination accepted")
reference = speechio.Audio.from_samples(np.full(48000, 0.1), 48000)
try:
    speechio.create_voice(model=tts, reference=speechio.VoiceReference(reference))
except DependencyError as error:
    assert tts.model_id in str(error) and "local" in str(error) and "soxr" in str(error)
else:
    raise AssertionError("Base install unexpectedly resampled a clone")
assert not {"torch", "funasr", "voxcpm", "safetensors", "soxr"}.intersection(sys.modules)
try:
    speechio.synthesize("Hello", model=tts)
except DependencyError as error:
    assert tts.model_id in str(error) and "local" in str(error)
else:
    raise AssertionError("Base install unexpectedly loaded VoxCPM")
assert audio.samples()[0, 0] == 0.5
print(f"Installed speechio {dist.version}: {module}", file=sys.stderr)
print("SPEECHIO_PROBE_COMPLETE")
