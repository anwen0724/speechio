"""Run only with the consumer interpreter created by tools/verify_package.py."""

import io
import sys
import wave
from importlib.metadata import distribution
from pathlib import Path

import numpy as np

import speechio
from speechio.errors import DependencyError
from speechio.tts import voice as tts_voice

dist = distribution("speechio")
assert dist.version == sys.argv[1], f"Unexpected installed version: {dist.version}"
assert dist.metadata["Requires-Python"] == ">=3.12"
assert dist.metadata["License-Expression"] == "MIT"

module = Path(speechio.__file__).resolve()
assert module.is_relative_to(Path(sys.prefix).resolve()), f"Imported outside consumer: {module}"
assert module.with_name("py.typed").is_file(), "Missing PEP 561 type marker"

for name in ("VoiceClone", "VoiceData", "VoiceDesign"):
    assert getattr(tts_voice, name) is getattr(speechio, name)
assert "speechio.tts.task" not in sys.modules and "speechio.tts.voice.task" not in sys.modules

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
reference = speechio.Audio.from_samples(np.full(48000, 0.1), 48000)
try:
    speechio.create_voice(speechio.VoiceClone(reference), model=tts)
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
