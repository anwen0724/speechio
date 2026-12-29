"""Generate non-sensitive samples for listening; no real voice or ASR weights needed."""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from speechio import (
    Audio,
    LocalModel,
    State,
    VoiceClone,
    VoiceData,
    VoiceDesign,
    VoxCPMOptions,
    create_voice,
    synthesize,
)
from speechio.errors import UnsupportedError


def check(clip: Audio, directory: Path, name: str) -> None:
    path = directory / f"{name}.wav"
    clip.save(path)
    samples = Audio(path).samples()
    if (clip.sample_rate, clip.channels, clip.subtype) != (48000, 1, "FLOAT"):
        raise RuntimeError("Unexpected synthesis format")
    if (
        not np.array_equal(samples, clip.samples())
        or not np.isfinite(samples).all()
        or not samples.any()
    ):
        raise RuntimeError("Invalid waveform or failed round trip")
    print(name, clip.duration, "s", "peak:", round(float(np.abs(samples).max()), 3), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path, help="New directory for samples and voice data")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=False)
    events: list[str] = []

    def deny_network(event: str, _args: tuple[object, ...]) -> None:
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
            events.append(event)
            raise RuntimeError("Unexpected network access")

    sys.addaudithook(deny_network)
    before = list(logging.root.handlers)
    model = LocalModel("OpenBMB/VoxCPM2", args.model_dir, args.device)
    line = "明天早上, 我们一起去看海。"
    script = "傍晚的海面十分平静。远处, 一艘白色的帆船正慢慢靠近码头。"
    original = synthesize(line, model=model)
    check(original, output, "plain")
    with model.open() as speaker:
        check(
            synthesize(
                line,
                model=speaker,
                instruction="放慢语速, 轻声说话",
                options=VoxCPMOptions(steps=8),
            ),
            output,
            "slow",
        )
        reference = synthesize(
            script,
            model=speaker,
            voice=VoiceDesign("低沉浑厚的男中音"),
            instruction="沉稳地讲故事",
            options=VoxCPMOptions(steps=8),
        )
        check(reference, output, "design")
        check(synthesize(line, model=speaker), output, "default-after-design")
        for name, caption in (("ref", None), ("both", script)):
            clone = VoiceClone(reference, caption)
            result = synthesize(
                "海风吹过灯塔, 渔船回来了。",
                model=speaker,
                voice=clone,
                instruction="平静地说" if caption is None else None,
            )
            check(result, output, name)
            data = create_voice(clone, model=speaker)
            data.save(output / f"{name}.siov")
    if speaker.state != State.CLOSED or original.data != (output / "plain.wav").read_bytes():
        raise RuntimeError("Output or lifecycle changed unexpectedly")
    del reference, clone
    with model.open() as second:
        for name in ("both", "ref"):
            voice = VoiceData(output / f"{name}.siov")
            if name == "both":
                try:
                    synthesize(line, model=second, voice=voice, instruction="慢速")
                except UnsupportedError:
                    if second.state != State.IDLE:
                        raise RuntimeError("Model loaded for incompatible input") from None
                else:
                    raise RuntimeError("Accepted incompatible voice options")
            check(
                synthesize("天黑了, 岸边的灯亮了。", model=second, voice=voice),
                output,
                f"{name}-reuse",
            )
            if voice.data != (output / f"{name}.siov").read_bytes():
                raise RuntimeError("Voice data was mutated")
    if second.state != State.CLOSED or events or before != logging.root.handlers:
        raise RuntimeError("Unexpected lifecycle, network or root logging effect")
    print("Check the generated samples against the scripts by listening.")


if __name__ == "__main__":
    main()
