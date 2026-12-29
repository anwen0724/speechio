"""Design a synthetic reference and reuse its features in a different instance."""

import argparse
from pathlib import Path

from speechio import LocalModel, VoiceData, VoiceReference, create_voice, synthesize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    model = LocalModel("OpenBMB/VoxCPM2", args.directory, device=args.device)
    text = "雨后的清晨, 山谷里还飘着薄雾。远处传来几声清脆的鸟鸣。"
    with model.open() as speaker:
        sample = synthesize(text, model=speaker, description="低沉的男中音, 沉稳自然")
        sample.save(args.output / "design.wav")
        clone = VoiceReference(sample)
        synthesize("阳光穿过了云层。", model=speaker, reference=clone).save(
            args.output / "clone.wav"
        )
        # For real recordings, use an authorized clip and its verified transcript.
        voice = create_voice(model=speaker, reference=VoiceReference(sample, text=text))
        voice.save(args.output / "narrator.siov")

    loaded = VoiceData(args.output / "narrator.siov")
    synthesize("一只小船驶向湖心。", model=model, voice=loaded).save(args.output / "next.wav")


if __name__ == "__main__":
    main()
