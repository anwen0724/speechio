"""Read two passages with a single local model."""

import argparse
from pathlib import Path

from speechio import LocalModel, synthesize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    model = LocalModel("OpenBMB/VoxCPM2", args.directory, device=args.device)
    with model.open() as speaker:
        first = synthesize("窗外的雨停了。远处的天空出现了一道彩虹。", model=speaker)
        second = synthesize(
            "我们带上雨伞一起去河边走走吧。", model=speaker, instruction="用轻快的语气说话"
        )
    for name, clip in [("first", first), ("second", second)]:
        clip.save(args.output / f"{name}.wav")
        print(name, clip.sample_rate, "Hz", clip.duration, "s")


if __name__ == "__main__":
    main()
