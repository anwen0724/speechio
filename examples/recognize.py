"""Transcribe a local recording with SenseVoiceSmall."""

import argparse
from pathlib import Path

from speechio import LocalModel, recognize

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model_dir", type=Path)
parser.add_argument("recording", type=Path)
parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
parser.add_argument("--language", default="auto")
parser.add_argument("--timestamps", action="store_true")
parser.add_argument("--mix-down", action="store_true", help="Average all channels")
args = parser.parse_args()

model = LocalModel("iic/SenseVoiceSmall", args.model_dir, device=args.device)
result = recognize(
    args.recording,
    model=model,
    language=args.language,
    timestamps="token" if args.timestamps else None,
    mix_down=args.mix_down,
)
print(result.text if result.has_speech else "(no speech)")
for span in result.timestamps or ():
    print(f"{span.start_ms:>6} - {span.end_ms:>6} ms  {span.text}")
