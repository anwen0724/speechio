"""Read without a model, inspect, pass through memory and save unchanged."""

import argparse
from pathlib import Path

from speechio import Audio

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
# Preserve a trailing separator so save() can reject a missing file name.
parser.add_argument("destination")
args = parser.parse_args()
audio = Audio(args.source)
print(audio.format, audio.subtype, audio.sample_rate, audio.channels, audio.duration)
Audio(audio.data).save(args.destination)
