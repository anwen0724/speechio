"""Read without a model, inspect, pass through memory and save unchanged."""

import argparse
from pathlib import Path

from speechio import Audio

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("destination", type=Path)
args = parser.parse_args()
audio = Audio(args.source)
print(audio.format, audio.subtype, audio.sample_rate, audio.channels, audio.duration)
Audio(audio.data).save(args.destination)
