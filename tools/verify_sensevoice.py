"""Run against an installed SDK with a known, non-sensitive test recording."""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from speechio import Audio, LocalModel, State, recognize
from speechio.errors import UnsupportedError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("expected", help="Expected phrase within the reference recording")
    parser.add_argument("--language", default="zh")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    events: list[str] = []

    def deny_network(event: str, _args: tuple[object, ...]) -> None:
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
            events.append(event)
            raise RuntimeError("Unexpected network access")

    sys.addaudithook(deny_network)
    before = list(logging.root.handlers)
    model = LocalModel("iic/SenseVoiceSmall", args.model_dir, args.device)
    audio = Audio(args.recording)
    with model.open() as instance:
        try:
            recognize(audio, model=instance, timestamps="word")
        except UnsupportedError:
            if instance.state != State.IDLE:
                raise RuntimeError("Model loaded on preflight rejection") from None
        else:
            raise RuntimeError("Unsupported granularity was accepted")

        result = recognize(args.recording, model=instance, timestamps="token")
        if not result.timestamps or args.expected not in result.text:
            raise RuntimeError("Missing timestamps or expected phrase")
        print(
            result.language,
            len(result.timestamps),
            "units",
            result.timestamps[0].start_ms,
            result.timestamps[-1].end_ms,
            "ms",
        )
        silence = Audio.from_samples(np.zeros(16000), 16000)
        if recognize(silence, model=instance).has_speech:
            raise RuntimeError("Silence produced text")
        again = recognize(audio.data, model=instance, language=args.language)
        if again.timestamps is not None or args.expected not in again.text:
            raise RuntimeError("Unexpected result on instance reuse")
    if instance.state != State.CLOSED or events or before != logging.root.handlers:
        raise RuntimeError("Unexpected lifecycle, network or root logging effect")
    print("Verified: local transcription, timing, silence, reuse and close")


if __name__ == "__main__":
    main()
