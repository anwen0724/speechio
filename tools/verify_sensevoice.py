"""Run against an installed SDK with a known, non-sensitive test recording."""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from speechio import Audio, LocalModel, Recognition, State, recognize
from speechio.errors import UnsupportedError


def verify_alignment(result: Recognition, audio: Audio) -> None:
    if (
        not result.timestamps
        or result.time_unit != "token"
        or result.time_source != "SenseVoiceSmall CTC"
    ):
        raise RuntimeError("Missing model alignment or incorrect provenance")
    end = 0
    units = []
    for span in result.timestamps:
        if not span.text.strip() or not end <= span.start_ms < span.end_ms:
            raise RuntimeError("Empty unit, invalid order or duration")
        units.extend(span.text.split())
        end = span.end_ms
    if end * audio.sample_rate > audio.frames * 1000:
        raise RuntimeError("Alignment extends beyond the original recording")
    if "".join(units) != "".join(result.text.split()):
        raise RuntimeError("Alignment does not cover the transcript")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("expected", help="Expected phrase within the reference recording")
    parser.add_argument("--language", default="zh")
    parser.add_argument("--expected-language", help="Expected detected language in auto mode")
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
        if args.expected_language is not None and result.language != args.expected_language:
            raise RuntimeError("Unexpected detected language")
        verify_alignment(result, audio)
        print(
            result.language,
            len(result.timestamps),
            "units",
            result.timestamps[0].start_ms,
            result.timestamps[-1].end_ms,
            "ms",
        )
        silence = Audio.from_samples(np.zeros(16000), 16000)
        for timing in (None, "token"):
            quiet = recognize(silence, model=instance, timestamps=timing)
            expected = (
                Recognition("", None, None, None, None)
                if timing is None
                else Recognition("", None, (), "token", "digital silence")
            )
            if quiet != expected or quiet.has_speech:
                raise RuntimeError("Unexpected silence result")
        again = recognize(audio.data, model=instance, language=args.language)
        if (
            not (again.timestamps is again.time_source is again.time_unit is None)
            or args.expected not in again.text
        ):
            raise RuntimeError("Unexpected result on instance reuse")
    if instance.state != State.CLOSED or events or before != logging.root.handlers:
        raise RuntimeError("Unexpected lifecycle, network or root logging effect")
    print("Verified: local transcription, timing, silence, reuse and close")


if __name__ == "__main__":
    main()
