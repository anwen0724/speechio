"""Import the installed SDK in a fresh interpreter, without pytest's module cache."""

import sys
from pathlib import Path

from tools.verification import run_probe

IMPORT_PROBE = """
import sys

events = []
def audit(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "subprocess.Popen"}:
        events.append(event)
        raise RuntimeError(f"unexpected operation during import: {event}")

sys.addaudithook(audit)
import speechio
from speechio import list_models, support
assert list_models()
assert support('iic/SenseVoiceSmall').recognition
if {'torch', 'torchaudio', 'funasr', 'voxcpm', 'soxr', 'safetensors',
    'torchcodec', 'transformers', 'av', 'soundfile'} & sys.modules.keys():
    raise RuntimeError("model dependency loaded during query")

if events:
    raise RuntimeError(f"unexpected operations during import: {events}")
print("SPEECHIO_PROBE_COMPLETE")
"""


def test_import_without_network_or_child_processes(tmp_path: Path) -> None:
    run_probe(Path(sys.executable), tmp_path, "-c", IMPORT_PROBE)
