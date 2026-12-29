"""Run only with the consumer interpreter created by tools/verify_package.py."""

import sys
from importlib.metadata import distribution
from pathlib import Path

import speechio

dist = distribution("speechio")
assert dist.version == sys.argv[1], f"Unexpected installed version: {dist.version}"
assert dist.metadata["Requires-Python"] == ">=3.12"
assert dist.metadata["License-Expression"] == "MIT"

module = Path(speechio.__file__).resolve()
assert module.is_relative_to(Path(sys.prefix).resolve()), f"Imported outside consumer: {module}"
assert module.with_name("py.typed").is_file(), "Missing PEP 561 type marker"
print(f"Installed speechio {dist.version}: {module}", file=sys.stderr)
print("SPEECHIO_PROBE_COMPLETE")
