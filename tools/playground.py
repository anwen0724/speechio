"""Keep the original script entry point for source checkouts."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from apps.playground.server import main

    main()
