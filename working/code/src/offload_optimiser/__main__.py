"""Module entrypoint for `python -m offload_optimiser`."""

from __future__ import annotations

import sys

from offload_optimiser.cli import main

if __name__ == "__main__":
    sys.exit(main())
