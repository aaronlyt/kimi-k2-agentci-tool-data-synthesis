"""Enable ``python -m toolace`` to run the pipeline CLI (delegates to run.main)."""

from __future__ import annotations

import sys

from .run import main

if __name__ == "__main__":
    sys.exit(main())
