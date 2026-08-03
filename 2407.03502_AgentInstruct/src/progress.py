"""Optional stderr progress logging, opt-in via ``AGENTINSTRUCT_VERBOSE``.

The pipeline (orchestrator + three flows) is silent by design: it makes many
sequential teacher-LLM calls and prints nothing until ``run.py`` dumps the
final JSON dataset. For a long run that looks like a hang. Set
``AGENTINSTRUCT_VERBOSE`` (env var, or ``run.py --verbose``) to emit per-seed /
per-flow progress to **stderr** so the run shows live activity.

* **stdout is never touched** — the JSON dataset on stdout stays clean and
  machine-parseable regardless of verbosity.
* The flag is read at *call* time, so ``run.py --verbose`` setting the env var
  after import still takes effect (the log lines fire during ``.run()``).
* Off by default → no behavior change, no output, no test churn.
"""

import os
import sys

_TRUE = {"1", "true", "yes", "on"}


def enabled() -> bool:
    """True iff ``AGENTINSTRUCT_VERBOSE`` is set to a truthy value."""
    return os.environ.get("AGENTINSTRUCT_VERBOSE", "").strip().lower() in _TRUE


def log(message: str) -> None:
    """Print ``message`` to stderr iff verbose; otherwise a no-op."""
    if enabled():
        print(message, file=sys.stderr, flush=True)
