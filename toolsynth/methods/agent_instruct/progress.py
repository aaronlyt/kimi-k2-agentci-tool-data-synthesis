"""AgentInstruct progress lines on stdlib logging (historically opt-in).

The pipeline (orchestrator + three flows) makes many sequential teacher-LLM
calls with no per-stage progress of its own; for a long run that looks like a
hang. The historical ``--verbose`` / ``AGENTINSTRUCT_VERBOSE`` switch printed
per-seed / per-flow lines to stderr — those lines now ride stdlib logging so
the whole framework shares one verbosity knob:

* default: lines fire at ``DEBUG`` (silent at the CLI's default ``INFO``);
* ``AGENTINSTRUCT_VERBOSE`` (env var, or the config's ``verbose`` flag, which
  sets it in ``setup``): promoted to ``INFO`` — the historical opt-in;
* ``toolsynth run agent-instruct --log-level DEBUG`` shows them without the
  flag.

stdout is never touched, and the flag is read at *call* time, so setting the
env var after import still takes effect (the lines fire during ``.run()``).
"""

import logging
import os

_TRUE = {"1", "true", "yes", "on"}

_logger = logging.getLogger(__name__)


def enabled() -> bool:
    """True iff ``AGENTINSTRUCT_VERBOSE`` is set to a truthy value."""
    return os.environ.get("AGENTINSTRUCT_VERBOSE", "").strip().lower() in _TRUE


def log(message: str) -> None:
    """Emit ``message`` at INFO when verbose, else at DEBUG (see module doc)."""
    _logger.log(logging.INFO if enabled() else logging.DEBUG, message)
