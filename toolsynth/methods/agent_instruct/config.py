"""AgentInstructConfig — per-run knobs (paper-anchored defaults preserved)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from toolsynth.core.config import MethodConfig


class AgentInstructConfig(MethodConfig):
    """Configuration for the AgentInstruct method (arXiv 2407.03502).

    Fields mirror the historical ``run.py`` CLI; defaults are the ``run.py``
    defaults. Seeds resolve from ``seed`` (inline text) and/or ``seed_file``
    (``-`` = stdin; text files split into seeds on blank lines, code files are
    one seed) with the ``kind`` applied to every seed (§1 line 25).
    """

    method = "agent-instruct"

    #: Table-1 skill name to run, or ``"all"`` for the 3 wired case-study
    #: skills over the same seeds (§2 lines 80-85).
    skill: str = "all"
    #: Optional seed file path (historical ``--seed-file``; ``"-"`` = stdin).
    seed_file: Optional[Path] = None
    #: Optional inline seed text (historical ``--seed``); becomes one seed.
    seed: Optional[str] = None
    #: Seed kind (§1 line 25): text documents vs source code / API snippets.
    kind: Literal["text", "code"] = "text"
    #: Tool-Use API-expansion strategy (§2.3 line 193): 1 retrieval / 2
    #: hypothesize (retrieval auto-falls-back to hypothesize when no search
    #: tool is wired).
    strategy: Literal["retrieval", "hypothesize"] = "retrieval"
    #: Tool-Use per-conversation turn cap (paper-silent; ``None`` = the
    #: skill's 10). Only affects Tool Use.
    max_turns: Optional[int] = None
    #: Cap the number of instructions serialized per skill (0 = all).
    limit: int = 0
    #: Output JSON path. The historical ``run.py`` printed to stdout when
    #: ``--output`` was absent; the framework always writes the same JSON
    #: document to a file (and reports it as the run artifact).
    output: Path = Path("runs/agent-instruct/instructions.json")
    #: Emit per-seed / per-flow progress to stderr (historical ``--verbose`` /
    #: ``AGENTINSTRUCT_VERBOSE=1``).
    verbose: bool = False
