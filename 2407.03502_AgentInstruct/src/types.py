"""Shared data records that flow between AgentInstruct stages.

These are pure data carriers. They implement no algorithm themselves; they are
the payloads operated on by the §2 algorithms:

* ``Seed`` / ``TransformedSeed`` are the inputs/outputs of the Content
  Transformation Flow (§2 / Alg-2; §2 lines 57, 65-67) and flow into the Seed
  Instruction Flow (§2 / Alg-3, line 59).
* ``Instruction`` is the output of the Seed Instruction Flow (§2 / Alg-3) and
  the input/output of the Refinement Flow (§2 / Alg-4, line 61); its ``payload``
  holds the prompt-side payload of a synthetic pair:
  ``{"passage": ..., "question": ...}`` for Reading Comprehension
  (§2.1 line 131), ``{"text": ..., "modification_instruction": ...}`` for Text
  Modification (§2.2 lines 159, 183), or
  ``{"system_message": ..., "user_turn": ...}`` for Tool Use
  (§2.3 lines 326-350).
* ``Suggestion`` is the output of a Refinement Suggester agent
  (§2 / Alg-4, line 74).
"""

from dataclasses import dataclass
from typing import Literal


@dataclass
class Seed:
    """A raw seed used to bootstrap an AgentInstruct run.

    Seeds are "raw documents as input" (§1 line 25): either unstructured text
    documents or source code (§1 lines 25, 33; §2.3 line 193 names source code
    snippets and API descriptions as Tool-Use seeds).

    Attributes:
        text: The raw content of the seed.
        kind: ``"text"`` for unstructured text documents, ``"code"`` for source
            code snippets / API descriptions.
    """

    text: str
    kind: Literal["text", "code"]


@dataclass
class TransformedSeed:
    """The intermediate representation emitted by the Content Transformation
    Flow (§2 / Alg-2; §2 lines 57, 65-67).

    A content-transformation agent "assess[es] the seed article and attempt[s]
    to generate the text passages" (§2.1 line 99); its textual output becomes
    ``content`` and is handed to the Seed Instruction Flow (§2 line 59).

    Attributes:
        raw: The original ``Seed`` that was transformed.
        content: The transformed representation (e.g. a passage for RC, an API
            list JSON for Tool Use).
        source_agent: The role/label of the transformation agent that produced
            ``content`` (used by orchestration to route the downstream taxonomy
            subset, §2.1 line 131).
    """

    raw: Seed
    content: str
    source_agent: str


@dataclass
class Instruction:
    """A single synthetic (prompt-side) instruction.

    Produced by the Seed Instruction Flow (§2 / Alg-3) and refined by the
    Refinement Flow (§2 / Alg-4). ``payload`` carries the prompt-side fields
    whose shape depends on the skill (see module docstring). The associated
    response is generated downstream by the teacher LLM / tools where the flow
    specifies (e.g. Tool-Use multi-turn conversations, §2.3 lines 324-407).

    Attributes:
        payload: The prompt-side payload dict, e.g.
            ``{"passage": ..., "question": ...}`` for RC (§2.1 line 131),
            ``{"text": ..., "modification_instruction": ...}`` for Text-Mod
            (§2.2 line 159), or
            ``{"system_message": ..., "user_turn": ...}`` for Tool-Use
            (§2.3 lines 326-350).
        skill: The skill name this instruction belongs to (e.g.
            ``"Reading Comprehension"``, ``"Text Modification"``, ``"Tool Use"``;
            §2 lines 80-85, Table 1 line 89).
        category: The taxonomy category that produced this instruction (e.g. an
            RC question type, a Text-Mod task type, or a Tool-Use leaf task
            category; §2 line 72, §2.1 lines 127-131).
    """

    payload: dict
    skill: str
    category: str


@dataclass
class Suggestion:
    """A single intricacy-increasing proposal emitted by a Refinement Suggester
    agent (§2 / Alg-4, line 74: "Suggester agents initially propose various
    approaches to increase the intricacy of the initial instructions").

    The Editor agent consumes each suggestion and rewrites the instruction
    accordingly (§2 / Alg-4, line 74).

    Attributes:
        text: The suggestion text.
    """

    text: str


@dataclass
class SkillFlows:
    """A bundle of the three flows that realize one AgentInstruct skill.

    Each of the 17 skills (§2 line 78, Table 1 line 89) is wired by bundling
    its skill-specific Content Transformation Flow, Seed Instruction Flow, and
    Refinement Flow (§2 lines 65-74; Figure 2 steps 3-5, §2 lines 57-61). The
    orchestrator (§2 / Alg-5, §2 lines 51-63) consumes one ``SkillFlows`` per
    run and drives the three flows in sequence over each seed.

    This dataclass lives in :mod:`src.types` (a leaf module with no heavy
    imports) rather than in :mod:`src.orchestrator` to avoid a circular import:
    the per-skill wirings in :mod:`src.skills.*` construct and return a
    ``SkillFlows``, and the orchestrator imports those skill modules to
    pre-register them — so ``SkillFlows`` must be importable without importing
    the orchestrator. The flow fields are typed ``object`` to keep this module
    dependency-free (the concrete flow classes live in :mod:`src.flows.*` and
    are validated structurally by the orchestrator at runtime).

    Attributes:
        content_transformation: The skill's Content Transformation Flow
            (:class:`src.flows.content_transformation.ContentTransformationFlow`
            or, for Tool-Use, a ``ToolUseContentTransformationFlow``). Realizes
            §2 / Alg-2 (RC: Alg-6; Tool-Use: Alg-11).
        seed_instruction: The skill's Seed Instruction Flow
            (:class:`src.flows.seed_instruction.SeedInstructionFlow`). Realizes
            §2 / Alg-3 (RC: Alg-7; Text-Mod: Alg-9; Tool-Use: Alg-12).
        refinement: The skill's Refinement Flow
            (:class:`src.flows.refinement.RefinementFlow`). Realizes
            §2 / Alg-4 (RC: Alg-8; Text-Mod: Alg-10; Tool-Use: Alg-13).
    """

    content_transformation: object
    seed_instruction: object
    refinement: object
