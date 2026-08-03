"""Generic Seed Instruction Generation Flow (§2 / Alg-3).

Realizes the third stage of the AgentInstruct pipeline (Figure 2 step 4,
§2 line 59): "Route it through a series of instruction creation Agents to
create a diverse set of instructions (Seed Instruction Creation Flow)".

Per §2 line 72 the flow "comprising of multiple agents takes as input the
transformed seed from the Content Transformation Flow and generates a set
of diverse instructions. The only goal of the Seed Instruction Flow is to
introduce diversity for which it often relies on a pre-defined, but
extensible, taxonomy."

For Reading Comprehension, §2.1 line 131 specifies: "We have defined
multiple Agents targeting these categories. Each of these agent receives
as input a piece of text and generates a list of questions based on a
predefined question type. The orchestration process will engage a subset
of these agents, determined by the content transformation agent in the
preceding step. Upon completion of this phase, we will obtain a
collection of (passage, question) pairs …".

For Text Modification, §2.2 line 159 specifies: "We define an Agent for
each of the task type. Each agent takes as input a piece of text and
creates several text modification tasks of the associated type.".

This flow is **substrate-agnostic**: it consumes only ``Agent.run(
user_message)->str`` and the ``TransformedSeed`` / ``Instruction``
records. It never touches the LLM substrate directly.

Paper-silent implementation choices
-----------------------------------
1. **Output parsing.** The paper states agents "generates a list of
   questions" (§2.1 line 131) / "creates several text modification tasks"
   (§2.2 line 159) but never specifies the textual output format (it
   demonstrates by example only). :func:`parse_instructions` splits the
   free-text output on blank lines and common numbered / bulleted list
   markers; this format is paper-silent and documented as such. It does
   not invent paper content.
2. **Instruction payload shape.** Each parsed item is wrapped in the
   uniform ``{"context": <transformed content>, "instruction": <item>}``
   payload so the generic Refinement flow (Alg-4) can operate on it
   skill-agnostically. The field name ``context`` is paper-silent (the
   paper describes "(passage, question) pairs" §2.1 line 131 / "(text,
   text modification instruction) pair" §2.2 line 183 by example only).
3. **Skill name.** The :class:`Instruction.skill` attribute is required
   by :class:`src.types.Instruction`; the paper names the 17 skills
   (Table 1, §2 line 78) but the generic flow is skill-agnostic, so the
   skill name is injected at construction (``__init__(..., skill="")``)
   by the per-skill wiring (Phase 4).
"""

import random
import re

from src import progress
from src.agent import Agent
from src.types import Instruction, TransformedSeed

# Regex matching common list-item markers a taxonomy agent might emit:
#   "1.", "1)", "(1)", "- ", "* ", "• ", "Suggestion 1:", "Question 2:",
#   "Instruction 3:", etc. Matches are anchored at line start (multiline).
_LIST_ITEM_RE = re.compile(
    r"""(?mx)
    ^[ \t]*
    (?:
        \d+[.)]                         # 1.   or   1)
      | \(\d+\)                         # (1)
      | [-*•]                           # - * •
      | (?:Suggestion|Question|Instruction|Task|Item)\s+\d+[:.)]?\s*  # labeled
    )
    [ \t]*
    """
)


def parse_instructions(text: str) -> list[str]:
    """Parse an agent's free-text output into discrete instruction strings.

    Paper-silent: the paper states agents "generates a list of questions"
    (§2.1 line 131) / "creates several text modification tasks" (§2.2 line
    159) but never specifies the textual output format (demonstrates by
    example only). This parser recovers discrete items by:

      * First trying a list-marker split (:data:`_LIST_ITEM_RE`), which
        handles "1.", "1)", "(1)", "- ", "* ", "• ", and labeled markers
        ("Suggestion 1:", "Question 2:", …). When at least one marker is
        found, the text is split at each marker and the content following
        each marker (stripped) becomes one item.
      * Falling back to a blank-line split (paragraph break) when no list
        markers are present.

    Empty / whitespace-only items are discarded. Returns ``[]`` for empty
    or unparseable input (an agent that emits zero parseable instructions
    contributes nothing — §2/Alg-3 boundary condition).
    """
    if not text or not text.strip():
        return []

    marker_positions = [m.start() for m in _LIST_ITEM_RE.finditer(text)]
    items: list[str]
    if marker_positions:
        # Prepend a sentinel so content before the first marker (e.g. a
        # "Here are the questions:" preamble) is not lost as an item only
        # if it is non-trivial; the generic behavior is to take what
        # follows each marker.
        chunks: list[str] = []
        for idx, start in enumerate(marker_positions):
            end = (
                marker_positions[idx + 1]
                if idx + 1 < len(marker_positions)
                else len(text)
            )
            chunk = text[start:end]
            # Strip the leading marker itself.
            chunk = _LIST_ITEM_RE.sub("", chunk, count=1)
            chunks.append(chunk)
        items = chunks
    else:
        # No list markers: split on blank lines (paragraph boundaries).
        items = re.split(r"(?:\r?\n){2,}", text)

    cleaned = [it.strip() for it in items]
    return [it for it in cleaned if it]


class SeedInstructionFlow:
    """Engage (a subset of) taxonomy agents to generate diverse instructions.

    Implements §2 / Alg-3. The flow holds the skill's taxonomy-agent
    registry (one agent per taxonomy category, §2.1 line 129 / §2.2 line
    159); on each ``run`` it engages either the provided ``engaged_subset``
    of category labels or all agents (§2.1 line 131: "engage a subset of
    these agents"), runs each engaged agent over the transformed seed, and
    aggregates the parsed :class:`~src.types.Instruction` records.

    Args:
        taxonomy_agents: One agent per taxonomy category (extensible per
            §2 line 72). Each agent's ``role`` IS its category label (see
            reconciliation note below).
        engagement_policy: Engagement policy name.

            * ``"subset"`` (default) — engage a (possibly proper) subset of
              the taxonomy agents per ``run`` (§2.1 line 131: "The
              orchestration process will engage a subset of these agents,
              determined by the content transformation agent in the
              preceding step"). The subset is supplied to :meth:`run` via
              ``engaged_subset``; when ``engaged_subset`` is ``None`` all
              agents engage. This is the Reading Comprehension policy.
            * ``"random_one"`` — randomly pick **exactly one** taxonomy
              agent per ``run`` via ``rng.choice(taxonomy_agents)`` and run
              only it (§2.2 line 183: "the seed instruction creation flow
              randomly picks one of the 18 agents"). This is the Text
              Modification policy; ``engaged_subset`` is ignored under this
              policy (the paper-stated selection rule supersedes any
              caller-supplied subset).
        skill: The skill name stamped onto every emitted
            :class:`~src.types.Instruction` (the generic flow is
            skill-agnostic; the per-skill wiring injects this, e.g.
            "Reading Comprehension" / "Text Modification" per Table 1,
            §2 line 78). Defaults to ``""``.
        rng: Optional :class:`random.Random` used only by the
            ``"random_one"`` policy to pick the single agent
            (paper-silent RNG — §2.2 line 183 says only "randomly picks
            one"; injected for determinism in tests; default is a fresh
            ``random.Random()``). Ignored under ``"subset"``.

    Reconciliation note
    -------------------
    Plan §2 / Alg-3 pseudocode writes the subset filter as
    ``a.category in engaged_subset``. The Phase-1 :class:`~src.agent.Agent`
    exposes its category label as the ``.role`` attribute (Phase-2 taxonomy
    builders construct ``Agent(role=<category_label>, instructions, …)``).
    The filter therefore keys on ``agent.role``::

        # Alg-3 denotes the agent's category label; Agent exposes it as .role
        active = [a for a in taxonomy_agents if a.role in engaged_subset]
    """

    def __init__(
        self,
        taxonomy_agents: list[Agent],
        engagement_policy: str = "subset",
        skill: str = "",
        rng: random.Random | None = None,
    ) -> None:
        self._taxonomy_agents = list(taxonomy_agents)
        self._engagement_policy = engagement_policy
        self._skill = skill
        # Paper-silent RNG; only used by the "random_one" policy (§2.2 line 183).
        self._rng = rng if rng is not None else random.Random()

    def run(
        self,
        transformed: TransformedSeed,
        engaged_subset: list[str] | None = None,
    ) -> list[Instruction]:
        """Generate the diverse instruction collection for ``transformed``.

        Steps (§2 / Alg-3):
          1. Determine the engaged agents per the flow's
             ``engagement_policy``:
             * ``"subset"`` — when ``engaged_subset`` is not ``None``,
               keep only the taxonomy agents whose ``role`` is in it
               (§2.1 line 131: "engage a subset"); otherwise engage all
               agents.
             * ``"random_one"`` — pick exactly one taxonomy agent at
               random via ``rng.choice`` (§2.2 line 183: "randomly picks
               one of the 18 agents"); ``engaged_subset`` is ignored.
          2. For each engaged agent, run it once over
             ``transformed.content`` and parse its free-text output into
             discrete items (§2.1 line 131: "generates a list of
             questions" / §2.2 line 159: "creates several text
             modification tasks").
          3. Wrap each parsed item in an :class:`~src.types.Instruction`
             with the uniform ``{"context": transformed.content,
             "instruction": item}`` payload (paper-silent payload shape —
             see module docstring), the flow's ``skill`` name, and the
             agent's category label (``agent.role``).
          4. Aggregate all emitted records and return the list (this is
             the "(passage, question) pairs" / "(text, text modification
             instruction) pair" input to Refinement — §2.1 line 131 /
             §2.2 line 183).

        Boundary conditions: an agent that emits zero parseable items
        contributes nothing (the collection is the union — §2/Alg-3).
        Empty ``active`` (empty registry or subset miss) → empty list.
        Under ``"random_one"`` an empty registry → empty list (nothing to
        pick).
        """
        if self._engagement_policy == "random_one":
            # §2.2 line 183: "randomly picks one of the 18 agents". An empty
            # registry has nothing to pick (§2/Alg-3 empty-active boundary).
            if not self._taxonomy_agents:
                active = []
            else:
                active = [self._rng.choice(self._taxonomy_agents)]
        elif engaged_subset is not None:
            # Alg-3 denotes the agent's category label; Agent exposes it as .role
            active = [
                a for a in self._taxonomy_agents if a.role in engaged_subset
            ]
        else:
            active = list(self._taxonomy_agents)

        progress.log(
            f"  seed_instruction ({self._engagement_policy}): engaged "
            f"{len(active)} agent(s) "
            f"[{', '.join(a.role for a in active) or '<none>'}]"
        )
        instructions: list[Instruction] = []
        for agent in active:
            text_output = agent.run(user_message=transformed.content)
            for item in parse_instructions(text_output):
                instructions.append(
                    Instruction(
                        payload={
                            "context": transformed.content,
                            "instruction": item,
                        },
                        skill=self._skill,
                        category=agent.role,
                    )
                )
        progress.log(
            f"  seed_instruction: parsed {len(instructions)} instruction(s)"
        )
        return instructions
