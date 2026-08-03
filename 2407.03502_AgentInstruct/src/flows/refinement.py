"""Generic Instruction Refinement Flow with Suggester-Editor agents
(§2 / Alg-4).

Realizes the fourth stage of the AgentInstruct pipeline (Figure 2 step 5,
§2 line 61): "Utilize another group of Refinement Agents to iteratively
refine the complexity and quality of the seed instructions (Refinement
Flow)".

Per §2 line 74 the flow "takes as input the instructions from the Seed
Instruction Flow and iteratively enhances their complexity and quality.
Towards this we use the concept of Suggester-Editor Agents[19]. Suggester
agents initially propose various approaches to increase the intricacy of
the initial instructions (making them more complex, unsolvable, or
tricky), after which the Editor agents modify the instructions in
accordance with these suggestions."

For Reading Comprehension, §2.1 line 147 specifies: "The refinement flow
contains multiple suggester-editor agents that will go through each of the
(passage, question) pairs and create more such pairs …"; §2.1 lines
149-151 give a Suggester/Editor example where the Suggester emits a
numbered "Suggestion 1 / 2 / 3" list and the Editor emits a corresponding
"Modification 3" (a revised multiple-choice question) per suggestion.

For Text Modification, §2.2 line 185 specifies: "The refinement flow
consists of only one Suggester-Editor pair. The Suggester-Editor duo
increase the complexity of the generated instructions while taking as
input the text and the task modification instruction as input."; §2.2
lines 185-187 give a "Suggestion 1/2/3" → "Instruction 1/2/3" example.

This flow is **substrate-agnostic**: it consumes only ``Agent.run(
user_message)->str`` and the :class:`~src.types.Instruction` records. It
never touches the LLM substrate directly.

Paper-silent implementation choices
-----------------------------------
1. **Suggestion parsing.** The paper demonstrates the Suggester's output
   by example only (§2.1 lines 149-151: "Suggestion 1 …"; §2.2 lines
   185-187: "Suggestion 1: …"). The exact output format is paper-silent.
   :func:`parse_suggestions` reuses the same list-marker / blank-line
   strategy documented in :mod:`src.flows.seed_instruction` (a separate
   copy is kept here so this module stays self-contained and the
   Refinement dependency surface is just ``Agent`` + ``Instruction``).
2. **Prompt rendering.** The paper shows the Suggester/Editor receiving
   the (passage, question) pair and a suggestion *by example only* (§2.1
   lines 149-151, §2.2 lines 185-187); the exact prompt format is
   paper-silent. :func:`_render_instruction` and
   :func:`_render_instruction_with_suggestion` format the instruction
   payload + suggestion into a clear prompt string; they do not invent
   paper content.
3. **Refined-instruction payload.** Each refined variant carries
   ``{"context": <original context>, "instruction": <edited text>,
   "refined_from": <original Instruction>}``. The ``refined_from`` key is
   paper-silent (a faithful provenance link — the paper describes the
   refined pairs as "more such pairs" §2.1 line 147 without naming a
   provenance field).
4. **Refinement breadth (cost-control caps).** The paper has the Suggester
   propose "various approaches" (§2 line 74) and the flow go "through each
   of the (passage, question) pairs" (§2.1 line 147) — i.e. refine *every*
   instruction and turn *every* parsed suggestion into a refined variant.
   The faithful default does exactly that. Because that is
   O(instructions × pairs × suggestions) teacher-LLM calls,
   ``max_instructions`` and ``max_suggestions`` let a caller bound the cost;
   both default to ``None`` (no cap). (A prior revision hard-coded
   ``instructions[:3]`` / ``suggestions[:1]`` here *silently* — that is now
   an explicit, documented, injectable choice rather than a hidden deviation
   from the paper.)
"""

import re
from dataclasses import dataclass

from src import progress
from src.agent import Agent
from src.types import Instruction

# Regex matching common list-item markers a Suggester agent might emit:
#   "1.", "1)", "(1)", "- ", "* ", "• ", "Suggestion 1:", "Modification 2:", etc.
_LIST_ITEM_RE = re.compile(
    r"""(?mx)
    ^[ \t]*
    (?:
        \d+[.)]                         # 1.   or   1)
      | \(\d+\)                         # (1)
      | [-*•]                           # - * •
      | (?:Suggestion|Modification|Instruction|Edit|Task|Item)\s+\d+[:.)]?\s*
    )
    [ \t]*
    """
)


def parse_suggestions(text: str) -> list[str]:
    """Parse a Suggester agent's free-text output into discrete suggestion
    strings.

    Paper-silent: the paper demonstrates the Suggester's output by example
    only (§2.1 lines 149-151, §2.2 lines 185-187); the exact format is not
    specified. Uses the same list-marker / blank-line strategy as
    :func:`src.flows.seed_instruction.parse_instructions`:

      * Split on :data:`_LIST_ITEM_RE` markers when at least one is
        present (handles "1.", "1)", "(1)", "- ", "* ", "• ", and labeled
        markers "Suggestion 1:", "Modification 2:", …).
      * Otherwise split on blank lines.

    Empty / whitespace-only items are discarded. Returns ``[]`` for empty
    or unparseable input — when zero suggestions are parsed the Editor is
    skipped for that instruction (§2/Alg-4 boundary condition).
    """
    if not text or not text.strip():
        return []

    marker_positions = [m.start() for m in _LIST_ITEM_RE.finditer(text)]
    items: list[str]
    if marker_positions:
        chunks: list[str] = []
        for idx, start in enumerate(marker_positions):
            end = (
                marker_positions[idx + 1]
                if idx + 1 < len(marker_positions)
                else len(text)
            )
            chunk = text[start:end]
            chunk = _LIST_ITEM_RE.sub("", chunk, count=1)
            chunks.append(chunk)
        items = chunks
    else:
        items = re.split(r"(?:\r?\n){2,}", text)

    cleaned = [it.strip() for it in items]
    return [it for it in cleaned if it]


def _render_instruction(instruction: Instruction) -> str:
    """Render an :class:`Instruction` into the Suggester's prompt string.

    Paper-silent: the paper shows the Suggester receiving the (passage,
    question) pair / (text, modification-instruction) pair *by example
    only* (§2.1 lines 149-151, §2.2 lines 185-187); the exact prompt
    format is not specified. This renderer formats the payload's
    ``context`` and ``instruction`` fields (the uniform payload shape
    emitted by :class:`src.flows.seed_instruction.SeedInstructionFlow`)
    into a clear, skill-agnostic prompt. It does not invent paper content.
    """
    payload = instruction.payload
    context = payload.get("context", "")
    body = payload.get("instruction", "")
    return (
        "Context:\n"
        f"{context}\n\n"
        "Instruction:\n"
        f"{body}\n\n"
        "Propose various approaches to increase the intricacy of the "
        "instruction (making it more complex, unsolvable, or tricky)."
    )


def _render_instruction_with_suggestion(
    instruction: Instruction, suggestion: str
) -> str:
    """Render an :class:`Instruction` + a suggestion into the Editor's
    prompt string.

    Paper-silent: the paper shows the Editor receiving the (passage,
    question) pair and a suggestion *by example only* (§2.1 lines 149-151,
    §2.2 lines 185-187); the exact prompt format is not specified. This
    renderer formats the payload's ``context`` and ``instruction`` fields
    plus the suggestion into a clear, skill-agnostic prompt directing the
    Editor to "modify the instructions in accordance with these
    suggestions" (§2 line 74). It does not invent paper content.
    """
    payload = instruction.payload
    context = payload.get("context", "")
    body = payload.get("instruction", "")
    return (
        "Context:\n"
        f"{context}\n\n"
        "Current instruction:\n"
        f"{body}\n\n"
        "Suggestion:\n"
        f"{suggestion}\n\n"
        "Modify the instruction in accordance with the suggestion. "
        "Return only the modified instruction."
    )


def _default_refined_payload(instruction: Instruction, edited_text: str) -> dict:
    """Default refined-instruction payload builder (RC / Text-Mod shape).

    Produces ``{"context": <original context>, "instruction": <edited text>,
    "refined_from": <original Instruction>}`` (the uniform payload emitted by
    :class:`src.flows.seed_instruction.SeedInstructionFlow`; the ``refined_from``
    provenance key is paper-silent). Skills whose payloads differ (e.g. Tool Use,
    which carries ``{system_message, user_turn, conversation, ...}``) inject their
    own builder via :class:`RefinementFlow`'s ``build_refined_payload`` hook.
    """
    return {
        "context": instruction.payload.get("context", ""),
        "instruction": edited_text,
        "refined_from": instruction,
    }


@dataclass
class SuggesterEditorPair:
    """A Suggester agent paired with its Editor agent (§2 line 74).

    The Suggester "propose[s] various approaches to increase the
    intricacy" (§2 line 74) and the Editor "modify the instructions in
    accordance with these suggestions" (§2 line 74). The number of pairs
    is skill-specific (multiple for RC — §2.1 line 147; exactly one for
    Text-Mod — §2.2 line 185); the generic flow simply iterates a list.

    Attributes:
        suggester: The Suggester :class:`~src.agent.Agent`.
        editor: The Editor :class:`~src.agent.Agent`.
    """

    suggester: Agent
    editor: Agent


class RefinementFlow:
    """Iteratively refine instructions via Suggester-Editor pairs.

    Implements §2 / Alg-4. The flow holds the skill's list of
    :class:`SuggesterEditorPair` objects; on each ``run`` it iterates
    every instruction over every pair (§2.1 line 147: "go through each of
    the (passage, question) pairs"), letting each Suggester propose
    intricacy-increasing approaches (§2 line 74) and each Editor rewrite
    the instruction per suggestion (§2 line 74). The output is the union
    of the original instructions and all refined variants (§2 line 74:
    "iteratively enhances").

    Args:
        pairs: The skill's Suggester-Editor pairs (multiple for RC,
            exactly one for Text-Mod). May be empty (see boundary
            condition below).
        render_suggester: ``(Instruction) -> str`` rendering the Suggester's
            prompt. Defaults to :func:`_render_instruction` (RC / Text-Mod
            ``{context, instruction}`` shape). Tool Use injects its own renderer
            that formats ``{user_turn, conversation}`` (§2.3 line 320).
        render_editor: ``(Instruction, suggestion) -> str`` rendering the
            Editor's prompt. Defaults to
            :func:`_render_instruction_with_suggestion`.
        build_refined_payload: ``(Instruction, edited_text) -> dict`` building
            the refined variant's payload. Defaults to
            :func:`_default_refined_payload`. Tool Use injects its own builder,
            which regenerates the conversation for the edited task.
        max_instructions: Paper-silent cost-control cap on how many of the
            incoming instructions are refined. Default ``None`` = refine ALL
            (per §2 line 74 "various approaches" and §2.1 line 147 "go through
            each of the ... pairs"). Pass an int to bound teacher-LLM cost.
        max_suggestions: Paper-silent cost-control cap on how many parsed
            suggestions per Suggester call are turned into refined variants.
            Default ``None`` = use ALL parsed suggestions. Pass an int to bound
            cost.
    """

    def __init__(
        self,
        pairs: list[SuggesterEditorPair],
        *,
        render_suggester=None,
        render_editor=None,
        build_refined_payload=None,
        max_instructions: int | None = None,
        max_suggestions: int | None = None,
    ) -> None:
        self._pairs = list(pairs)
        self._render_suggester = render_suggester or _render_instruction
        self._render_editor = render_editor or _render_instruction_with_suggestion
        self._build_refined_payload = (
            build_refined_payload or _default_refined_payload
        )
        # Paper-silent cost-control caps (default = refine ALL, per §2 line 74 /
        # §2.1 line 147). Negative/zero → no selection / no suggestions.
        self._max_instructions = (
            None if max_instructions is None else max(0, int(max_instructions))
        )
        self._max_suggestions = (
            None if max_suggestions is None else max(0, int(max_suggestions))
        )

    def run(self, instructions: list[Instruction]) -> list[Instruction]:
        """Refine ``instructions`` and return originals + refined variants.

        Steps (§2 / Alg-4):
          1. If ``pairs`` is empty, return ``instructions`` unchanged
             (no refinement — §2/Alg-4 boundary condition).
          2. For each ``instruction`` (optionally capped to the first
             ``max_instructions``; default = all — §2.1 line 147: "go through
             each of the (passage, question) pairs"):
             a. For each ``pair``:
                i. **Suggester**: ``suggestions_text =
                   pair.suggester.run(_render_instruction(instruction))``
                   (§2 line 74: "propose various approaches to increase
                   the intricacy").
                ii. Parse ``suggestions_text`` into discrete suggestion
                   strings. If zero suggestions parsed, skip the Editor
                   for this instruction (§2/Alg-4 boundary condition).
                iii. **Editor**: for each suggestion (optionally capped to
                     the first ``max_suggestions``; default = all), ``edited =
                     pair.editor.run(_render_instruction_with_suggestion(
                     instruction, suggestion))`` (§2 line 74: "modify the
                     instructions in accordance with these suggestions").
                     Build a new :class:`~src.types.Instruction` (same
                     ``skill``/``category``; payload
                     ``{"context": instruction.payload["context"],
                     "instruction": edited, "refined_from": instruction}``
                     — paper-silent provenance key) and collect it.
          3. Return the union of the original instructions and all
             refined variants.
        """
        if not self._pairs:
            return list(instructions)

        ni = len(instructions)
        npairs = len(self._pairs)
        # Paper-silent cost-control caps (default = refine ALL instructions and
        # use ALL suggestions, per §2 line 74 / §2.1 line 147); pass ints to
        # bound teacher-LLM cost. See "Paper-silent implementation choices" #4.
        if self._max_instructions is None:
            selected = instructions
        else:
            selected = instructions[: self._max_instructions]
        nsel = len(selected)
        progress.log(
            f"  refinement: {nsel}/{ni} instruction(s) × {npairs} pair(s)"
            + (
                ""
                if self._max_instructions is None
                else f" (instruction cap = {self._max_instructions})"
            )
        )
        refined: list[Instruction] = []
        for ki, instruction in enumerate(selected, 1):
            for kp, pair in enumerate(self._pairs, 1):
                suggestions_text = pair.suggester.run(
                    user_message=self._render_suggester(instruction)
                )
                suggestions = parse_suggestions(suggestions_text)
                if not suggestions:
                    progress.log(
                        f"    [inst {ki}/{ni} pair {kp}/{npairs}] suggest → 0 "
                        f"suggestion(s); skip edit"
                    )
                    continue
                n_parsed = len(suggestions)
                if self._max_suggestions is not None:
                    suggestions = suggestions[: self._max_suggestions]
                progress.log(
                    f"    [inst {ki}/{ni} pair {kp}/{npairs}] suggest → "
                    f"{n_parsed} suggestion(s); editing {len(suggestions)}"
                )
                for suggestion in suggestions:
                    edited = pair.editor.run(
                        user_message=self._render_editor(instruction, suggestion)
                    )
                    refined.append(
                        Instruction(
                            payload=self._build_refined_payload(instruction, edited),
                            skill=instruction.skill,
                            category=instruction.category,
                        )
                    )
        progress.log(
            f"  refinement: {len(refined)} refined variant(s) from "
            f"{nsel} of {ni} original(s)"
        )
        return list(instructions) + refined
