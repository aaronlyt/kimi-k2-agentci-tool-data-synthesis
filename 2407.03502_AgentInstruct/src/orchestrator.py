"""End-to-end AgentInstruct orchestration loop and the 17-skill registry.

This module realizes two §2 algorithms:

* **§2 / Alg-5 — End-to-end Orchestration Loop.** The verbatim 6-line loop in
  Figure 2 (§2 lines 51-63) is transcribed as the body of
  :meth:`AgentInstructOrchestrator.run`: assemble the seed collection
  (§2 line 53), iterate each seed through the three flows in sequence
  (Content Transformation → Seed Instruction → Refinement, §2 lines 57-61),
  apply the (pluggable) verification filter (§1 lines 31-32), and accumulate
  the survivors into the synthetic dataset (§2 line 63).
* **§2 / Alg-14 — 17-Skill Framework.** :class:`SkillRegistry` exposes the 17
  skill names from Table 1 (§2 line 87) as :attr:`SkillRegistry.SKILL_NAMES`
  and maps ``skill_name -> SkillFlows``. The 3 fully-specified skills
  (Reading Comprehension, Text Modification, Tool Use — §2 lines 80-85) are
  concretely wired by :func:`build_default_registry`; the other 14 are
  ``[UNRESOLVED]`` per Alg-14 (Table 1 gives only one-line descriptions) and
  are left for the user to register.

The orchestrator is **substrate-agnostic and flow-agnostic**: it imports no
flow class (``ContentTransformationFlow`` / ``SeedInstructionFlow`` /
``RefinementFlow`` and the Tool-Use variants live in :mod:`src.flows.*` and
:mod:`src.skills.tool_use`) and instead drives the three bundled flows of a
:class:`~src.types.SkillFlows` via their duck-typed ``.run()`` methods. Each
``SkillFlows`` bundle is *internally* type-consistent at the two hand-off
points the loop exercises:

  * RC / Text-Modification :: ``content_transformation.run(seed)`` returns a
    ``TransformedSeed`` and ``seed_instruction.run(transformed)`` consumes a
    ``TransformedSeed`` → ``list[Instruction]``.
  * Tool-Use :: ``content_transformation.run(seed)`` returns a
    ``list[ApiSpec]`` (§2.3 lines 217-298) and
    ``seed_instruction.run(api_list)`` consumes a ``list[ApiSpec]``
    (§2.3 line 300) → ``list[Instruction]``.

Because each bundle only needs to be internally consistent at its own
hand-off, passing ``transformed`` straight through ``seed_instruction.run`` is
correct for every skill — the orchestrator does not branch on skill type.
``refinement.run(instructions) -> list[Instruction]`` is identical across all
three skills.
"""

from typing import Callable, Iterable

from src import progress
from src.types import Instruction, Seed, SkillFlows
from src.skills.reading_comprehension import build_rc_skill
from src.skills.text_modification import build_textmod_skill
from src.skills.tool_use import build_tooluse_skill


class SkillRegistry:
    """Registry of the 17 AgentInstruct skills (§2 / Alg-14).

    Holds the verbatim 17-skill list from Table 1 (§2 line 87) as
    :attr:`SKILL_NAMES` and maps each registered skill name to its
    :class:`~src.types.SkillFlows` bundle. The 3 case-study skills
    (Reading Comprehension, Text Modification, Tool Use — §2 lines 80-85)
    are wired concretely by :func:`build_default_registry`; the remaining 14
    skills are ``[UNRESOLVED]`` per Alg-14 (Table 1 gives only one-line
    descriptions; the skill-specific transformation agents, taxonomy, and
    refinement pairs are not detailed in the paper) and are left for the user
    to register via :meth:`register`.
    """

    # The 17 skills, transcribed verbatim from Table 1 (§2 line 87). The order
    # follows the table's row order (Reading Comprehension ... Conversation).
    SKILL_NAMES = (
        "Reading Comprehension",
        "Open Domain Question Answering",
        "Text Modification",
        "Web Agent",
        "Brain Teaser",
        "Analytical Reasoning",
        "Multiple Choice Questions",
        "Data To Text",
        "Fermi",
        "Coding",
        "Text Extraction",
        "Text Classification",
        "Retrieval Augmented Generation",
        "Tool Use",
        "Creative Content Generation",
        "Few Shot Reasoning",
        "Conversation",
    )

    def __init__(self) -> None:
        self._flows: dict[str, SkillFlows] = {}

    def register(self, name: str, flows: SkillFlows) -> None:
        """Register a skill's :class:`~src.types.SkillFlows` under ``name``.

        Per §2 / Alg-14 the registry is the user-facing extension point for
        the 14 under-specified skills; registering a name more than once
        replaces the previous bundle.
        """
        self._flows[name] = flows

    def get(self, name: str) -> SkillFlows:
        """Return the :class:`~src.types.SkillFlows` registered under ``name``.

        Raises:
            KeyError: if ``name`` is not registered (the 14 under-specified
                skills are ``[UNRESOLVED]`` per Alg-14 and start unregistered).
        """
        try:
            return self._flows[name]
        except KeyError:
            raise KeyError(
                f"No SkillFlows registered for skill {name!r}. "
                f"Register it via SkillRegistry.register({name!r}, flows). "
                f"Known skills (Table 1, §2 line 87): {list(self.SKILL_NAMES)}."
            )


class AgentInstructOrchestrator:
    """The Figure-2 end-to-end orchestration loop (§2 / Alg-5).

    Drives one :class:`~src.types.SkillFlows` bundle over every seed: for each
    seed, runs the Content Transformation Flow (§2 line 57 → Alg-2), the Seed
    Instruction Flow (§2 line 59 → Alg-3), and the Refinement Flow
    (§2 line 61 → Alg-4) in sequence, optionally filters the refined
    instructions (§1 lines 31-32), and accumulates the survivors.

    Args:
        skill_flows: The skill's three bundled flows. The orchestrator is
            flow-agnostic: it calls ``.run()`` on each bundled flow and relies
            on each bundle being internally type-consistent at the two
            hand-off points (see the module docstring).
        verification_filter: Optional predicate over a single
            :class:`~src.types.Instruction`. ``[UNRESOLVED]`` per Alg-5: §1
            lines 31-32 mention "verification and data filtering" but give no
            filter specification (no thresholds, predicates, or model-judge
            prompt). Implemented as a pluggable predicate hook with a no-op
            default of ``None`` = keep all refined instructions (§1 lines
            31-32). When provided, only refined instructions for which the
            predicate returns ``True`` are accumulated.
    """

    def __init__(
        self,
        skill_flows: SkillFlows,
        verification_filter: Callable[[Instruction], bool] | None = None,
    ) -> None:
        self.skill_flows = skill_flows
        self.verification_filter = verification_filter

    def run(self, seeds: Iterable[Seed]) -> list[Instruction]:
        """Execute the Figure-2 loop over ``seeds`` (§2 lines 51-63).

        The loop body transcribes Figure 2 verbatim:

        1. Assemble a collection of raw seeds (§2 line 53) — received as
           ``seeds``.
        2. For each seed in the collection (§2 line 55):
           a. Transform the seed via the Content Transformation Flow
              (§2 line 57 → Alg-2 / Alg-6 / Alg-11).
           b. Route the transformed seed through the Seed Instruction Flow
              (§2 line 59 → Alg-3 / Alg-7 / Alg-9 / Alg-12).
           c. Refine via the Refinement Flow (§2 line 61 → Alg-4 / Alg-8 /
              Alg-10 / Alg-13).
           d. Apply the verification filter if provided (§1 lines 31-32).
           e. Accumulate survivors into the dataset.
        3. Return the accumulated dataset (§2 line 63 — end for).

        Boundary: a seed whose pipeline yields an empty list contributes
        nothing (the inner flows already handle empty outputs). The loop is
        autonomous (§1 line 31) — no per-seed human gate.
        """
        dataset: list[Instruction] = []
        seed_list = list(seeds)
        total = len(seed_list)
        progress.log(f"[orchestrator] {total} seed(s), skill flows ready")
        # Figure 2 step 2 (§2 line 55): for each seed in the collection do
        for idx, seed in enumerate(seed_list, 1):
            progress.log(f"[seed {idx}/{total}] begin")
            # Figure 2 step 3 (§2 line 57 → Alg-2): Content Transformation
            # Flow. Duck-typed: returns a TransformedSeed (RC / Text-Mod) or a
            # list[ApiSpec] (Tool-Use); each SkillFlows bundle is internally
            # type-consistent with its own seed_instruction flow.
            transformed = self.skill_flows.content_transformation.run(seed)
            # Figure 2 step 4 (§2 line 59 → Alg-3): Seed Instruction Flow.
            # Consumes whatever the Content Transformation Flow emitted.
            instructions = self.skill_flows.seed_instruction.run(transformed)
            # Figure 2 step 5 (§2 line 61 → Alg-4): Refinement Flow.
            refined = self.skill_flows.refinement.run(instructions)
            # §1 lines 31-32: "flows for verification and data filtering".
            # The filter spec is [UNRESOLVED] per Alg-5 → pluggable predicate,
            # no-op default of None = keep all.
            if self.verification_filter is None:
                dataset.extend(refined)
            else:
                dataset.extend(
                    item for item in refined if self.verification_filter(item)
                )
            progress.log(
                f"[seed {idx}/{total}] done: +{len(refined)} refined "
                f"({len(dataset)} accumulated)"
            )
        # Figure 2 step 6 (§2 line 63): end for — return the accumulated list.
        return dataset


def build_default_registry(
    model,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    search_api_tool=None,
    strategy: str = "retrieval",
    max_turns: int | None = None,
) -> SkillRegistry:
    """Build a :class:`SkillRegistry` with the 3 case-study skills wired.

    Realizes the Alg-14 "3 wired + 14 extensible" structure: builds the 3
    fully-specified skills (Reading Comprehension, Text Modification, Tool
    Use — §2 lines 80-85) via their ``build_*_skill`` builders and registers
    each under its Table-1 name (§2 line 87). The other 14 skills are left
    unregistered — the user supplies them via
    :meth:`SkillRegistry.register` per Alg-14.

    Args:
        model: The teacher LLM (GPT-4 per §1 line 27); a string model id or
            :class:`src.llm_client.Backend` (a shared Chat-Completions client),
            threaded into every agent in the three skills.
        api_key: Optional provider API key.
        base_url: Optional OpenAI-compatible provider base URL.
        search_api_tool: Optional :class:`src.llm_client.ToolDef` search callable
            for the Tool-Use Content Transformation Flow strategy 1
            (§2.3 line 193; injected into :func:`build_tooluse_skill`).
        strategy: Tool-Use API-expansion strategy — ``"retrieval"`` (strategy
            1, §2.3 line 193) or ``"hypothesize"`` (strategy 2); passed
            through to :func:`build_tooluse_skill`.
        max_turns: Optional per-conversation turn cap for the Tool-Use flows
            (paper-silent; defaults to the skill's ``_DEFAULT_MAX_TURNS = 10``
            when ``None``). Each Tool-Use conversation costs ~2 calls/turn, so
            this is the cheapest Tool-Use cost lever. Only forwarded when not
            ``None``; RC / Text Modification are unaffected.

    Returns:
        A :class:`SkillRegistry` with "Reading Comprehension",
        "Text Modification", and "Tool Use" registered.
    """
    registry = SkillRegistry()
    # §2 lines 80-85: the 3 detailed case-study skills, each registered under
    # its Table-1 name (§2 line 87).
    registry.register("Reading Comprehension", build_rc_skill(model, api_key=api_key, base_url=base_url))
    registry.register("Text Modification", build_textmod_skill(model, api_key=api_key, base_url=base_url))
    # max_turns forwarded only when set, so build_tooluse_skill keeps its own
    # _DEFAULT_MAX_TURNS (=10) when the caller leaves it at None.
    tooluse_kwargs: dict = {
        "api_key": api_key,
        "base_url": base_url,
        "search_api_tool": search_api_tool,
        "strategy": strategy,
    }
    if max_turns is not None:
        tooluse_kwargs["max_turns"] = max_turns
    registry.register("Tool Use", build_tooluse_skill(model, **tooluse_kwargs))
    return registry
