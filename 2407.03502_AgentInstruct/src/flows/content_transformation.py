"""Generic Content Transformation Flow (§2 / Alg-2).

Realizes the second stage of the AgentInstruct pipeline (Figure 2 step 3,
§2 line 57): "Transform the seed with the aid of one or more content
transformation Agents (Content Transformation Flow)".

Per §2 lines 65-67 the flow "converts the raw seed into an intermediate
representation that simplifies the creation of instructions tailored to
specific objectives. It comprises of multiple agents …". The paper's sole
selection rule within such a flow is RANDOM pick: for Reading
Comprehension "Given a seed article, the flow will randomly pick one of
the Content Transformation Agents to assess the seed article and attempt
to generate the text passages" (§2.1 line 99); for Text Modification
"the seed instruction creation flow randomly picks one of the 18 agents"
(§2.2 line 183 — note: that sentence governs the Text-Mod SEED-INSTRUCTION
pick; the generic random-pick policy for a content-transformation registry
is nonetheless anchored to §2.1 line 99, the only content-transformation
selection rule the paper states).

This flow is **substrate-agnostic**: it consumes only ``Agent.run(
user_message)->str`` and the ``Seed`` / ``TransformedSeed`` records. It
never touches the LLM substrate directly.

Paper-silent implementation choice
----------------------------------
The paper does not name a concrete RNG or seed value for the random pick
(§2.1 line 99 / §2.2 line 183 just say "randomly pick"); a plain
``random.Random()`` (optionally injectable for determinism in tests) is
used. No seeding API is invoked.
"""

import random

from src import progress
from src.agent import Agent
from src.types import Seed, TransformedSeed


class ContentTransformationFlow:
    """Randomly pick one content-transformation agent and run it over a seed.

    Implements §2 / Alg-2. The flow holds the skill's registry of
    content-transformation agents; on each ``run`` it picks one at random
    (§2.1 line 99) and invokes ``agent.run(seed.text)``, wrapping the
    agent's textual output in a :class:`~src.types.TransformedSeed` handed
    to the Seed Instruction Generation Flow (§2 line 59).

    Args:
        agents: The skill's content-transformation agent registry. May be
            empty (see boundary condition below).
        rng: Optional :class:`random.Random` for the random pick
            (paper-silent — injected for deterministic tests; default is a
            fresh ``random.Random()``).
    """

    def __init__(
        self,
        agents: list[Agent],
        rng: random.Random | None = None,
    ) -> None:
        self._agents = list(agents)
        # Paper-silent: a plain random.Random(); no seeding API invoked.
        self._rng = rng if rng is not None else random.Random()

    def run(self, seed: Seed) -> TransformedSeed:
        """Transform ``seed`` into a :class:`TransformedSeed`.

        Steps (§2 / Alg-2):
          1. If the agent registry is empty, return an identity
             :class:`TransformedSeed` (no-op / pass-through). This
             empty-registry no-op is NOT the paper's RC "Identity Agent"
             (Appendix A.1 line 680) — the Identity Agent is a *populated*
             echo agent wired into the RC registry (Alg-6); the two must
             not be conflated (§2/Alg-2 boundary condition).
          2. Otherwise ``agent = rng.choice(agents)`` (§2.1 line 99).
          3. ``transformed = agent.run(user_message=seed.text)`` — the
             agent "assess[es] the seed article and attempt[s] to generate
             the text passages" (§2.1 line 99).
          4. Return ``TransformedSeed(raw=seed, content=transformed,
             source_agent=agent.role)``.
        """
        if not self._agents:
            # Empty-registry no-op (§2/Alg-2 boundary condition). NOT the
            # RC "Identity Agent" (A.1 line 680).
            return TransformedSeed(
                raw=seed,
                content=seed.text,
                source_agent="<none>",
            )

        agent = self._rng.choice(self._agents)
        progress.log(f"  content_transformation: picked {agent.role!r}")
        transformed = agent.run(user_message=seed.text)
        return TransformedSeed(
            raw=seed,
            content=transformed,
            source_agent=agent.role,
        )
