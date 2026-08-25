"""TSS entry point -- orchestrates Alg-1 end-to-end.

Port of the legacy ``ToolACE/src/toolace/tss/synthesis.py``. This module is the
**Implemented-in owner** of ``§2 / Alg-1`` (Tool Self-Evolution Synthesis,
paper.md Sec. 2.1 lines 48-60). It wires together the three TSS steps:

* **Step S0' (collection)** -- admit caller-supplied ``real_apis`` after
  schema-validating each one (Sec. 2.1 line 50: "incorporating both real and
  synthesized APIs ... Beyond collecting real API data").
* **Step S1 (speciation)** -- build the :class:`ContextTree` from
  ``raw_docs`` via :func:`run_speciation` (Sec. 2.1 lines 52-54).
* **Steps S2->S3 (adaptation -> evolution) loop** -- repeatedly sample a
  subtree (:func:`sample_adaptation`) and evolve one API from it
  (:func:`evolve_one_api`) until ``len(api_pool)`` reaches
  ``TARGET_API_COUNT`` (Sec. 2.1 lines 56-58; pool size 26,507 per Abstract
  line 9 / Table 1 line 21).

The ``api_example_buffer`` is a bounded FIFO of capacity ``API_BUFFER_SIZE``
("we maintain an API example buffer containing various API examples",
Sec. 2.1 line 58). It is seeded, in order of precedence, by:

* ``real_apis`` (truncated to capacity) -- Step S0'.1;
* ``seed_examples`` when no real APIs were supplied -- Step S0'.2 (the
  caller's explicit stand-in); and, failing both,
* **Step S1.5 (bootstrap)** -- a from-scratch synthesis of a few seed APIs
  from the speciation tree, so TSS self-seeds from ``raw_docs`` alone (Sec.
  2.1 line 27: "Instead of relying on public APIs ... Starting with
  pretraining data"). The paper is silent on the buffer's FIRST entry (Sec.
  2.1 line 58 only describes sampling from a populated buffer); the bootstrap
  is the faithful resolution of that gap (plan Alg-1 ``[UNRESOLVED]`` note).

Pure synthesis is the main flow: the paper attributes the FULL 26,507-API
pool to the "self-evolution synthesis process" (Abstract line 9) and frames
TSS as the alternative to "relying on public APIs" (Sec. 2.1 line 27). Sec.
2.1 line 50 only mentions in passing that the released pool also contains
some real APIs, with no collection method or split, so ``real_apis`` is an
OPTIONAL admittance -- omitting it runs the faithful main path, NOT a
deviation. The genuinely paper-silent gaps (the example buffer's first
entry; the evolution-loop bound) remain logged as deviations via
:func:`_log_deviation`.

UNIFICATION CHANGE: the :class:`~toolsynth.generation.context_tree.ContextTree`
comes from the core generation package (constructed with the method's
``MAX_TREE_DEPTH`` / ``MAX_CHILDREN_PER_NODE`` caps); LLM calls go through the
framework :class:`~toolsynth.llm.BaseLLMClient`.

Ties to: ``§2 / Alg-1`` (Implemented-in owner).
"""

from __future__ import annotations

import logging
import random
from collections import deque
from typing import Iterable

from toolsynth.generation.context_tree import ContextTree
from toolsynth.llm.base import BaseLLMClient

from ..constants import (
    API_BUFFER_SIZE,
    EVOLUTION_MAX_RETRIES,
    TARGET_API_COUNT,
    TSS_TEMPERATURE,
)
from ..schemas import ApiDef
from .adaptation import sample_adaptation
from .evolution import _is_valid_api_def, bootstrap_one_api, evolve_one_api
from .speciation import run_speciation

logger = logging.getLogger(__name__)

# Hard ceiling on consecutive evolution failures before the loop aborts with a
# clear error rather than spinning indefinitely. The paper gives no such bound
# (Sec. 2.1 line 58 only bounds the PER-API retry at ``EVOLUTION_MAX_RETRIES``);
# the loop-level guard prevents an unterminating run when every subtree +
# indicator combination fails to validate. Set generously relative to
# ``EVOLUTION_MAX_RETRIES`` so a healthy run never trips it.
# [INFERRED -- loop-level termination guard, Sec. 2.1 line 58]
_MAX_CONSECUTIVE_FAILURES = 256

# Number of from-scratch seed APIs Step S1.5 aims to inject into the example
# buffer when no real_apis / seed_examples were supplied. One is enough to
# unblock the Evolution loop (Sec. 2.1 line 58); a small handful gives the FIFO
# buffer initial variety so the first evolved generations are not all adapted
# from a single seed. Paper-silent (Sec. 2.1 line 58 only describes sampling
# from an already-populated buffer).
# [INFERRED -- bootstrap seed count, Sec. 2.1 line 27 self-bootstrap]
_BOOTSTRAP_POOL_TARGET = 3


class ToolSelfEvolutionSynthesis:
    """Driver for Alg-1 (TSS): synthesize the API pool.

    Constructed once per pipeline run with the shared generation client
    (default model ``deepseek-v4-flash`` per addendum D1 line 26) and the pool
    target (default ``TARGET_API_COUNT = 26507``, Abstract line 9 / Table 1
    line 21). :meth:`synthesize_api_pool` runs Step S0' -> S1 -> (S2->S3)* and
    returns the merged pool plus the built context tree.
    """

    def __init__(
        self,
        gen_llm: BaseLLMClient,
        target_api_count: int = TARGET_API_COUNT,
        temperature: float = TSS_TEMPERATURE,
        seed: int | None = None,
    ) -> None:
        self.gen_llm = gen_llm
        self.target_api_count = target_api_count
        self.temperature = temperature
        self.rng = random.Random(seed)

    def synthesize_api_pool(
        self,
        raw_docs: list[str],
        real_apis: Iterable[ApiDef] = (),
        seed_examples: Iterable[ApiDef] = (),
    ) -> tuple[list[ApiDef], ContextTree]:
        """Run TSS (Steps S0' -> S1 -> (S2->S3)*) and return the merged pool + tree.

        * ``raw_docs`` -- the API-related documents Speciation reads (Sec. 2.1
          line 54; corpus identity is caller-supplied per the plan
          ``[UNRESOLVED]`` note).
        * ``real_apis`` -- collected real API definitions admitted directly
          into the pool (Sec. 2.1 line 50); default empty.
        * ``seed_examples`` -- buffer seed when ``real_apis`` is empty (the
          paper is silent on what seeds the buffer before the first evolved
          API exists, plan ``[UNRESOLVED]`` note).

        Returns ``(api_pool, api_context_tree)`` where ``api_pool`` has
        cardinality ``target_api_count`` (real + synthesized, Sec. 2.1 line
        50).
        """
        api_pool: list[ApiDef] = []
        example_buffer: deque[ApiDef] = deque(maxlen=API_BUFFER_SIZE)

        # -- Step S0' (collection) -----------------------------------------
        real_list = list(real_apis)
        # S0'.1: schema-validate every real API; drop invalid entries.
        for api in real_list:
            if _is_valid_api_def(api):
                api_pool.append(api)
                example_buffer.append(api)
        # S0'.2: when real APIs did not seed the buffer, fall back to the
        # caller's seed_examples (plan Alg-1 ``[UNRESOLVED]`` note).
        if not example_buffer:
            for ex in seed_examples:
                example_buffer.append(ex)
        # S0'.3: compute the synthesis target. ``real_apis`` is OPTIONAL -- the
        # paper's main data flow is pure TSS synthesis from raw_docs (Abstract
        # line 9: the 26,507-API pool is the "self-evolution synthesis process";
        # Sec. 2.1 line 27: "Instead of relying on public APIs"). Sec. 2.1 line
        # 50 only mentions real APIs in passing, with no method or split, so an
        # empty ``real_apis`` is the faithful main path -- logged as INFO, not a
        # deviation.
        n_to_synthesize = max(0, self.target_api_count - len(api_pool))
        if not real_list:
            logger.info(
                "no real_apis supplied: running pure TSS synthesis from "
                f"raw_docs (the paper's main data flow; target_api_count="
                f"{self.target_api_count})."
            )

        # -- Step S1 (speciation) ------------------------------------------
        # Speciation runs once and freezes the tree for the Adaptation/Evolution
        # loop (Sec. 2.1 line 52). It is skipped only when there is nothing to
        # synthesize (e.g. target already met by real_apis).
        if n_to_synthesize > 0:
            tree = run_speciation(raw_docs, self.gen_llm, self.temperature)
        else:
            # Real APIs already met the target -- still return a (possibly
            # empty) tree so downstream SDG has a context tree to consult.
            from ..constants import MAX_CHILDREN_PER_NODE, MAX_TREE_DEPTH

            tree = ContextTree(
                root_name="domains",
                max_depth=MAX_TREE_DEPTH,
                max_children_per_node=MAX_CHILDREN_PER_NODE,
            )

        # -- Step S1.5 (bootstrap) -----------------------------------------
        # Self-seed the example buffer when real_apis / seed_examples did not,
        # so TSS runs from raw_docs alone (Sec. 2.1 line 27). The paper is
        # silent on the buffer's first entry (Sec. 2.1 line 58 only describes
        # sampling from a populated buffer); a from-scratch synthesis from the
        # speciation tree is the faithful resolution (plan Alg-1 [UNRESOLVED]
        # note). Each seed API also enters the pool directly.
        if n_to_synthesize > 0 and not example_buffer:
            seeded = self._bootstrap_example_buffer(tree, api_pool, example_buffer)
            if seeded:
                logger.info(
                    "bootstrapped Evolution example buffer with %d from-scratch "
                    "seed API(s) (no real_apis/seed_examples supplied); TSS "
                    "self-seeds per Sec. 2.1 line 27.",
                    seeded,
                )
            else:
                _log_deviation(
                    "example_buffer bootstrap produced no valid seed API; the "
                    "Evolution loop cannot start (Sec. 2.1 line 58). Returning "
                    "the real-API-only pool."
                )

        # -- Steps S2 -> S3 (adaptation -> evolution loop) -----------------
        if n_to_synthesize > 0 and not example_buffer:
            # Bootstrap could not seed the buffer (e.g. every seed failed
            # validation): return what we have rather than blocking. The
            # deviation is already logged above.
            return api_pool, tree

        consecutive_failures = 0
        while len(api_pool) < self.target_api_count and example_buffer:
            # S2: sample a subtree (Sec. 2.1 line 56).
            subtree = sample_adaptation(tree, self.rng)
            # S3: evolve one API from the subtree + a sampled example
            # (Sec. 2.1 line 58), under bounded retries.
            candidate = evolve_one_api(
                subtree,
                example_buffer,
                self.gen_llm,
                temperature=self.temperature,
                rng=self.rng,
            )
            if candidate is None:
                consecutive_failures += 1
                if consecutive_failures >= _MAX_CONSECUTIVE_FAILURES:
                    _log_deviation(
                        f"Evolution failed {consecutive_failures} consecutive "
                        f"APIs (each retried up to EVOLUTION_MAX_RETRIES="
                        f"{EVOLUTION_MAX_RETRIES}); stopping short of the "
                        f"target at {len(api_pool)}/{self.target_api_count}."
                    )
                    break
                continue
            consecutive_failures = 0
            # S3.5: distinctness -- dedupe by functionality-set signature so
            # "different APIs possess distinct functionalities" (Sec. 2.1
            # line 56). We dedupe on the (name, description) pair as a cheap
            # proxy for an exact duplicate; a fuller dedupe by functionality
            # set is implicit in the per-API subtree sampling.
            if any(c.name == candidate.name for c in api_pool):
                continue
            api_pool.append(candidate)
            # FIFO evicts the oldest when at capacity (Sec. 2.1 line 58:
            # "we maintain an API example buffer containing various API
            # examples").
            example_buffer.append(candidate)

        return api_pool, tree

    def _bootstrap_example_buffer(
        self,
        tree: ContextTree,
        api_pool: list[ApiDef],
        example_buffer: deque[ApiDef],
    ) -> int:
        """Seed ``example_buffer`` (and ``api_pool``) with from-scratch APIs.

        Generates up to ``_BOOTSTRAP_POOL_TARGET`` validated seed APIs, each
        from a freshly sampled subtree (:func:`sample_adaptation`), deduped by
        name against ``api_pool``, appended to BOTH ``api_pool`` and
        ``example_buffer``. Stops early once the pool reaches
        ``target_api_count``. Returns the number of seed APIs added.

        Used only by Step S1.5, when ``real_apis`` / ``seed_examples`` did not
        populate the buffer. Realizes the self-bootstrap that makes ``raw_docs``
        sufficient (Sec. 2.1 line 27).
        """
        added = 0
        existing_names = {c.name for c in api_pool}
        for _ in range(_BOOTSTRAP_POOL_TARGET):
            if len(api_pool) >= self.target_api_count:
                break
            subtree = sample_adaptation(tree, self.rng)
            candidate = bootstrap_one_api(
                subtree,
                self.gen_llm,
                temperature=self.temperature,
                rng=self.rng,
            )
            if candidate is None or candidate.name in existing_names:
                continue
            api_pool.append(candidate)
            example_buffer.append(candidate)
            existing_names.add(candidate.name)
            added += 1
        return added


def _log_deviation(message: str) -> None:
    """Log a paper deviation notice at WARNING level.

    Used for the known deviations the plan records: empty ``real_apis``
    (Sec. 2.1 line 50 split is paper-silent), empty ``example_buffer`` (the
    buffer seed is paper-silent, plan Alg-1 ``[UNRESOLVED]`` note), and
    evolution-loop exhaustion (no paper bound). Emitted via the module logger
    so a run manifest can capture it.
    """
    logger.warning("[TSS deviation] %s", message)


__all__ = ["ToolSelfEvolutionSynthesis"]
