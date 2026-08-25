"""Alg-4 -- Self-Guided Complication (dynamic user-agent instruction adjustment).

Verbatim port of the legacy ``ToolACE/src/toolace/sdg/complication.py`` (only
the constants import path changed). This module is the **Implemented-in
owner** of ``§2 / Alg-4`` (paper.md Sec. 2.2.3 line 106). It rewrites the
user-agent instruction based on the latest
:class:`~..schemas.ComplexityGuidance` from Alg-3:

* too simple  -> instruct the user agent to generate a MORE complex query
  (requires additional APIs OR diverges further from the API description);
* too complex -> instruct the user agent to produce a SIMPLER query;
* in range / unscorable -> ``hold`` (return the base instruction unchanged).

The rewritten instruction is fed back to Alg-2 Step A1 as the
``user_instruction`` override (Sec. 2.2.3 line 106: "The data generation
process is continually adapted to better match the model's performance
level"). Anti-oscillation damping halves the directive's magnitude when the
direction flips between ``more_complex`` and ``simpler`` across two
consecutive rounds.

Ties to: ``§2 / Alg-4`` (Implemented-in owner); consumes Alg-3's
``ComplexityGuidance``; its output is consumed by Alg-2's user agent.
"""

from __future__ import annotations

import logging

from ..constants import MAX_COMPLICATION_ROUNDS, ON_BUDGET_EXHAUSTED, OSCILLATION_DAMPING
from ..schemas import ComplexityGuidance

logger = logging.getLogger(__name__)


# Direction labels the adjuster tracks across rounds for oscillation damping.
_HOLD = "hold"
_MORE_COMPLEX = "more_complex"
_SIMPLER = "simpler"


class SelfGuidedComplication:
    """Alg-4 -- rewrite the user-agent instruction from the latest guidance.

    Parameters
    ----------
    base_user_instruction:
        The default user-agent role/task instruction Alg-2 Step A1 uses on
        the first round (before Alg-3 has scored a draft). The adjusted
        directive is appended to this base; the base itself is never mutated,
        so a ``hold`` round always restores the original instruction.

    Notes
    -----
    The directive is plain text appended to ``base_user_instruction``; this
    module makes NO LLM call (Sec. 2.2.3 line 106 is pure control logic
    driven by Alg-3's output -- the rewrite happens by instruction shaping,
    not by generation).
    """

    def __init__(
        self,
        base_user_instruction: str,
        *,
        on_budget_exhausted: str = ON_BUDGET_EXHAUSTED,
    ) -> None:
        self.base_user_instruction = base_user_instruction
        # Terminal policy when the loop budget is exhausted: ``"keep"`` retains
        # the last sample with its final loss attached (the default,
        # ``[INFERRED, Sec. 2.2.3 line 106]``); ``"drop`` discards it. The
        # pipeline driver reads this to decide what to emit after the loop.
        self.on_budget_exhausted = on_budget_exhausted
        # The previous round's direction, tracked to detect a flip and apply
        # the OSCILLATION_DAMPING step-size cap. ``None`` on the first round.
        self._prev_direction: str | None = None

    def adjust(self, guidance: ComplexityGuidance) -> str:
        """Steps G1-G3 -- decide direction, build the directive, return it.

        [INFERRED from §2.2.3, line 106 -- "If the data sample is too simple "
        "for the LLM, the user agent is instructed to generate a more complex "
        "query--one that either requires additional APIs or diverges further "
        "from the API description to increase complexity. Conversely, if the "
        "data sample exceeds the LLM's capacity, the user agent is prompted "
        "to produce a simpler query"]

        When the loss is ``None`` (unscorable, ``n_y == 0``) or the sample is
        in range, the direction is ``hold`` and the base instruction is
        returned unchanged (Sec. 2.2.3 line 106 has nothing to steer toward
        in those cases).
        """
        # Step G1 (decide).
        direction = self._decide_direction(guidance)

        # Step G2 (rewrite instruction) -- append the directive; if the
        # direction flipped vs. the previous round, damp its wording by
        # OSCILLATION_DAMPING so the loop converges instead of oscillating.
        directive = self._build_directive(direction, self._prev_direction)
        self._prev_direction = direction

        # Step G3 (feedback into Alg-2) -- return the adjusted instruction;
        # the next Alg-2 Step A1 call uses it as the ``user_instruction``.
        if direction == _HOLD or not directive:
            return self.base_user_instruction
        return f"{self.base_user_instruction}\n\n{directive}"

    def should_continue(self, guidance: ComplexityGuidance, round: int) -> bool:
        """Step G4 -- the loop predicate.

        The Alg-2 -> Alg-3 -> Alg-4 cycle for one dialog continues while:

        * the round count is below ``MAX_COMPLICATION_ROUNDS`` (the loop
          budget, ``[INFERRED, Sec. 2.2.3 line 106]``), AND
        * the sample is NOT already in range (a round whose guidance reports
          ``in_range`` ends the loop immediately, plan Alg-4 Step G4), AND
        * the sample is scorable (``loss is not None`` -- an unscorable
          sample has nothing to steer toward, plan Alg-4 boundary condition).

        On budget exhaustion the last sample is KEPT (``ON_BUDGET_EXHAUSTED
        = "keep"``, ``[INFERRED, Sec. 2.2.3 line 106]`` -- the loop STEERS
        complexity; it never says out-of-range samples are dropped).
        """
        if round >= MAX_COMPLICATION_ROUNDS:
            return False
        if guidance.loss is None:
            return False
        if guidance.in_range:
            return False
        return True

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _decide_direction(guidance: ComplexityGuidance) -> str:
        """Step G1 -- map the loss-relative-to-range into a direction."""
        if guidance.too_simple:
            return _MORE_COMPLEX
        if guidance.too_complex:
            return _SIMPLER
        return _HOLD

    @staticmethod
    def _build_directive(direction: str, prev_direction: str | None) -> str:
        """Step G2 -- build the appended directive text for ``direction``.

        When ``direction`` flips vs. ``prev_direction`` (``more_complex`` <->
        ``simpler``), the directive's wording is damped by
        ``OSCILLATION_DAMPING`` (e.g. "slightly more complex" instead of
        "more complex") -- the step-size cap that keeps the loop converging
        toward the suitable range (plan Alg-4 Method hyperparameters).
        """
        if direction == _HOLD:
            return ""

        flipped = (
            prev_direction is not None
            and prev_direction != _HOLD
            and direction != prev_direction
        )
        # ``damp`` reduces the directive's strength when a flip is detected;
        # the wording change is the surface the model reads as "smaller step".
        damp = OSCILLATION_DAMPING if flipped else 1.0

        if direction == _MORE_COMPLEX:
            base = (
                # [INFERRED from §2.2.3, line 106 -- "the user agent is "
                # "instructed to generate a more complex query--one that "
                # "either requires additional APIs or diverges further from "
                # "the API description to increase complexity"]
                "Your previous query was too simple for the model. Generate a "
                "more complex query -- one that either requires additional "
                "APIs or diverges further from the API description to increase "
                "complexity."
            )
        else:  # _SIMPLER
            base = (
                # [INFERRED from §2.2.3, line 106 -- "the user agent is "
                # "prompted to produce a simpler query"]
                "Your previous query exceeded the model's capacity. Produce a "
                "simpler query -- reduce the number of APIs required and bring "
                "the query closer to the API description."
            )
        if damp < 1.0:
            # Apply the step-size cap by weakening the directive's wording.
            return (
                "Apply this adjustment at reduced strength (the previous round "
                f"over-corrected): {base.strip().replace('more complex', 'slightly more complex').replace('Produce a simpler', 'Produce a slightly simpler').replace('a simpler query', 'a slightly simpler query')}"
            )
        return base


__all__ = ["SelfGuidedComplication"]
