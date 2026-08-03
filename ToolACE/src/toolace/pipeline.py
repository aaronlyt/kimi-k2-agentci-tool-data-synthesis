"""End-to-end ToolACE pipeline driver -- TSS -> SDG -> DLV.

This module is pure **orchestration**: it wires every ``§2`` algorithm in
order -- Alg-1 (TSS, Sec. 2.1) -> the bounded Alg-2 -> Alg-3 -> Alg-4 cycle
of Step G4 (Sec. 2.2.3 line 106) -> Alg-5 (rule verification) then Alg-6
(model verification) (Sec. 2.3) -- and persists the verified dataset. By the
symmetry rule it realizes no single algorithm itself and therefore names no
``Alg-X``; each algorithm's Implemented-in owner is the module this driver
calls.

The driver OWNS the Step G4 control loop (plan Alg-4 Step G4):
``MAX_COMPLICATION_ROUNDS`` bounds the regenerate-and-rescore rounds for one
dialog; on budget exhaustion the last sample is KEPT with its final loss /
``in_range`` attached (``ON_BUDGET_EXHAUSTED = "keep"``, ``[INFERRED,
Sec. 2.2.3 line 106]``) so downstream complexity stratification (Sec. 3.3.2
line 163) is still possible.

Human-expert oversight (Sec. 2.3 line 110: "these results are all overseen
by human experts") is out of automation scope and is realized as a manual
review pass over the persisted JSONL output (the driver logs where the
output lives and that the human pass is pending).

Ties to: — (orchestration; no Alg-X). Calls into: Alg-1
(``tss.synthesis.ToolSelfEvolutionSynthesis``), Alg-2
(``sdg.multi_agent.MultiAgentDialogGenerator``), Alg-3
(``sdg.complexity.ComplexityEvaluator`` + ``calibrate_complexity_range``),
Alg-4 (``sdg.complication.SelfGuidedComplication``), Alg-5
(``dlv.rule_verifier.RuleVerifier``), Alg-6
(``dlv.model_verifier.ModelVerifier``).
"""

from __future__ import annotations

import json
import logging
import os
import random
from typing import Any, Optional

from .config import (
    EVALUATOR_MODEL,
    MAX_COMPLICATION_ROUNDS,
    N_CONSISTENCY_VOTES,
    ON_BUDGET_EXHAUSTED,
    PipelineConfig,
    SDG_AGENT_TEMPERATURE,
    TARGET_TURN_LENGTH,
    TSS_TEMPERATURE,
)
from .dlv.experts.consistency import ConsistencyExpert
from .dlv.experts.hallucination import HallucinationExpert
from .dlv.experts.tool_response import ToolResponseExpert
from .dlv.model_verifier import ModelVerifier
from .dlv.rule_verifier import RuleVerifier
from .llm_client import LLMClient
from .api_pool_io import load_api_pool, save_api_pool
from .schemas import ApiDef, ComplexityGuidance, DialogSample, Verdict
from .sdg.agents import AssistantAgent, ToolAgent, UserAgent
from .sdg.api_sampler import sample_apis
from .sdg.complexity import ComplexityEvaluator, calibrate_complexity_range
from .sdg.complication import SelfGuidedComplication
from .sdg.multi_agent import MultiAgentDialogGenerator
from .sdg.prompts import build_user_init_prompt
from .tss.synthesis import ToolSelfEvolutionSynthesis

logger = logging.getLogger(__name__)

# The four dialog types Alg-2 generates (paper.md Sec. 2.2.1 line 70).
_DIALOG_TYPES = ("single", "parallel", "dependent", "non_tool_use")

# Default per-run target dialog count. The paper's released dataset size is
# an experiment-scope artifact (Sec. 3 / Table 5) and is out of scope; the
# driver exposes the count as a constructor argument so a reproduction can
# size the run. [INFERRED -- method-only scope, Sec. 2]
_DEFAULT_N_DIALOGS = 25_000


# ---------------------------------------------------------------------------
# DEBUG rendering helpers -- turn a DialogSample / Verdict into readable text
# so DEBUG logs surface the real algorithm artifacts (the generated dialogue
# and the per-rule / per-aspect rejection reasons) instead of just counts.
# Pure formatting; no algorithm.
# ---------------------------------------------------------------------------


def _render_dialog(sample: DialogSample) -> str:
    """Render a candidate dialog turn-by-turn for the DEBUG log."""
    lines: list[str] = []
    tools = ", ".join(a.name for a in sample.api_pool_subset) or "(none)"
    lines.append(f"  system_prompt: {sample.system_prompt!r}")
    lines.append(f"  tools: {tools}")
    lines.append("  dialog:")
    for i, turn in enumerate(sample.dialog):
        tag = f"    [{i}] {turn.role}"
        if turn.content:
            lines.append(f"{tag}: {turn.content}")
        if turn.tool_calls:
            for tc in turn.tool_calls:
                lines.append(
                    f"      -> call {tc.api_name}"
                    f"({json.dumps(tc.arguments, ensure_ascii=False)})"
                )
        if turn.tool_responses:
            for tr in turn.tool_responses:
                lines.append(f"      <- resp {json.dumps(tr, ensure_ascii=False)}")
    g = sample.guidance
    if g is not None:
        lo, hi = g.range
        lines.append(
            f"  guidance: loss={g.loss} in_range={g.in_range} "
            f"range=({round(lo, 3)}, {round(hi, 3)})"
        )
    return "\n".join(lines)


def _render_failed_rules(verdict: Verdict) -> str:
    """One-line summary of the Alg-5 rules that fired (rule id + detail)."""
    failed = [rv for rv in verdict.rule_verdicts if not rv.passed]
    if not failed:
        return "(no rule failures recorded)"
    return "; ".join(f"{rv.rule}/{rv.aspect}: {rv.detail}" for rv in failed)


def _render_failed_aspects(verdict: Verdict) -> str:
    """One-line summary of the Alg-6 aspects that failed (aspect + reason)."""
    failed = [av for av in verdict.aspect_verdicts if not av.passed]
    if not failed:
        return "(no aspect failures recorded)"
    return "; ".join(f"{av.aspect}: {av.reason}" for av in failed)


class ToolACEPipeline:
    """End-to-end ToolACE driver: TSS -> SDG (G4 loop) -> DLV (Alg-5, Alg-6).

    Parameters
    ----------
    cfg:
        The :class:`PipelineConfig` carrying engine-backend settings, runtime
        artifact paths, the local evaluator checkpoint id, and the optional
        calibration fine-tune hook (Alg-3 Step C5).

    Notes
    -----
    Construction is cheap -- it builds the shared :class:`LLMClient`, the
    three SDG agents, the Alg-2 generator, the Alg-5 rule verifier, and the
    Alg-6 model verifier. The expensive resources (the LOCAL evaluator ``M``
    via ``transformers``; the calibrated complexity range) are loaded lazily
    inside :meth:`run` so importing this module does not pull ``torch``.
    """

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        # Shared OpenAI-compatible generation client (addendum D1 line 26).
        # Every generation / verification agent (Alg-1, Alg-2, Alg-4 surface,
        # Alg-6) goes through this ONE client.
        self.gen_llm = LLMClient(
            model=cfg.model,
            base_url=cfg.base_url,
            api_key=cfg.api_key,
            supports_n=cfg.supports_n,
        )
        # Alg-2 agents (Sec. 2.2.1 line 72).
        self.user_agent = UserAgent(self.gen_llm, temperature=SDG_AGENT_TEMPERATURE)
        self.assistant_agent = AssistantAgent(
            self.gen_llm,
            temperature=SDG_AGENT_TEMPERATURE,
            n_votes=N_CONSISTENCY_VOTES,
        )
        self.tool_agent = ToolAgent(self.gen_llm, temperature=SDG_AGENT_TEMPERATURE)
        self.dialog_generator = MultiAgentDialogGenerator(
            self.user_agent,
            self.assistant_agent,
            self.tool_agent,
            target_turn_length=TARGET_TURN_LENGTH,
        )

        # Alg-5 rule verifier. The OPTIONAL tokenizer (the same ``AutoTokenizer``
        # Alg-3 loads for ``M``) is injected after the evaluator is loaded in
        # ``run``; until then the R3.2 length rule uses the CHARS_PER_TOKEN
        # fallback.
        self.rule_verifier = RuleVerifier()

        # Alg-6 model verifier + its three experts (Sec. 2.3 lines 118-122).
        self.model_verifier = ModelVerifier(
            HallucinationExpert(self.gen_llm),
            ConsistencyExpert(self.gen_llm),
            ToolResponseExpert(self.gen_llm),
            llm=self.gen_llm,
        )

        # Lazy state filled by ``run``.
        self._evaluator_model: Any = None
        self._evaluator_tokenizer: Any = None
        self._complexity_range: Optional[tuple[float, float]] = None
        self.rng = random.Random()

    # ------------------------------------------------------------------
    # Public entry
    # ------------------------------------------------------------------

    def run(
        self,
        *,
        n_dialogs: int = _DEFAULT_N_DIALOGS,
        prior_dataset: Optional[list[DialogSample]] = None,
        raw_docs: Optional[list[str]] = None,
        real_apis: Optional[list[ApiDef]] = None,
    ) -> list[DialogSample]:
        """Run TSS -> SDG -> DLV end-to-end and return the verified dataset.

        Parameters
        ----------
        n_dialogs:
            Target number of dialogs to generate and verify. Each surviving
            dialog carries its final ``loss`` / ``in_range`` so downstream
            complexity stratification (Sec. 3.3.2 line 163) is possible.
        prior_dataset:
            The "small, prior data set that spans various levels of
            complexity" used to calibrate the complexity range (Sec. 2.2.2
            line 100). When ``None`` the calibration step is skipped and the
            fallback range from ``config.FALLBACK_RANGE_QUANTILES`` is used.
        raw_docs:
            Pretraining-derived API documents for TSS Speciation (Sec. 2.1
            line 54). When ``None`` and ``cfg.api_pool_path`` is set, the
            cached pool is loaded instead.
        real_apis:
            Collected real APIs admitted directly into the pool (Sec. 2.1
            line 50). Default empty.

        The run persists the verified dataset to ``cfg.out_path`` as JSONL
        when that path is set, and logs that the human-expert oversight pass
        (Sec. 2.3 line 110) is pending.
        """
        # ---- Phase 1: TSS (Alg-1) -------------------------------------
        api_pool = self._resolve_api_pool(raw_docs or [], real_apis or [])
        if not api_pool:
            logger.warning(
                "ToolACEPipeline.run: empty API pool after TSS/load; nothing to "
                "generate. Returning an empty dataset."
            )
            return []

        # ---- Phase 2: SDG (Alg-3 calibration, then the G4 loop) -------
        self._load_evaluator()
        if prior_dataset is not None:
            self._complexity_range = calibrate_complexity_range(
                self._evaluator_model,
                self._evaluator_tokenizer,
                prior_dataset,
                finetune_fn=self.cfg.finetune_fn,
            )
        else:
            # No prior -> fallback range (Alg-3 Step C5.6 degenerate guard).
            from .config import FALLBACK_RANGE_QUANTILES
            self._complexity_range = (FALLBACK_RANGE_QUANTILES[0], FALLBACK_RANGE_QUANTILES[1])
            logger.warning(
                "ToolACEPipeline.run: no prior_dataset supplied for Alg-3 "
                "calibration; using FALLBACK_RANGE_QUANTILES. Complexity "
                "guidance will be approximate."
            )
        # Now that the tokenizer is available, re-build the rule verifier
        # with the injected tokenizer so R3.2 measures tokens, not chars.
        self.rule_verifier = RuleVerifier(tokenizer=self._evaluator_tokenizer)

        generated: list[DialogSample] = []
        attempts = 0
        max_attempts = n_dialogs * 4  # generous ceiling for discarded dialogs
        while len(generated) < n_dialogs and attempts < max_attempts:
            attempts += 1
            dialog_type = self.rng.choice(_DIALOG_TYPES)
            sample = self._generate_one_dialog(api_pool, dialog_type)
            if sample is None:
                # Alg-2 discarded the candidate (assistant vote never reached
                # majority, or budget exhausted with ``drop``). Try again.
                continue
            generated.append(sample)

        logger.info(
            "ToolACEPipeline.run: generated %d/%d candidate dialogs in %d attempts",
            len(generated), n_dialogs, attempts,
        )

        # Optional: dump every candidate (pre-DLV) to a JSONL path so the
        # generated dialogue is inspectable even when DLV later rejects it.
        # Opt-in via TOOLACE_DUMP_CANDIDATES (the default path is NOT set).
        dump_path = os.environ.get("TOOLACE_DUMP_CANDIDATES")
        if dump_path:
            with open(dump_path, "w", encoding="utf-8") as fh:
                for s in generated:
                    fh.write(json.dumps(s.to_json(), ensure_ascii=False))
                    fh.write("\n")
            logger.info(
                "dumped %d candidate dialogs (pre-DLV) to %s",
                len(generated), dump_path,
            )

        # ---- Phase 3: DLV (Alg-5 then Alg-6) --------------------------
        verified: list[DialogSample] = []
        for idx, sample in enumerate(generated):
            # Dump the full generated dialogue at DEBUG so the artifact DLV is
            # judging is visible, not just the aggregate verdict count.
            logger.debug(
                "DLV candidate %d/%d dialog_type=%s:\n%s",
                idx + 1, len(generated), sample.dialog_type, _render_dialog(sample),
            )
            # Alg-5 -- rule layer first. A sample failing any rule is dropped
            # before the (more expensive) model layer runs (Sec. 2.3 line 110).
            rule_verdict = self.rule_verifier.verify(sample)
            if not rule_verdict.passed:
                logger.info(
                    "DLV candidate %d/%d REJECTED by Alg-5 (rules): %s",
                    idx + 1, len(generated), _render_failed_rules(rule_verdict),
                )
                continue
            # Alg-6 -- model layer on samples that cleared the rules.
            model_verdict = self.model_verifier.verify(sample)
            if not model_verdict.passed:
                logger.info(
                    "DLV candidate %d/%d REJECTED by Alg-6 (experts): %s",
                    idx + 1, len(generated), _render_failed_aspects(model_verdict),
                )
                continue
            logger.info(
                "DLV candidate %d/%d PASSED Alg-5 + Alg-6", idx + 1, len(generated),
            )
            verified.append(sample)

        logger.info(
            "ToolACEPipeline.run: %d/%d candidate dialogs passed DLV (Alg-5 + Alg-6)",
            len(verified), len(generated),
        )

        # Persist + flag the human-oversight pass.
        self._persist(verified)
        return verified

    # ------------------------------------------------------------------
    # Phase 1 -- TSS or cached pool
    # ------------------------------------------------------------------

    def _resolve_api_pool(
        self,
        raw_docs: list[str],
        real_apis: list[ApiDef],
    ) -> list[ApiDef]:
        """Return the API pool -- either a cached load or a fresh TSS run."""
        if self.cfg.api_pool_path:
            try:
                pool = load_api_pool(self.cfg.api_pool_path)
                logger.info(
                    "loaded cached API pool (%d APIs) from %s",
                    len(pool), self.cfg.api_pool_path,
                )
                return pool
            except FileNotFoundError:
                logger.warning(
                    "api_pool_path %s not found; running TSS to synthesize the pool",
                    self.cfg.api_pool_path,
                )

        # TSS self-bootstraps: raw_docs alone seeds Speciation AND the
        # Evolution example buffer is self-seeded by from-scratch synthesis
        # (Step S1.5), so the faithful path needs only raw_docs (Sec. 2.1
        # line 27). real_apis is an optional direct-admittance input
        # (Sec. 2.1 line 50). When NEITHER is supplied, the driver surfaces
        # this clearly rather than producing a phantom pool.
        if not raw_docs and not real_apis:
            logger.error(
                "ToolACEPipeline: cannot run TSS without raw_docs or real_apis "
                "(Sec. 2.1 line 54 sources raw_docs from the LLM pretraining "
                "data, which is not released). Supply a cached api_pool_path, "
                "a raw_docs corpus, or real_apis."
            )
            return []

        tss = ToolSelfEvolutionSynthesis(
            self.gen_llm,
            target_api_count=self.cfg.target_api_count,
            temperature=TSS_TEMPERATURE,
        )
        pool, _tree = tss.synthesize_api_pool(raw_docs, real_apis)
        if self.cfg.api_pool_path:
            save_api_pool(pool, self.cfg.api_pool_path)
        logger.info(
            "TSS synthesized %d/%d APIs", len(pool), self.cfg.target_api_count
        )
        return pool

    # ------------------------------------------------------------------
    # Phase 2 -- SDG with the Step G4 self-guided-complication loop
    # ------------------------------------------------------------------

    def _load_evaluator(self) -> None:
        """Lazily load the LOCAL evaluator ``M`` via ``transformers``.

        ``M`` is the paper's "LLM to be tuned" (Sec. 2.2.2 line 80); default
        ``Qwen3-0.6B`` (addendum D1.1 line 47). Loaded ONCE per run and
        shared between Alg-3 (Eq. 1 forward pass) and Alg-5 R3.2 (length rule
        token count). Imported lazily so this module does not pull
        ``transformers`` at import time.
        """
        if self._evaluator_model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_id = self.cfg.evaluator_model or EVALUATOR_MODEL
        logger.info("loading LOCAL evaluator M=%s (Alg-3, addendum D1.1)", model_id)
        self._evaluator_tokenizer = AutoTokenizer.from_pretrained(model_id)
        self._evaluator_model = AutoModelForCausalLM.from_pretrained(model_id)
        self._evaluator_model.eval()

    def _generate_one_dialog(
        self,
        api_pool: list[ApiDef],
        dialog_type: str,
    ) -> Optional[DialogSample]:
        """Run the Step G4 cycle for one dialog and return the kept sample.

        The cycle (plan Alg-4 Step G4):
            sample = Alg-2.generate(apis, type, guidance=None)
            round = 0
            while round < MAX_COMPLICATION_ROUNDS:
                guidance = Alg-3.evaluate(sample)            # Eq. 1
                attach guidance to sample
                if in_range or loss is None: break
                instruction = Alg-4.adjust(guidance)
                sample = Alg-2.generate(apis, type, guidance, user_instruction=instruction)
                round += 1
            ON_BUDGET_EXHAUSTED == "keep" -> emit(sample, loss, in_range)

        On a discarded Alg-2 attempt (assistant vote never reached majority),
        returns ``None``.
        """
        candidate_apis = sample_apis(api_pool, dialog_type, self.rng)
        # The base user-agent instruction Alg-4 appends to / overrides.
        base_instruction = build_user_init_prompt(
            candidate_apis, dialog_type, None
        )
        complicator = SelfGuidedComplication(base_instruction)

        # First round -- no guidance yet (the evaluator has not seen a draft).
        sample = self.dialog_generator.generate(
            candidate_apis, dialog_type, guidance=None
        )
        if sample is None:
            return None

        # Build the Alg-3 evaluator once for this dialog's range. Reusing the
        # same evaluator across rounds keeps the comparison consistent (the
        # same ``M`` and the same calibrated range score every round).
        evaluator = ComplexityEvaluator(
            self._evaluator_model,
            self._evaluator_tokenizer,
            self._complexity_range or (0.0, 0.0),
        )

        guidance: Optional[ComplexityGuidance] = None
        round_idx = 0
        while round_idx < MAX_COMPLICATION_ROUNDS:
            guidance = evaluator.evaluate(sample)
            sample.guidance = guidance  # carry the final loss / in_range
            # Step G4 loop predicate (Alg-4 Step G4 / should_continue).
            if guidance.in_range or guidance.loss is None:
                break
            # Alg-4 rewrites the user-agent instruction; the next Alg-2 round
            # regenerates the WHOLE dialog with it (Sec. 2.2.3 line 106
            # adjusts the user agent's instructions, and the user query is
            # turn 0, so a new query implies a new dialog).
            instruction = complicator.adjust(guidance)
            regenerated = self.dialog_generator.generate(
                candidate_apis,
                dialog_type,
                guidance=guidance,
                user_instruction=instruction,
            )
            if regenerated is None:
                # Regeneration failed (vote disagreement). Keep the previous
                # sample (ON_BUDGET_EXHAUSTED = "keep" applies symmetrically
                # to a failed regeneration round).
                break
            sample = regenerated
            round_idx += 1

        # Terminal policy: ON_BUDGET_EXHAUSTED = "keep" retains the last
        # sample with its final loss / in_range attached (Sec. 2.2.3 line 106
        # + Sec. 3.3.2 line 163). ``drop`` would discard here.
        if ON_BUDGET_EXHAUSTED == "drop" and guidance is not None and not guidance.in_range:
            return None
        return sample

    # ------------------------------------------------------------------
    # Persistence + human-oversight flag
    # ------------------------------------------------------------------

    def _persist(self, verified: list[DialogSample]) -> None:
        """Persist the verified dataset to ``cfg.out_path`` (JSONL) when set.

        Also logs that the human-expert oversight pass (Sec. 2.3 line 110:
        "these results are all overseen by human experts") is pending -- the
        pass itself is out of automation scope.
        """
        if not self.cfg.out_path:
            return
        with open(self.cfg.out_path, "w", encoding="utf-8") as fh:
            for sample in verified:
                fh.write(json.dumps(sample.to_json(), ensure_ascii=False))
                fh.write("\n")
        logger.info(
            "persisted %d verified dialogs to %s (JSONL). HUMAN-EXPERT "
            "OVERSIGHT PASS PENDING (Sec. 2.3 line 110).",
            len(verified), self.cfg.out_path,
        )
