"""End-to-end ToolACE pipeline driver -- TSS -> SDG -> DLV.

Port of the legacy ``ToolACE/src/toolace/pipeline.py`` (orchestration logic,
the Step G4 control loop and the ``ON_BUDGET_EXHAUSTED = "keep"`` terminal
policy verbatim) onto the toolsynth
:class:`~toolsynth.pipeline.BasePipeline` template:

* construction wires the shared framework client, the three SDG agents, the
  Alg-2 generator, the Alg-5 rule verifier (the :mod:`.dlv.bridge` wrapper
  over the canonical core :class:`~toolsynth.verification.rules.RuleLayer`),
  and the Alg-6 model verifier; the expensive LOCAL evaluator ``M`` is loaded
  lazily inside :meth:`run` so importing this module does not pull ``torch``;
* the non-linear flow (TSS, then the bounded Alg-2 -> Alg-3 -> Alg-4 cycle
  of Step G4, then the DLV cascade) overrides :meth:`BasePipeline.run` and
  traces its phases through ``ctx.stage`` -- ``("tss", "Alg-1")``,
  ``("sdg", "Alg-2/3/4")``, ``("dlv.rules", "Alg-5")``,
  ``("dlv.model", "Alg-6")``;
* :meth:`emit` writes the historical ``DialogSample`` JSONL format
  (keys ``api_pool_subset`` / ``system_prompt`` / ``dialog`` / ``dialog_type``
  / ``guidance``) byte-compatibly.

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
(``dlv.bridge.RuleVerifier`` over the core rule layer), Alg-6
(``dlv.model_verifier.ModelVerifier``).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Optional

from toolsynth.core.config import LLMSettings, MethodConfig
from toolsynth.core.context import RunContext, RunResult
from toolsynth.core.io import write_jsonl
from toolsynth.core.registry import register_method
from toolsynth.llm.base import BaseLLMClient
from toolsynth.llm.openai_compat import OpenAICompatLLMClient
from toolsynth.pipeline.base import BasePipeline

from .api_pool_io import load_api_pool, save_api_pool
from .config import ToolACEConfig
from .constants import (
    FALLBACK_RANGE_QUANTILES,
    MAX_COMPLICATION_ROUNDS,
    N_CONSISTENCY_VOTES,
    ON_BUDGET_EXHAUSTED,
    SDG_AGENT_TEMPERATURE,
    TARGET_TURN_LENGTH,
    TSS_TEMPERATURE,
)
from .dlv.bridge import RuleVerifier
from .dlv.experts.consistency import ConsistencyExpert
from .dlv.experts.hallucination import HallucinationExpert
from .dlv.experts.tool_response import ToolResponseExpert
from .dlv.model_verifier import ModelVerifier
from .schemas import ApiDef, ComplexityGuidance, DialogSample, Verdict
from .sdg.agents import AssistantAgent, ToolAgent, UserAgent
from .sdg.api_sampler import sample_apis
from .sdg.complexity import (
    ComplexityEvaluator,
    calibrate_complexity_range,
    load_nll_scorer,
    scorer_tokenizer,
)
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


# ---------------------------------------------------------------------------
# Input loaders (legacy run.py helpers, behavior verbatim)
# ---------------------------------------------------------------------------


def _load_raw_docs(path: Path) -> list[str]:
    """Load raw API documents for TSS Speciation (Sec. 2.1 line 54).

    Accepts a JSON array of strings (one document per element), a single JSON
    string, or -- if the file is not valid JSON -- the whole file treated as
    one document. TSS consumes these as the pretraining-derived API corpus it
    speciates from.
    """
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return [text]
    if isinstance(data, list):
        return [str(item) for item in data]
    if isinstance(data, str):
        return [data]
    raise ValueError(
        f"raw_docs file at {path!r} must be a JSON list of strings or plain "
        f"text; got {type(data).__name__}"
    )


def _load_prior(path: Path) -> list[DialogSample]:
    """Load the Alg-3 calibration prior (Sec. 2.2.2 line 100) from JSONL.

    Each non-empty line is one :meth:`DialogSample.to_json` object -- the same
    format :meth:`ToolACEPipeline.emit` writes, so a previous run's output
    can be fed straight back in as a calibration prior.
    """
    samples: list[DialogSample] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            samples.append(DialogSample.from_json(json.loads(line)))
    logger.info(
        "loaded %d prior samples for Alg-3 calibration from %s",
        len(samples), path,
    )
    return samples


def _build_llm_client(settings: LLMSettings, supports_n: Optional[bool]) -> OpenAICompatLLMClient:
    return OpenAICompatLLMClient(
        base_url=settings.base_url,
        api_key=settings.api_key,
        model_id=settings.model,
        timeout=settings.timeout,
        sdk_max_retries=settings.max_retries,
        supports_n=supports_n,
    )


@register_method
class ToolACEPipeline(BasePipeline[dict]):
    """End-to-end ToolACE driver: TSS -> SDG (G4 loop) -> DLV (Alg-5, Alg-6).

    Parameters
    ----------
    config:
        The :class:`ToolACEConfig` carrying engine-backend settings, runtime
        artifact paths, the local evaluator checkpoint id, and the optional
        calibration fine-tune hook (Alg-3 Step C5).
    llm_client:
        Injection seam for the framework :class:`BaseLLMClient` (a test
        double, or a pre-configured client). Defaults to an
        :class:`~toolsynth.llm.OpenAICompatLLMClient` built from
        ``config.llm`` / ``config.supports_n``.
    nll_scorer:
        Injection seam for the LOCAL Eq. 1 evaluator ``M`` (any object with
        ``.loss(prompt, response) -> float | None``; the pipeline reads its
        tokenizer where the method level needs token counts). Defaults to a
        lazily-constructed
        :class:`~toolsynth.llm.local_nll.LocalCausalLMNLLScorer` over
        ``config.evaluator_model``.

    Notes
    -----
    Construction is cheap -- it wires the shared client, the three SDG
    agents, the Alg-2 generator, the Alg-5 rule verifier, and the Alg-6
    model verifier. The expensive resources (the LOCAL evaluator ``M`` via
    ``transformers``; the calibrated complexity range) are loaded lazily
    inside :meth:`run` so importing this module does not pull ``torch``.
    """

    name = "toolace"
    config_cls = ToolACEConfig

    def __init__(
        self,
        config: MethodConfig,
        *,
        llm_client: Optional[BaseLLMClient] = None,
        nll_scorer: Optional[Any] = None,
    ) -> None:
        super().__init__(config)
        self._injected_client = llm_client
        self._injected_scorer = nll_scorer

    # ------------------------------------------------------------------
    # BasePipeline overrides
    # ------------------------------------------------------------------

    def setup(self, ctx: RunContext) -> dict:
        config: ToolACEConfig = self.config  # type: ignore[assignment]
        client = self._injected_client
        if client is None:
            client = _build_llm_client(config.llm, config.supports_n)
        # Shared OpenAI-compatible generation client (addendum D1 line 26).
        # Every generation / verification agent (Alg-1, Alg-2, Alg-4 surface,
        # Alg-6) goes through this ONE client.
        self.gen_llm: BaseLLMClient = client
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

        # Alg-5 rule verifier (core RuleLayer through the method bridge). The
        # OPTIONAL tokenizer (the same ``AutoTokenizer`` Alg-3 loads for
        # ``M``) is injected after the evaluator is loaded in ``run``; until
        # then the R3.2 length rule uses the CHARS_PER_TOKEN fallback.
        self.rule_verifier = RuleVerifier()

        # Alg-6 model verifier + its three experts (Sec. 2.3 lines 118-122).
        self.model_verifier = ModelVerifier(
            HallucinationExpert(self.gen_llm),
            ConsistencyExpert(self.gen_llm),
            ToolResponseExpert(self.gen_llm),
            llm=self.gen_llm,
        )

        # Lazy state filled by ``run``.
        self._complexity_range: Optional[tuple[float, float]] = None
        self.rng = random.Random(config.seed)

        # Optional inputs (legacy run.py loaders).
        raw_docs = _load_raw_docs(config.raw_docs_path) if config.raw_docs_path else []
        real_apis = (
            load_api_pool(config.real_apis_path) if config.real_apis_path else []
        )
        prior = _load_prior(config.prior_path) if config.prior_path else None
        return {
            "raw_docs": raw_docs,
            "real_apis": real_apis,
            "prior_dataset": prior,
        }

    def build_stages(self, ctx: RunContext):
        return []  # non-linear flow: run() is overridden below

    def emit(self, state: dict, ctx: RunContext) -> list[Path]:
        """Persist the verified dataset (historical JSONL format, byte-compat)."""
        config: ToolACEConfig = self.config  # type: ignore[assignment]
        records = [sample.to_json() for sample in state["verified"]]
        path = write_jsonl(config.out, records)
        logger.info(
            "persisted %d verified dialogs to %s (JSONL). HUMAN-EXPERT "
            "OVERSIGHT PASS PENDING (Sec. 2.3 line 110).",
            len(records), config.out,
        )
        return [ctx.artifact(path)]

    def run(self, *, ctx: Optional[RunContext] = None) -> RunResult:
        config: ToolACEConfig = self.config  # type: ignore[assignment]
        ctx = ctx if ctx is not None else RunContext(self.config)
        state = self.setup(ctx)
        n_dialogs = config.n_dialogs

        # ---- Phase 1: TSS (Alg-1) -------------------------------------
        with ctx.stage("tss", "Alg-1"):
            api_pool = self._resolve_api_pool(state["raw_docs"], state["real_apis"])
        if not api_pool:
            logger.warning(
                "ToolACEPipeline.run: empty API pool after TSS/load; nothing to "
                "generate. Returning an empty dataset."
            )
            state["api_pool"] = api_pool
            state["verified"] = []
            ctx.metric("n_generated", 0)
            ctx.metric("n_verified", 0)
            return ctx.finalize(self.emit(state, ctx), payload=state)

        # ---- Phase 2: SDG (Alg-3 calibration, then the G4 loop) -------
        with ctx.stage("sdg", "Alg-2/3/4"):
            self._load_evaluator()
            prior_dataset = state["prior_dataset"]
            if prior_dataset is not None:
                self._complexity_range = calibrate_complexity_range(
                    self._nll_scorer,
                    prior_dataset,
                    finetune_fn=config.finetune_fn,
                )
            else:
                # No prior -> fallback range (Alg-3 Step C5.6 degenerate guard).
                self._complexity_range = (
                    FALLBACK_RANGE_QUANTILES[0],
                    FALLBACK_RANGE_QUANTILES[1],
                )
                logger.warning(
                    "ToolACEPipeline.run: no prior_dataset supplied for Alg-3 "
                    "calibration; using FALLBACK_RANGE_QUANTILES. Complexity "
                    "guidance will be approximate."
                )
            # Now that the tokenizer is available, re-build the rule verifier
            # with the injected tokenizer so R3.2 measures tokens, not chars.
            self.rule_verifier = RuleVerifier(tokenizer=scorer_tokenizer(self._nll_scorer))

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
            ctx.stage_note(
                n_generated=len(generated), n_dialogs=n_dialogs, attempts=attempts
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
        rule_passers: list[DialogSample] = []
        with ctx.stage("dlv.rules", "Alg-5"):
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
                rule_passers.append(sample)

        verified: list[DialogSample] = []
        with ctx.stage("dlv.model", "Alg-6"):
            for idx, sample in enumerate(rule_passers):
                # Alg-6 -- model layer on samples that cleared the rules.
                model_verdict = self.model_verifier.verify(sample)
                if not model_verdict.passed:
                    logger.info(
                        "DLV candidate %d/%d REJECTED by Alg-6 (experts): %s",
                        idx + 1, len(rule_passers), _render_failed_aspects(model_verdict),
                    )
                    continue
                logger.info(
                    "DLV candidate %d/%d PASSED Alg-5 + Alg-6",
                    idx + 1, len(rule_passers),
                )
                verified.append(sample)

        logger.info(
            "ToolACEPipeline.run: %d/%d candidate dialogs passed DLV (Alg-5 + Alg-6)",
            len(verified), len(generated),
        )
        ctx.metric("n_generated", len(generated))
        ctx.metric("n_verified", len(verified))

        # Persist + flag the human-oversight pass.
        state["api_pool"] = api_pool
        state["generated"] = generated
        state["verified"] = verified
        return ctx.finalize(self.emit(state, ctx), payload=state)

    # ------------------------------------------------------------------
    # Phase 1 -- TSS or cached pool
    # ------------------------------------------------------------------

    def _resolve_api_pool(
        self,
        raw_docs: list[str],
        real_apis: list[ApiDef],
    ) -> list[ApiDef]:
        """Return the API pool -- either a cached load or a fresh TSS run."""
        config: ToolACEConfig = self.config  # type: ignore[assignment]
        if config.api_pool_path:
            try:
                pool = load_api_pool(config.api_pool_path)
                logger.info(
                    "loaded cached API pool (%d APIs) from %s",
                    len(pool), config.api_pool_path,
                )
                return pool
            except FileNotFoundError:
                logger.warning(
                    "api_pool_path %s not found; running TSS to synthesize the pool",
                    config.api_pool_path,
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
            target_api_count=config.target_api_count,
            temperature=TSS_TEMPERATURE,
        )
        pool, _tree = tss.synthesize_api_pool(raw_docs, real_apis)
        if config.api_pool_path:
            save_api_pool(pool, config.api_pool_path)
        logger.info(
            "TSS synthesized %d/%d APIs", len(pool), config.target_api_count
        )
        return pool

    # ------------------------------------------------------------------
    # Phase 2 -- SDG with the Step G4 self-guided-complication loop
    # ------------------------------------------------------------------

    def _load_evaluator(self) -> None:
        """Lazily load the LOCAL evaluator ``M`` as an NLL scorer.

        ``M`` is the paper's "LLM to be tuned" (Sec. 2.2.2 line 80); default
        ``Qwen3-0.6B`` (addendum D1.1 line 47). Loaded ONCE per run and
        shared between Alg-3 (Eq. 1 forward pass) and Alg-5 R3.2 (length rule
        token count). The heavy imports stay inside the core scorer's loader
        so this module never pulls ``transformers`` at import time.
        """
        if self._injected_scorer is not None:
            self._nll_scorer = self._injected_scorer
            return
        if getattr(self, "_nll_scorer", None) is not None:
            return
        self._nll_scorer = load_nll_scorer(self.config.evaluator_model)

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
            self._nll_scorer,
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

    # --- CLI bridge ------------------------------------------------------------

    @classmethod
    def add_cli_args(cls, parser: Any) -> None:
        parser.add_argument(
            "--api-pool", default=None,
            help="Path to a cached API pool (JSON list). When set, TSS is skipped "
            "and the pool is loaded directly as Alg-2's input.",
        )
        parser.add_argument(
            "--raw-docs", default=None,
            help="Path to raw API documents for TSS Speciation (Sec. 2.1 line 54): "
            "a JSON list of strings or plain text.",
        )
        parser.add_argument(
            "--real-apis", default=None,
            help="OPTIONAL: path to a real-APIs pool (JSON list) admitted into the "
            "pool + Evolution buffer on top of TSS synthesis.",
        )
        parser.add_argument(
            "--prior", default=None,
            help="Path to an Alg-3 calibration prior (JSONL of DialogSample). When "
            "omitted, the fallback complexity range is used.",
        )
        parser.add_argument(
            "--out", default=None, help="Output JSONL path for the verified dataset"
        )
        parser.add_argument("--n-dialogs", type=int, default=None,
                            help="Target number of dialogs to generate and verify")
        parser.add_argument("--target-api-count", type=int, default=None,
                            help="TSS synthesis target pool size")
        parser.add_argument("--evaluator-model", default=None,
                            help="LOCAL transformers evaluator M for Alg-3 Eq. 1")
        parser.add_argument("--seed", type=int, default=None,
                            help="RNG seed for reproducible dialog-type sampling")
        parser.add_argument("--supports-n", action=argparse.BooleanOptionalAction,
                            default=None,
                            help="Whether the endpoint honours server-side n "
                            "(Alg-2's consistency vote needs k samples).")

    @classmethod
    def overrides_from_args(cls, args: Any) -> dict[str, Any]:
        return {
            k: v
            for k, v in {
                "api_pool_path": getattr(args, "api_pool", None),
                "raw_docs_path": getattr(args, "raw_docs", None),
                "real_apis_path": getattr(args, "real_apis", None),
                "prior_path": getattr(args, "prior", None),
                "out": getattr(args, "out", None),
                "n_dialogs": getattr(args, "n_dialogs", None),
                "target_api_count": getattr(args, "target_api_count", None),
                "evaluator_model": getattr(args, "evaluator_model", None),
                "seed": getattr(args, "seed", None),
                "supports_n": getattr(args, "supports_n", None),
            }.items()
            if v is not None
        }


__all__ = ["ToolACEPipeline", "_DEFAULT_N_DIALOGS"]
