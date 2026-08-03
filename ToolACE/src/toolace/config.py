"""Centralized configuration for the ToolACE pipeline.

This module is the single home for every paper-silent scalar that the ToolACE
reproduction directive (``addendum.md`` D3) requires to be "a named,
configurable constant with a documented default", plus the :class:`PipelineConfig`
dataclass consumed by ``pipeline.py``. Centralizing them keeps the inferred knobs
auditable against the paper instead of scattered across modules; each constant
carries its ``[INFERRED -- <basis>, <paper section/line>]`` annotation as a
comment at its definition site.

The values themselves are not algorithm logic -- they are inputs to the
``Alg-1``/``Alg-2``/``Alg-3``/``Alg-4``/``Alg-5``/``Alg-6`` realizers in
``tss``/``sdg``/``dlv``. Every value traces to a paper sentence (``paper.md``
section + line), the addendum, or the plan's inference note; no value is taken
from memory.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple

# ---------------------------------------------------------------------------
# Engine backends (authoritative per addendum D1 / D1.1)
# ---------------------------------------------------------------------------

# Backend credentials merged here from the former ``config.local.py``: this
# module is now the SINGLE source of truth for backend configuration (there is
# no second file). Each value is overridable by its env var so the same file
# serves local runs and CI/containers alike. Precedence: CLI flag > env var >
# value below.
#
# OpenAI-compatible generation endpoint (Alg-1/2/4/6), addendum D1 line 26.
DEFAULT_BASE_URL: str = os.environ.get(
    "OPENAI_BASE_URL", "https://api.deepseek.com"
)
# NOTE: the API key is a SECRET -- it is NEVER inlined in source. Supply it via
# the ``OPENAI_API_KEY`` env var (or the ``--api-key`` CLI flag). An empty
# default means a key-less run fails fast at the endpoint (with a clear run.py
# warning) instead of shipping a private credential in a public repo.
DEFAULT_API_KEY: str = os.environ.get("OPENAI_API_KEY", "")
# Default model id for EVERY generation / verification LLM call in the pipeline
# (Alg-1 speciation/evolution agents, Alg-2 user/assistant/tool agents, Alg-4
# directive surface, Alg-6 three verifier experts + auxiliary checks). The model
# is served through the OpenAI-compatible client in ``llm_client.py``.
# Source: addendum D1 line 26 ("Default model id: ``deepseek-v4-flash``").
DEFAULT_MODEL: str = os.environ.get("TOOLACE_MODEL", "deepseek-v4-flash")

# Local evaluator model ``M`` used by Alg-3 (Eq. 1 complexity loss). ``M`` is the
# paper's "the LLM to be tuned" (paper.md Sec. 2.2.2 line 80) loaded locally via
# ``transformers`` -- it does NOT route through the OpenAI-compatible API.
# Built-in default per addendum D1.1 line 47 is ``Qwen/Qwen3-0.6B`` (a Hub id
# ``transformers`` downloads on first use, so the repo ships no checkpoint).
# To point at a downloaded local checkpoint instead, set
# ``TOOLACE_EVALUATOR_MODEL`` to its directory (this reproduction was tested
# against a local ``Qwen3.5-0.8B`` checkpoint via that override).
EVALUATOR_MODEL: str = os.environ.get(
    "TOOLACE_EVALUATOR_MODEL",
    "Qwen/Qwen3-0.6B",
)

# Whether the configured OpenAI-compatible endpoint honours server-side ``n`` on
# the chat-completions endpoint. ``None`` means "probe once at first ``n>1``
# request, then cache the result". Many OpenAI-compatible (non-OpenAI) endpoints
# reject or silently ignore server-side ``n``; Alg-2's consistency vote
# (Sec. 2.2.1 line 72) depends on getting ``k`` independent samples, so the
# client falls back to ``k`` sequential single-sample calls when ``n`` is not
# supported.
# Source: addendum D1 lines 24-25 (client contract) + plan Sec. 1 openai note
# (the ``n>1`` fallback is a REQUIRED engineering guard).
LLM_SUPPORTS_N: Optional[bool] = None


# ---------------------------------------------------------------------------
# Alg-1 -- Tool Self-Evolution Synthesis (TSS)
# ---------------------------------------------------------------------------

# Full API-pool size (real + synthesized). The paper states the pool mixes both
# ("incorporating both real and synthesized APIs", Sec. 2.1 line 50); TSS
# therefore synthesizes ``target_api_count - len(real_apis)`` definitions.
# Source: Abstract line 9 ("comprehensive API pool of 26,507 diverse APIs") and
# Table 1 line 21 ("#API 26507").
TARGET_API_COUNT: int = 26507

# Speciation/evolution sampling temperature. The task is open-ended generation
# where diversity is the explicit goal ("diversify the generated APIs",
# Sec. 2.1 line 58); a moderately high temperature is the standard setting for
# diverse open-ended synthesis.
# [INFERRED -- open-ended diverse synthesis, Sec. 2.1 line 58]
TSS_TEMPERATURE: float = 0.8

# FIFO capacity of the API example buffer ("we maintain an API example buffer
# containing various API examples ... Iteratively, we sample an example from the
# buffer", Sec. 2.1 line 58). A bounded FIFO with uniform sampling realizes
# "various API examples" while bounding memory.
# [INFERRED -- bounded realization of the example buffer, Sec. 2.1 line 58]
API_BUFFER_SIZE: int = 512

# Evolution retry bound: re-sample on JSON-Schema validation failure before
# discarding the candidate. Sec. 2.1 line 58 mandates "clear and thorough"
# definitions that must JSON-Schema-validate; a small bounded retry is the
# faithful default that realizes "clear and thorough" while guaranteeing
# termination.
# [INFERRED -- bounded validation retry, Sec. 2.1 line 58]
EVOLUTION_MAX_RETRIES: int = 4

# Speciation recursion depth cap (levels below the domain node). Sec. 2.1
# line 54 says children are "recursively generated at each step" with no cap;
# an uncapped recursion that terminates only when the LLM stops proposing new
# functionalities does not terminate in practice against a chatty model.
# Figure 9 (Appendix A, line 288) shows a shallow entertainment subtree,
# consistent with a small depth.
# [INFERRED -- termination guarantee for recursive speciation, Sec. 2.1 line 54]
MAX_TREE_DEPTH: int = int(os.environ.get("TOOLACE_MAX_TREE_DEPTH", "4"))

# Maximum children per context-tree node (termination guarantee paired with
# ``MAX_TREE_DEPTH``).
# [INFERRED -- termination guarantee for recursive speciation, Sec. 2.1 line 54]
MAX_CHILDREN_PER_NODE: int = int(os.environ.get("TOOLACE_MAX_CHILDREN_PER_NODE", "16"))

# How the selected diversity indicators are applied. The indicators are SELECTED
# programmatically (uniform choice) and then APPLIED either by a second LLM
# rewrite pass (default) -- needed because three of the five indicators
# ("adding new functionalities", "including additional constraints", "updating
# returned results") are semantic operations that cannot be realized by mutating
# a JSON dict -- or programmatically for the two purely structural indicators
# (mutate parameter type, add parameter).
# [INFERRED -- the whole Sec. 2.1 pipeline is agentic, so an LLM rewrite is the
# faithful reading; Sec. 2.1 line 58]
INDICATOR_APPLICATION: str = "llm"

# The five diversity-indicator operations applied to mutate synthesized APIs.
# Verbatim from Sec. 2.1 line 58: "adding new functionalities or parameters,
# including additional constraints, mutating parameter type, and updating
# returned results".
# Source: Sec. 2.1 line 58.
DIVERSITY_INDICATORS: Tuple[str, ...] = (
    "add new functionality",
    "add new parameter",
    "add new constraint",
    "mutate parameter type",
    "update returned result",
)


# ---------------------------------------------------------------------------
# Alg-2 -- Multi-Agent Dialog Generation (SDG)
# ---------------------------------------------------------------------------

# Sampling temperature for the user / assistant / tool agents. The dialog agents
# role-play natural, varied user queries and assistant behaviours; a moderately
# high temperature supports the diversity the pipeline targets ("accurate,
# complex, and diverse", Sec. 1 line 25).
# [INFERRED -- role-play diversity, Sec. 2.2.1 line 72]
SDG_AGENT_TEMPERATURE: float = 0.7

# Consistency-vote count for each assistant action ("each assistant action is
# generated multiple times, and only responses with consistent decisions across
# multiple instances are adopted", Sec. 2.2.1 line 72). The paper gives no count
# or threshold; 3-way with majority (>=2 of 3) agreement is the minimal odd-count
# setting that realizes "consistent decisions across multiple instances".
# [INFERRED -- minimal odd-count majority vote, Sec. 2.2.1 line 72]
N_CONSISTENCY_VOTES: int = 3

# Re-sample rounds for the assistant consistency vote when no majority is
# reached. A small bounded retry handles stochastic disagreement before the
# candidate dialog is discarded.
# [INFERRED -- bounded retry on vote disagreement, Sec. 2.2.1 line 72]
SDG_VOTE_MAX_RETRIES: int = 2

# Dialog loop termination turn count ("until the target turn length is reached",
# Sec. 2.2.1 line 74). The paper gives no value; 8 turns (about 2-3
# user/assistant/tool/summary cycles) yields genuine multi-turn dialogs while
# bounding cost.
# [INFERRED -- multi-turn dialog budget, Sec. 2.2.1 line 74]
TARGET_TURN_LENGTH: int = 8

# Number of API candidates sampled per dialog ("one or more API candidates are
# sampled", Sec. 2.2.1 line 72). Figure 2 confirms the candidate/utilized counts
# are variable knobs; a uniform range realizes "one or more".
# [INFERRED -- uniform "one or more" API candidates, Sec. 2.2.1 line 72]
API_SAMPLE_RANGE: Tuple[int, int] = (1, 5)

# Max sequential tool calls in ONE assistant segment before forcing the closing
# summary. Realizes the multi-step dependent chaining of Algorithm 6 lines 9-10:
# after a tool call the assistant may chain another call that consumes the REAL
# simulated result of the prior call (silent, user does not interject), until it
# chooses ``summarize`` to close the segment. ``single``/``parallel`` cap at 1
# (parallelism = N independent calls in ONE turn via multiple ``tool_calls``,
# not a cross-turn chain); ``dependent`` allows a short chain; ``non_tool_use``
# is 0 (no tools). Sec. 2.2.1 line 70 names the four types but gives no chain
# depth; the cap is a bounded termination guarantee for the dependent chain.
# [INFERRED -- bounded depth of the dependent multi-step chain, Sec. 2.2.1
#  line 70 + Algorithm 6 lines 9-10]
MAX_TOOL_STEPS_PER_SEGMENT: dict = {
    "single": 1,
    "parallel": 1,
    "dependent": 4,
    "non_tool_use": 0,
}


# ---------------------------------------------------------------------------
# Alg-3 -- Data Complexity Evaluation (loss-based, Eq. 1; LOCAL via transformers)
# ---------------------------------------------------------------------------

# Calibration prior size. Sec. 2.2.2 line 100 calls for "a small, prior data set
# that spans various levels of complexity" but gives no size; a few-hundred-
# sample prior stratified over the three complexity correlates the paper names
# (Figure 2) realizes "spans various levels of complexity".
# [INFERRED -- "small prior" realization, Sec. 2.2.2 line 100]
N_CALIB: int = 500

# Reference LOWER-bound quantile: a HIGH quantile (P90) of the loss over the
# MASTERED split. The mastered split lies BELOW the suitable range (Sec. 2.2.2
# line 100: samples the model "has already mastered ... unnecessary for further
# fine-tuning"), so the bound facing the range is the top of that split -- the
# range opens just above almost every already-mastered sample.
# [INFERRED -- bound direction is load-bearing, Sec. 2.2.2 line 100]
Q_LOWER: float = 0.90

# Reference UPPER-bound quantile: a LOW quantile (P10) of the loss over the
# TOO-HARD split. The too-hard split lies ABOVE the suitable range (Sec. 2.2.2
# line 100: "the loss of a data sample remains high after fine-tuning ... too
# complex for the model to learn"), so the bound facing the range is the bottom
# of that split -- the range closes just below almost every unlearnable sample.
# [INFERRED -- bound direction is load-bearing, Sec. 2.2.2 line 100]
Q_UPPER: float = 0.10

# Fraction of the prior defining the too-hard split (top fraction of losses).
# Used by the calibration fine-tune's faithful path (top losses after tuning)
# and by the fallback approximation (top losses on the untuned model).
# [INFERRED -- too-hard split definition, Sec. 2.2.2 line 100]
HARD_SPLIT_FRACTION: float = 0.10

# Fallback quantiles for the degenerate-range guard: when ``lower >= upper``
# (the two splits overlap) or a split is empty, fall back to this (low, high)
# pair over the whole prior set and warn. An ordered non-empty range is required
# for Step C6 to be well-defined.
# [INFERRED -- degenerate-range tie-break, Sec. 2.2.2 line 100]
FALLBACK_RANGE_QUANTILES: Tuple[float, float] = (0.40, 0.85)

# Per-token log-prob clamp: a large negative floor applied to each
# ``log_softmax`` output before averaging in Eq. (1). Sec. 2.2.2 lines 82-86
# define Eq. (1) only as the mean over per-token log-probs and give no -inf
# handling; a finite clamp is the standard guard against a single OOV or
# very-low-probability token dominating the mean.
# [INFERRED -- numerical-stability clamp, Sec. 2.2.2 line 86]
LOGPROB_FLOOR: float = -50.0

# Reduction mode for a multi-turn ``DialogSample`` to the (x, y) pair(s) Eq. (1)
# is defined on. ``token_weighted`` aggregates per assistant-turn losses as
# ``-(sum_j sum_i logp_{j,i}) / (sum_j n_{y_j})``; this keeps the result
# identical to Eq. (1) when there is a single assistant turn and prevents a
# one-token turn from counting as much as a long tool-call turn. The SAME mode
# must be used for calibration (Step C5) and for scoring generated data (Step
# C6), or the bounds are not comparable to the scores.
# Alternatives: ``turn_mean`` (unweighted per-turn mean), ``last_turn`` (score
# only the final assistant turn).
# [INFERRED -- (x, y) reduction for a multi-turn dialog, Sec. 2.2.2 lines 80-86]
COMPLEXITY_REDUCTION: str = "token_weighted"


# ---------------------------------------------------------------------------
# Alg-4 -- Self-Guided Complication (user-agent instruction adjustment)
# ---------------------------------------------------------------------------

# Anti-oscillation damping factor. If the complication direction flips between
# ``more_complex`` and ``simpler`` across two consecutive rounds without the loss
# entering the range, the magnitude of the next directive is halved (a step-size
# cap). Sec. 2.2.3 line 106 gives no anti-oscillation rule; the cap keeps the
# loop converging toward the suitable range.
# [INFERRED -- step-size cap on consecutive flips, Sec. 2.2.3 line 106]
OSCILLATION_DAMPING: float = 0.5

# Loop budget: the number of regenerate-and-rescore rounds attempted for one
# dialog before the loop gives up on steering it. Sec. 2.2.3 line 106 describes
# the adjustment but never bounds the loop; three rounds lets the directive act
# at full strength, then at damped strength, then settle.
# [INFERRED -- bounded complication loop, Sec. 2.2.3 line 106]
MAX_COMPLICATION_ROUNDS: int = 3

# Terminal policy when the loop budget is exhausted: keep the last sample (do
# NOT discard). Sec. 2.2.3 line 106 says the loop STEERS complexity and never
# says out-of-range samples are dropped; Sec. 3.3.2 line 163 corroborates this
# by stratifying the released dataset across the whole complexity spectrum,
# which is only possible if out-of-range samples were retained.
# Alternative: ``drop``.
# [INFERRED -- budget-exhaustion policy, Sec. 2.2.3 line 106 + Sec. 3.3.2 line 163]
ON_BUDGET_EXHAUSTED: str = "keep"


# ---------------------------------------------------------------------------
# Alg-5 -- Rule Verification Layer
# ---------------------------------------------------------------------------

# Necessary fields of an API definition. Sec. B line 296 says an API definition
# must "contain all necessary fields" without enumerating them; the five fields
# here are exactly what Alg-1's ``ApiDef`` schema produces.
# [INFERRED -- necessary-fields set for APIs, Sec. B line 296]
NECESSARY_API_FIELDS: Tuple[str, ...] = (
    "name",
    "description",
    "parameters",
    "required",
    "returns",
)

# Necessary fields of a dialog turn, keyed by role. Assistant turns that call
# tools additionally carry ``tool_calls``; tool turns carry ``tool_responses``.
# The base ``role``/``content`` pair is required for every turn.
# [INFERRED -- necessary-fields families for turns, Sec. B line 296]
NECESSARY_TURN_FIELDS: Tuple[str, ...] = ("role", "content")

# Length threshold for "the assistant's response is too long" (Sec. B line 296,
# "Check if the assistant's response is too long"). Measured in TOKENS of the
# evaluator tokenizer injected into the rule checker (the same ``AutoTokenizer``
# Alg-3 loads for ``M``); when no tokenizer is available, the rule falls back to
# ``len(content) / CHARS_PER_TOKEN`` and logs the approximation.
# [INFERRED -- single-turn length ceiling in tokens, Sec. B line 296]
MAX_RESPONSE_LENGTH: int = 2048

# Characters-per-token fallback ratio for the length rule when no tokenizer is
# injected. 4 chars/token is the standard English-text approximation.
# [INFERRED -- tokenizer-free length approximation, Sec. B line 296]
CHARS_PER_TOKEN: int = 4

# "Invalid characters" set: any code point in the C0/C1 control ranges other
# than tab/newline/carriage-return, plus the Unicode replacement character
# U+FFFD. Rejecting non-printable control characters while keeping the
# whitespace newlines that dialogs naturally contain is the faithful realization
# of "Check for invalid characters in the responses". This constant holds the
# human-readable description; the rule module computes the concrete code-point
# set from it at load time.
# [INFERRED -- invalid-character definition, Sec. B line 296]
INVALID_CHAR_SET: Tuple[str, ...] = (
    "C0_except_tab_lf_cr",
    "C1",
    "UFFFD",
)

# Mixed-language threshold: a response is mixed-language iff >=2 different
# primary scripts each have at least this character share. The threshold catches
# the dialog-contaminating cases the paper targets (e.g. a mostly-English
# response with stray CJK spans).
# [INFERRED -- script-share mixed-language rule, Sec. B line 296]
MIXED_LANG_MIN_SHARE: float = 0.10

# Machine-checkable system-prompt constraints for R4.2 ("Check for format
# conflicts with the requirements defined in the system prompt", Sec. B line
# 296). Because the system prompt is generated by this pipeline, these four are
# exactly the constraints it asserts: (i) tool-list closure -- the system prompt
# enumerates the available APIs; (ii) call-format conformance -- tool calls use
# the exact serialization the system prompt prescribes (JSON object with
# ``name``/``arguments`` keys by default); (iii) declared-language conformance --
# assistant turns match the system prompt's declared response language;
# (iv) no-tool-use declaration -- if no tools are available, no turn carries
# ``tool_calls``.
# [INFERRED -- checkable system-prompt requirements, Sec. B line 296]
SYSTEM_PROMPT_CONSTRAINTS: Tuple[str, ...] = (
    "tool_list_closure",
    "call_format_conformance",
    "declared_language_conformance",
    "no_tool_use_declaration",
)


# ---------------------------------------------------------------------------
# Alg-6 -- Model Verification Layer (LLM-based, three sub-query experts)
# ---------------------------------------------------------------------------

# Expert sampling temperature. The verifier experts make factual binary
# judgments (fabricated? consistent? aligned?); low temperature is the standard
# setting for deterministic, repeatable checking. Sec. 2.3 gives no temperature.
# [INFERRED -- deterministic fact-check temperature, Sec. 2.3 line 124]
VERIFIER_TEMPERATURE: float = 0.2

# Verifier retry bound: re-run an expert on ambiguous or un-parseable output
# before treating the aspect as fail (conservative). Sec. 2.3 line 124 gives no
# retry bound; a small bounded retry handles stochastic LLM parsing failures.
# Bumped 2 -> 3 (4 total attempts) and paired with DeepSeek JSON mode
# (response_format={"type": "json_object"}) on the expert calls: together they
# remove the transient reasoning-model formatting flake that occasionally
# dropped otherwise-good dialogs at Alg-6.
# [INFERRED -- bounded parse-retry, Sec. 2.3 line 124]
VERIFIER_MAX_RETRIES: int = 3

# Verifier aggregation rule: conjunctive. The natural reading of "decompose ...
# into several sub-queries" (Sec. 2.3 line 116) with each aspect acting as a
# filter (each catches errors the others miss) is conjunctive -- a sample must
# pass ALL aspects. Alternatives: ``disjunctive``, ``majority``.
# [INFERRED -- aspect aggregation rule, Sec. 2.3 line 116]
VERIFIER_AGGREGATION: str = "conjunctive"

# Repetition detector n-gram size over whitespace-delimited chunks ("eliminate
# repetitive responses", Sec. 2.3 line 124). Operates on character chunks, not
# model tokens, so the experts need no tokenizer or vocabulary.
# [INFERRED -- character-level repetition threshold, Sec. 2.3 line 124]
REP_NGRAM: int = 8

# Minimum repeat count of a single REP_NGRAM that flags a response as
# repetitive.
# [INFERRED -- character-level repetition threshold, Sec. 2.3 line 124]
REP_MIN_REPEAT: int = 4

# Minimum run of consecutive whitespace-delimited chunks that carry no
# alphanumeric character (punctuation/symbol noise) -- or that contain U+FFFD --
# that flags a response as carrying "meaningless tokens" (Sec. 2.3 line 124).
# [INFERRED -- run-length noise threshold, Sec. 2.3 line 124]
MEANINGLESS_RUN: int = 3


# ---------------------------------------------------------------------------
# PipelineConfig -- bundles the runtime configuration consumed by pipeline.py
# ---------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    """Runtime configuration for the end-to-end ToolACE pipeline driver.

    This dataclass bundles the engine-backend settings (``model``/``base_url``/
    ``api_key``/``supports_n``), the runtime artifact paths, the local evaluator
    checkpoint id, and the optional calibration fine-tune hook (Alg-3 Step C5).
    All paper-silent scalars above remain importable as module-level constants so
    downstream modules read each one directly from ``config``; this object only
    carries configuration that varies per run.
    """

    # OpenAI-compatible generation client (Alg-1/Alg-2/Alg-4/Alg-6). Defaults per
    # addendum D1 line 26; backend creds default to the merged config values so a
    # directly-constructed config works without run.py.
    model: str = DEFAULT_MODEL
    base_url: Optional[str] = DEFAULT_BASE_URL
    api_key: Optional[str] = DEFAULT_API_KEY
    supports_n: Optional[bool] = LLM_SUPPORTS_N

    # Local evaluator model ``M`` for Alg-3 (Eq. 1). Defaults per addendum D1.1
    # line 47. Loaded via transformers, NOT through the OpenAI-compatible client.
    evaluator_model: str = EVALUATOR_MODEL

    # Runtime artifact paths.
    raw_docs_path: Optional[str] = None
    real_apis_path: Optional[str] = None
    api_pool_path: Optional[str] = None
    context_tree_path: Optional[str] = None
    out_path: Optional[str] = None

    # Optional calibration fine-tune hook for Alg-3 Step C5. When supplied, the
    # faithful path briefly fine-tunes a copy of ``M`` on the prior dataset to
    # identify the "remains high after fine-tuning" too-hard split (Sec. 2.2.2
    # line 100). When ``None``, the documented [APPROXIMATION] fallback
    # substitutes a pre-fine-tuning quantile. Calibration-finetune hyper-
    # parameters are [UNRESOLVED] in the paper; the hook signature is fixed here
    # so the pipeline can wire a concrete learner without reshaping the call.
    # Signature: finetune_fn(model, dataset) -> model (a fine-tuned copy of
    # ``model``).
    finetune_fn: Optional[Callable[[Any, Any], Any]] = None

    # Pool-size override for the synthesis target (Sec. 2.1 line 50). Defaults
    # to the full target (Abstract line 9 / Table 1 line 21).
    target_api_count: int = TARGET_API_COUNT

    # Frozen temperatures / budgets are exposed on the config only so a run
    # manifest can record them; downstream modules still read the authoritative
    # module-level constants directly (so this field stays a passive record and
    # never diverges from the real values). Kept as a dict to avoid duplicating
    # the constant names as dataclass fields.
    run_manifest: dict = field(default_factory=dict)
