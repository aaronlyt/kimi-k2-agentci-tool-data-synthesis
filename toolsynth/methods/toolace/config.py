"""ToolACEConfig -- per-run knobs on the toolsynth :class:`MethodConfig`.

Port of the legacy ``PipelineConfig`` dataclass (``ToolACE/src/toolace/
config.py``): the engine-backend settings now live on the inherited
``llm`` :class:`~toolsynth.core.config.LLMSettings` block (``model`` /
``base_url`` / ``api_key``) plus the ``supports_n`` field below, and the
runtime artifact paths / evaluator checkpoint / calibration fine-tune hook /
pool-size override are declared fields here. The frozen ``[INFERRED]``
hyperparameter scalars stay in the method-local :mod:`.constants` (verbatim
values + provenance + ``TOOLACE_*`` env overrides).

The LLM endpoint coordinates resolve through the framework precedence (env
``OPENAI_API_KEY`` / ``OPENAI_BASE_URL`` / ``TOOLSYNTH_MODEL`` >
``config.local.py`` > defaults; see ``toolsynth.core.config``). The local
evaluator ``M`` keeps its own historical env override (``TOOLACE_EVALUATOR_
MODEL``) because it is a LOCAL transformers checkpoint, not an API endpoint.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import Field

from toolsynth.core.config import MethodConfig

from . import constants


class ToolACEConfig(MethodConfig):
    """Configuration for the ToolACE method (arXiv 2509.01670).

    Field defaults reproduce the legacy ``run.py`` CLI defaults (see
    ``ToolACE/src/toolace/run.py``): evaluator ``Qwen/Qwen3-0.6B``, the
    26,507-API TSS target, 25,000 dialogs, output ``toolace_dataset.jsonl``.
    """

    method = "toolace"

    # Whether the configured OpenAI-compatible endpoint honours server-side
    # ``n`` on the chat-completions endpoint. ``None`` means "probe once at
    # first ``n>1`` request, then cache the result" (the framework client's
    # ``chat_n`` probe + sequential fallback realizes Alg-2's consistency vote
    # either way). Source: addendum D1 lines 24-25 + plan Sec. 1 openai note.
    supports_n: Optional[bool] = None

    # Local evaluator model ``M`` for Alg-3 (Eq. 1). Defaults per addendum
    # D1.1 line 47; env override TOOLACE_EVALUATOR_MODEL (see constants).
    evaluator_model: str = constants.EVALUATOR_MODEL

    # Runtime artifact paths (legacy PipelineConfig fields).
    api_pool_path: Optional[Path] = None
    raw_docs_path: Optional[Path] = None
    real_apis_path: Optional[Path] = None
    prior_path: Optional[Path] = None
    out: Path = Path("toolace_dataset.jsonl")

    # Pool-size override for the synthesis target (Sec. 2.1 line 50). Defaults
    # to the full target (Abstract line 9 / Table 1 line 21).
    target_api_count: int = constants.TARGET_API_COUNT

    # Per-run target dialog count. The paper's released dataset size is an
    # experiment-scope artifact (Sec. 3 / Table 5) and is out of scope; the
    # legacy driver default was 25,000 ([INFERRED -- method-only scope, Sec. 2]).
    n_dialogs: int = 25_000

    # Optional calibration fine-tune hook for Alg-3 Step C5. When supplied, the
    # faithful path briefly fine-tunes a copy of ``M`` on the prior dataset to
    # identify the "remains high after fine-tuning" too-hard split (Sec. 2.2.2
    # line 100). When ``None``, the documented [APPROXIMATION] fallback
    # substitutes a pre-fine-tuning quantile. Calibration-finetune hyper-
    # parameters are [UNRESOLVED] in the paper; the hook signature is fixed here
    # so the pipeline can wire a concrete learner without reshaping the call.
    # Signature: finetune_fn(model, dataset) -> model (a fine-tuned copy).
    finetune_fn: Optional[Callable[[Any, Any], Any]] = Field(default=None, exclude=True)
