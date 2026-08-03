"""Command-line entry point for the end-to-end ToolACE pipeline.

This module is a thin RUNTIME SHELL over :class:`toolace.pipeline.ToolACEPipeline`:
it parses CLI flags + environment variables into a :class:`PipelineConfig`,
loads the optional inputs the driver accepts (cached API pool, raw docs for TSS,
a real-APIs pool, an Alg-3 calibration prior), constructs the driver, and calls
:meth:`ToolACEPipeline.run`. It realizes no ``Alg-X`` itself -- the
orchestration and every algorithm live in ``pipeline.py`` / ``tss`` / ``sdg`` /
``dlv``; this module only wires a run.

Run it as a module from the ``papers/ToolACE`` directory::

    PYTHONPATH=src python -m toolace --api-pool pool.json --out dataset.jsonl

Engine backends (authoritative per addendum D1 / D1.1):

* every generation / verification LLM call (Alg-1 / Alg-2 / Alg-4 / Alg-6) goes
  through the OpenAI-compatible client (default ``deepseek-v4-flash``); supply
  ``--base-url`` / ``--api-key`` (or ``OPENAI_BASE_URL`` / ``OPENAI_API_KEY``);
* Alg-3's Eq. (1) complexity loss is computed by the LOCAL ``transformers``
  evaluator (default ``Qwen/Qwen3-0.6B``), downloaded by ``transformers`` on
  first use -- it does NOT use the OpenAI-compatible endpoint.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from typing import Optional

from .api_pool_io import load_api_pool
from .config import (
    DEFAULT_API_KEY,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    EVALUATOR_MODEL,
    PipelineConfig,
    TARGET_API_COUNT,
)
from .pipeline import ToolACEPipeline, _DEFAULT_N_DIALOGS
from .schemas import ApiDef, DialogSample

logger = logging.getLogger("toolace.run")

# Environment-variable names for the OpenAI-compatible generation endpoint
# (addendum D1 lines 24-25: base_url + api_key are configurable). The ``openai``
# SDK reads ``OPENAI_API_KEY`` itself; we read both so the run module can warn
# early when no key is configured.
_ENV_API_KEY = "OPENAI_API_KEY"
_ENV_BASE_URL = "OPENAI_BASE_URL"
_ENV_MODEL = "TOOLACE_MODEL"

# Local evaluator checkpoint override (Alg-3, addendum D1.1). The evaluator is
# NOT the OpenAI-compatible endpoint -- it is a LOCAL transformers model -- so it
# gets its own env var instead of sharing the generation-client ones.
_ENV_EVALUATOR_MODEL = "TOOLACE_EVALUATOR_MODEL"

_DEFAULT_OUT = "toolace_dataset.jsonl"


# ---------------------------------------------------------------------------
# Input loaders
# ---------------------------------------------------------------------------


def _load_raw_docs(path: str) -> list[str]:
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
        f"--raw-docs file at {path!r} must be a JSON list of strings or plain "
        f"text; got {type(data).__name__}"
    )


def _load_real_apis(path: str) -> list[ApiDef]:
    """Load an OPTIONAL real-APIs pool (Sec. 2.1 line 50) from a JSON list file.

    When supplied, these are admitted directly into the pool AND seed the
    Evolution example buffer (Sec. 2.1 line 58). When omitted, TSS
    self-bootstraps the buffer from ``raw_docs`` alone (Step S1.5, Sec. 2.1
    line 27). Either way they are NOT the TSS Speciation seed -- that is the
    pretraining-derived ``raw_docs`` (Sec. 2.1 line 54).
    """
    return load_api_pool(path)


def _load_prior(path: str) -> list[DialogSample]:
    """Load the Alg-3 calibration prior (Sec. 2.2.2 line 100) from JSONL.

    Each non-empty line is one :meth:`DialogSample.to_json` object -- the same
    format :meth:`ToolACEPipeline._persist` writes, so a previous run's output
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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the ``toolace`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="toolace",
        description=(
            "Run the ToolACE synthetic tool-calling data-generation pipeline "
            "(TSS -> SDG -> DLV). See README.md for the engine split and the "
            "six algorithms."
        ),
    )

    # Backend defaults: env var > value in config.py (CLI flag wins all). There
    # is no config.local.py -- config.py is the single source of truth.
    # --- Engine backends (addendum D1 / D1.1) ---
    eng = parser.add_argument_group("engine backends")
    eng.add_argument(
        "--model",
        default=os.environ.get(_ENV_MODEL, DEFAULT_MODEL),
        help=f"OpenAI-compatible generation model id (default: {DEFAULT_MODEL}; "
        f"env: {_ENV_MODEL}).",
    )
    eng.add_argument(
        "--base-url",
        default=os.environ.get(_ENV_BASE_URL, DEFAULT_BASE_URL),
        help=f"OpenAI-compatible endpoint base URL (default: {DEFAULT_BASE_URL}; "
        f"env: {_ENV_BASE_URL}).",
    )
    eng.add_argument(
        "--api-key",
        default=os.environ.get(_ENV_API_KEY, DEFAULT_API_KEY),
        help="API key for the endpoint (env: OPENAI_API_KEY; no key is stored "
        "in source).",
    )
    eng.add_argument(
        "--supports-n",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Whether the endpoint honours server-side n on chat-completions "
        "(Alg-2's consistency vote needs k samples). Omit to auto-probe.",
    )
    eng.add_argument(
        "--evaluator-model",
        default=os.environ.get(_ENV_EVALUATOR_MODEL, EVALUATOR_MODEL),
        help=f"LOCAL transformers evaluator M for Alg-3 Eq. 1 (default: "
        f"{EVALUATOR_MODEL}; env: {_ENV_EVALUATOR_MODEL}). A local checkpoint "
        f"path or Hub id; does NOT use the OpenAI-compatible endpoint.",
    )

    # --- Inputs ---
    inputs = parser.add_argument_group("inputs")
    inputs.add_argument(
        "--api-pool",
        help="Path to a cached API pool (JSON list). When set, TSS is skipped "
        "and the pool is loaded directly as Alg-2's input.",
    )
    inputs.add_argument(
        "--raw-docs",
        help="Path to raw API documents for TSS Speciation (Sec. 2.1 line 54): "
        "a JSON list of strings or plain text.",
    )
    inputs.add_argument(
        "--real-apis",
        help="OPTIONAL auxiliary: path to a real-APIs pool (JSON list) admitted "
        "into the pool + Evolution buffer on top of TSS synthesis. The paper's "
        "main flow is PURE synthesis from --raw-docs (real APIs are mentioned "
        "only in passing, Sec. 2.1 line 50, with no method or split), so this "
        "is NOT needed for a faithful run. NOT the TSS Speciation seed.",
    )
    inputs.add_argument(
        "--prior",
        help="Path to an Alg-3 calibration prior (JSONL of DialogSample). When "
        "omitted, the fallback complexity range is used.",
    )
    inputs.add_argument(
        "--target-api-count",
        type=int,
        default=TARGET_API_COUNT,
        help=f"TSS synthesis target pool size (default: {TARGET_API_COUNT}).",
    )

    # --- Run ---
    run = parser.add_argument_group("run")
    run.add_argument(
        "--n-dialogs",
        type=int,
        default=_DEFAULT_N_DIALOGS,
        help=f"Target number of dialogs to generate and verify (default: "
        f"{_DEFAULT_N_DIALOGS}).",
    )
    run.add_argument(
        "--out",
        default=_DEFAULT_OUT,
        help=f"Output JSONL path for the verified dataset (default: "
        f"{_DEFAULT_OUT}).",
    )
    run.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed for reproducible dialog-type sampling (default: random).",
    )
    run.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """Parse args, build the config, load inputs, and run the pipeline."""
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    # Silence the per-request HTTP chatter from the underlying clients
    # (httpx emits "HTTP Request: POST ... 200 OK" at INFO; httpcore -- the
    # transport httpx sits on -- emits connect/headers/body traces at DEBUG)
    # so DEBUG logs surface the ALGORITHM internals (verdicts, generated
    # dialogue) instead of one stack of lines per API call. Warnings / errors
    # are still shown.
    for _noisy in ("httpx", "httpcore", "openai", "openai._base_client", "urllib3"):
        logging.getLogger(_noisy).setLevel(logging.WARNING)

    # Fail fast with a clear message if the run cannot source an API pool:
    # ToolACEPipeline._resolve_api_pool needs either a cached pool or
    # (raw_docs | real_apis).
    if not args.api_pool and not args.raw_docs and not args.real_apis:
        parser.error(
            "no API-pool source: supply at least one of --api-pool (cached), "
            "--raw-docs, or --real-apis. See README.md."
        )
    if not args.api_key:
        logger.warning(
            "no API key found (--api-key or %s); the OpenAI-compatible endpoint "
            "will reject generation calls.",
            _ENV_API_KEY,
        )

    cfg = PipelineConfig(
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        supports_n=args.supports_n,
        evaluator_model=args.evaluator_model,
        api_pool_path=args.api_pool,
        out_path=args.out,
        target_api_count=args.target_api_count,
    )

    raw_docs = _load_raw_docs(args.raw_docs) if args.raw_docs else None
    real_apis = _load_real_apis(args.real_apis) if args.real_apis else []
    prior = _load_prior(args.prior) if args.prior else None

    logger.info(
        "ToolACE pipeline starting: model=%s evaluator=%s n_dialogs=%d out=%s",
        cfg.model, cfg.evaluator_model, args.n_dialogs, cfg.out_path,
    )

    pipeline = ToolACEPipeline(cfg)
    if args.seed is not None:
        # Seed the dialog-type sampler for reproducibility. The driver owns the
        # only RNG in the pipeline (self.rng); assigning it here needs no change
        # to ToolACEPipeline itself.
        pipeline.rng = random.Random(args.seed)
        logger.info("seeded RNG with %d", args.seed)

    verified = pipeline.run(
        n_dialogs=args.n_dialogs,
        raw_docs=raw_docs or [],
        real_apis=real_apis,
        prior_dataset=prior,
    )

    logger.info(
        "done: %d verified dialogs persisted to %s (HUMAN-EXPERT OVERSIGHT PASS "
        "PENDING, Sec. 2.3 line 110).",
        len(verified), cfg.out_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
