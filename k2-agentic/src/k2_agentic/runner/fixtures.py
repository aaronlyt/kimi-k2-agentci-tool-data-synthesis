"""Tiny in-process fixtures for the smoke run.

* :class:`FakeK8sSandbox` — an inert :class:`~k2_agentic.stage3.real_sandbox.K8sSandboxLike`
  injected because ``PipelineDeps.k8s_sandbox`` is a required field, but never
  called (this run's tasks are non-coding/SWE → routed through
  ``WorldModelSimulator``).
* :func:`load_seed` — read the seed JSON (``api_docs`` + ``github_repos``) that
  feeds Alg-4 ``build_context_tree``. The seed data lives in a file —
  ``src/sample_seed.json`` by default, or any path passed via ``--seed`` — NOT
  hardcoded here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from k2_agentic.stage3.real_sandbox import SandboxResult


class FakeK8sSandbox:
    """Inert K8s sandbox stand-in (satisfies ``K8sSandboxLike``; never called)."""

    def run(self, code: str, tests: Any) -> SandboxResult:
        return SandboxResult(pass_rate=0.0, stdout="", passed=False)


def load_seed(seed_path: str | Path) -> dict[str, list[str]]:
    """Read the seed JSON and return ``{"api_docs": [...], "github_repos": [...]}``.

    Accepted schema::

        {"api_docs": ["<doc>", ...], "github_repos": ["<repo>", ...]}

    A bare JSON array of strings is also accepted (treated as ``api_docs``).
    Missing keys default to empty lists, so Alg-3 (``github_repos``) is inert
    when omitted.
    """
    path = Path(seed_path)
    if not path.exists():
        raise SystemExit(
            f"Seed file not found: {seed_path}. Expected schema "
            '{"api_docs": [...], "github_repos": [...]}; create one or pass '
            "--seed <path>."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        docs: list[str] = [str(d) for d in data]
        repos: list[str] = []
    elif isinstance(data, dict):
        docs = [str(d) for d in data.get("api_docs", [])]
        repos = [str(r) for r in data.get("github_repos", [])]
    else:
        docs, repos = [], []
    return {"api_docs": docs, "github_repos": repos}


__all__ = ["FakeK8sSandbox", "load_seed"]
