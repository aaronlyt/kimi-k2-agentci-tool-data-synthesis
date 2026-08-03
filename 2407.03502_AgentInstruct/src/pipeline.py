"""End-to-end AgentInstruct run pipeline: config -> SDK wiring -> registry -> run.

This module is the user-facing "pipeline" layer that sits on top of the METHOD
modules (``src.orchestrator`` / ``src.skills.*`` / ``src.flows.*``) and wires
them to a concrete teacher LLM described by ``config.local.py``. It is the
backing library for the ``run.py`` CLI; both the docstring of this module and
the CLI flag set are kept in sync.

Three responsibilities (each maps to one public function):

1. **LLM config** (:func:`load_llm_config`) -- read ``config.local.py``
   (``DEFAULT_MODEL`` / ``DEFAULT_API_KEY`` / ``DEFAULT_BASE_URL``) from the
   project root, with environment-variable overrides
   (``AGENTINSTRUCT_MODEL`` / ``AGENTINSTRUCT_API_KEY`` /
   ``AGENTINSTRUCT_BASE_URL``) and explicit kwargs taking precedence. The
   file is a LOCAL, non-distributed carrier of a secret key (per its own
   docstring); it is read best-effort and never committed.

2. **Backend wiring** (:func:`configure_backend`) -- builds ONE shared
   :class:`src.llm_client.Backend` (a single ``openai.OpenAI`` client + model
   id) from the config. The framework runs on the plain Chat Completions API
   (``chat.completions.create``, the same call DeepSeek documents for tool use:
   https://api-docs.deepseek.com/guides/tool_calls/) -- there is **no** OpenAI
   Agents SDK. That ``Backend`` is threaded into every ``build_*_skill`` builder;
   :func:`src.llm_client.resolve_backend` receives it as an already-built
   ``Backend`` and returns it unchanged, so every agent reuses the one shared
   client rather than rebuilding one per agent.

3. **Skill registry + end-to-end run** (:func:`build_registry`,
   :func:`run_skill`) -- build the 3 case-study skill registry (Alg-14: 3
   wired + 14 user-extensible) and drive one skill's Figure-2 loop (Alg-5)
   over a seed collection, returning JSON-serializable instruction dicts.

This module adds NO new method behavior: every algorithmic step is delegated
to the existing METHOD modules. It only configures the LLM substrate and
orchestrates a run.
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Union

from src.orchestrator import (
    AgentInstructOrchestrator,
    SkillRegistry,
    build_default_registry,
)
from src.types import Instruction, Seed


# --------------------------------------------------------------------------- #
# Constants                                                                   #
# --------------------------------------------------------------------------- #

# The 3 skills wired concretely by build_default_registry (Alg-14, §2 lines
# 80-85). The other 14 Table-1 skills are [UNRESOLVED] and left for the user
# to register via SkillRegistry.register.
WIRED_SKILLS: tuple[str, ...] = ("Reading Comprehension", "Text Modification", "Tool Use")


# --------------------------------------------------------------------------- #
# 1. LLM config from config.local.py (+ env / kwarg overrides)                #
# --------------------------------------------------------------------------- #


@dataclass
class LLMConfig:
    """Resolved teacher-LLM configuration.

    Attributes:
        model: The model id (e.g. ``"deepseek-v4-flash"``; defaults to
            ``"gpt-4"`` per §1 line 27 when nothing is configured).
        api_key: Optional provider API key. ``None`` means "let the ``openai``
            client read ``OPENAI_API_KEY`` from env" (the default-provider path).
        base_url: Optional OpenAI-compatible base URL. ``None`` means the
            default OpenAI endpoint.
    """

    model: str
    api_key: Union[str, None] = None
    base_url: Union[str, None] = None


def _project_root() -> Path:
    """The directory containing ``src/`` (parent of this file)."""
    return Path(__file__).resolve().parent.parent


def _read_config_local_py(path: Path) -> dict[str, Any]:
    """Best-effort read of ``config.local.py`` into a plain dict.

    ``config.local.py`` has a dotted filename (``config.local.py``) and so is
    not importable as a normal module; it is loaded with
    :func:`importlib.util.spec_from_file_location` instead. Only the three
    documented names (``DEFAULT_MODEL`` / ``DEFAULT_API_KEY`` /
    ``DEFAULT_BASE_URL``) are extracted. Any error (missing file, syntax
    error, missing names) yields an empty dict -- the caller falls back to
    env / kwargs.
    """
    if not path.is_file():
        return {}
    try:
        spec = importlib.util.spec_from_file_location("_agentinstruct_config_local", path)
        if spec is None or spec.loader is None:
            return {}
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  # noqa: S301 -- trusted local config file
    except Exception:
        return {}
    return {
        "model": getattr(module, "DEFAULT_MODEL", None),
        "api_key": getattr(module, "DEFAULT_API_KEY", None),
        "base_url": getattr(module, "DEFAULT_BASE_URL", None),
    }


def load_llm_config(
    *,
    model: Union[str, None] = None,
    api_key: Union[str, None] = None,
    base_url: Union[str, None] = None,
) -> LLMConfig:
    """Resolve the teacher-LLM config from ``config.local.py`` with overrides.

    Precedence (highest first):

      1. explicit kwargs (``model`` / ``api_key`` / ``base_url``);
      2. env vars ``AGENTINSTRUCT_MODEL`` / ``AGENTINSTRUCT_API_KEY`` /
         ``AGENTINSTRUCT_BASE_URL``;
      3. ``config.local.py`` at the project root (``DEFAULT_MODEL`` /
         ``DEFAULT_API_KEY`` / ``DEFAULT_BASE_URL``);
      4. ``src.llm_client.DEFAULT_MODEL`` (``"gpt-4"``, §1 line 27) for the
         model only -- there is no key / base_url fallback, so the
         default-provider path then reads ``OPENAI_API_KEY`` from env.

    ``config.local.py`` is read best-effort: if it is absent or unreadable the
    function silently falls back to env / kwargs (no raise).
    """
    # 3. config.local.py
    file_cfg = _read_config_local_py(_project_root() / "config.local.py")

    # 2. env
    env_model = os.environ.get("AGENTINSTRUCT_MODEL")
    env_key = os.environ.get("AGENTINSTRUCT_API_KEY")
    env_base = os.environ.get("AGENTINSTRUCT_BASE_URL")

    # 4. src.llm_client.DEFAULT_MODEL (gpt-4, §1 line 27) as the model floor.
    from src.llm_client import DEFAULT_MODEL as SDK_DEFAULT_MODEL

    resolved_model = model or env_model or file_cfg.get("model") or SDK_DEFAULT_MODEL
    resolved_key = api_key or env_key or file_cfg.get("api_key")
    resolved_base = base_url or env_base or file_cfg.get("base_url")
    return LLMConfig(model=resolved_model, api_key=resolved_key, base_url=resolved_base)


# --------------------------------------------------------------------------- #
# 2. Backend wiring (one shared openai.OpenAI client + model id)             #
# --------------------------------------------------------------------------- #


def configure_backend(config: LLMConfig):
    """Build ONE shared Chat-Completions backend from ``config``.

    The framework runs on the plain ``openai`` client's
    ``chat.completions.create`` API (the same call DeepSeek documents,
    https://api-docs.deepseek.com/guides/tool_calls/) — there is **no** OpenAI
    Agents SDK. This builds a single :class:`src.llm_client.Backend` (one
    ``openai.OpenAI`` client + model id) and returns it; that ``Backend`` is
    threaded as ``model=`` into :func:`build_registry` / :func:`run_skill` and
    reused by every agent (via :func:`src.llm_client.resolve_backend`, which
    returns an already-built ``Backend`` unchanged), so a single client is
    shared rather than rebuilt per agent.

    * **Custom provider** (``config.api_key`` or ``config.base_url`` set — the
      DeepSeek default in ``config.local.py``): the ``openai.OpenAI`` client
      targets that ``base_url`` / key.
    * **Default provider** (neither set): the client reads ``OPENAI_API_KEY``
      from the environment; no key/url is hard-wired.

    Args:
        config: The resolved :class:`LLMConfig`.

    Returns:
        A :class:`src.llm_client.Backend` (shared ``openai.OpenAI`` client +
        model id).
    """
    from src.llm_client import resolve_backend

    return resolve_backend(
        config.model, api_key=config.api_key, base_url=config.base_url
    )


# --------------------------------------------------------------------------- #
# 3. Skill registry + end-to-end run                                          #
# --------------------------------------------------------------------------- #


def build_registry(
    model,
    *,
    strategy: str = "retrieval",
    search_api_tool=None,
    max_turns: Union[int, None] = None,
) -> SkillRegistry:
    """Build the 3-skill registry (thin pass-through to
    :func:`src.orchestrator.build_default_registry`).

    Realizes the Alg-14 "3 wired + 14 extensible" structure: returns a
    :class:`~src.orchestrator.SkillRegistry` with "Reading Comprehension",
    "Text Modification", and "Tool Use" registered under their Table-1 names.
    No ``api_key`` / ``base_url`` is threaded here -- the provider is already
    wired into the shared :class:`src.llm_client.Backend` by
    :func:`configure_backend`, and :func:`src.llm_client.resolve_backend` returns
    that ``Backend`` unchanged (one shared client, not one per agent).

    Args:
        model: The shared :class:`src.llm_client.Backend` from
            :func:`configure_backend`.
        strategy: Tool-Use API-expansion strategy -- ``"retrieval"`` (strategy
            1, §2.3 line 193) or ``"hypothesize"`` (strategy 2). ``"retrieval"``
            without ``search_api_tool`` falls back to ``"hypothesize"`` inside
            :func:`src.skills.tool_use.build_tooluse_skill`.
        search_api_tool: Optional search :class:`src.llm_client.ToolDef` for
            Tool-Use strategy 1.

    Returns:
        A :class:`SkillRegistry` with the 3 case-study skills registered.
    """
    return build_default_registry(
        model,
        search_api_tool=search_api_tool,
        strategy=strategy,
        max_turns=max_turns,
    )


def instruction_to_dict(inst: Instruction) -> dict:
    """Convert an :class:`Instruction` to a JSON-serializable dict.

    Handles the paper-silent ``refined_from`` provenance key (a nested
    ``Instruction`` inside refined payloads emitted by the Refinement Flow,
    Alg-4) recursively. All other payload values are passed through unchanged
    (they are already JSON primitives / dicts / lists).
    """
    payload: dict = {}
    for key, value in inst.payload.items():
        payload[key] = (
            instruction_to_dict(value) if isinstance(value, Instruction) else value
        )
    return {"skill": inst.skill, "category": inst.category, "payload": payload}


def run_skill(
    skill_name: str,
    seeds: Iterable[Seed],
    *,
    model,
    strategy: str = "retrieval",
    search_api_tool=None,
    max_turns: Union[int, None] = None,
) -> dict:
    """Run one skill's Figure-2 loop (Alg-5) over ``seeds`` end-to-end.

    Builds the 3-skill registry ONCE (so ``"all"`` does not rebuild it per
    skill), then drives the requested skill(s) through the orchestrator and
    serializes the resulting :class:`~src.types.Instruction` list to JSON-safe
    dicts.

    Args:
        skill_name: A Table-1 skill name registered by :func:`build_registry`
            (one of :data:`WIRED_SKILLS`), or the literal ``"all"`` to run all
            3 wired skills over the SAME seed collection.
        seeds: The seed collection (§2 line 53).
        model: The resolved teacher :class:`src.llm_client.Backend` from :func:`configure_backend`.
        strategy: Tool-Use API-expansion strategy (§2.3 line 193).
        search_api_tool: Optional search :class:`src.llm_client.ToolDef` for
            Tool-Use strategy 1.

    Returns:
        For a single skill, a dict::

            {"skill", "strategy", "num_seeds", "num_instructions",
             "instructions": [<instruction_to_dict>, ...]}

        For ``skill_name == "all"``, a dict ``{"runs": [<single-skill dict>,
        ...]}`` (one entry per wired skill, in :data:`WIRED_SKILLS` order).
        The three skills expect different seed kinds (RC / Text-Modification
        consume documents; Tool-Use consumes code snippets or API-description
        JSON, §2.3 line 193), so running all three over ONE shared seed
        collection is **best-effort per skill**: a skill whose
        content-transformation rejects the seed kind (e.g. Tool-Use on a prose
        passage) yields a ``{"skill", "error": "..."}`` entry instead of
        aborting the whole batch. A single-skill run is NOT best-effort -- it
        raises (the caller asked for that specific skill and wants the error).

    Raises:
        KeyError: if ``skill_name`` is not ``"all"`` and is not one of the
            registered skills (the 14 unwired Table-1 skills raise here --
            register them first via :meth:`SkillRegistry.register`).
        Exception: any failure from a single-skill run (content
            transformation / seed instruction / refinement / response
            generation) is propagated. (``"all"`` runs capture the same
            failures per-skill instead.)
    """
    seed_list = list(seeds)
    targets: list[str]
    if skill_name == "all":
        targets = list(WIRED_SKILLS)
    else:
        targets = [skill_name]

    registry = build_registry(
        model,
        strategy=strategy,
        search_api_tool=search_api_tool,
        max_turns=max_turns,
    )

    def _run_one(name: str) -> dict:
        flows = registry.get(name)  # KeyError if not wired -- propagated.
        instructions = AgentInstructOrchestrator(flows).run(seed_list)
        items = [instruction_to_dict(inst) for inst in instructions]
        return {
            "skill": name,
            "strategy": strategy,
            "num_seeds": len(seed_list),
            "num_instructions": len(items),
            "instructions": items,
        }

    if len(targets) == 1:
        # Single-skill run: strict -- surface failures to the caller.
        return _run_one(targets[0])

    # "all": best-effort per skill so one rejection does not abort the batch.
    runs: list[dict] = []
    for name in targets:
        try:
            runs.append(_run_one(name))
        except Exception as exc:  # noqa: BLE001 -- best-effort; reported per skill
            runs.append({"skill": name, "error": f"{type(exc).__name__}: {exc}"})
    return {"runs": runs}


# --------------------------------------------------------------------------- #
# Seed construction (shared by run.py and direct callers)                     #
# --------------------------------------------------------------------------- #


def read_seeds(
    *,
    text: Union[str, None] = None,
    file_path: Union[str, None] = None,
    kind: str = "text",
) -> list[Seed]:
    """Build a seed list from inline ``text`` and/or a ``file_path``.

    * ``text`` (if given and non-blank) becomes ONE seed.
    * ``file_path`` (if given; ``"-"`` reads stdin):
        * ``kind == "code"`` -- the whole file is ONE seed (a source-code
          snippet / API description, §2.3 line 193).
        * ``kind == "text"`` -- the file is split into seeds on blank-line
          paragraph boundaries (one document per block), so a single file can
          seed multiple documents.

    Args:
        text: Optional inline seed text.
        file_path: Optional path to a seed file (``"-"`` = stdin).
        kind: ``"text"`` or ``"code"`` (§1 line 25); applied to every seed.

    Returns:
        A list of :class:`~src.types.Seed` objects (possibly empty if neither
        source yields content).
    """
    seeds: list[Seed] = []
    if text is not None and text.strip():
        seeds.append(Seed(text=text, kind=kind))

    if file_path is not None:
        if file_path == "-":
            content = sys.stdin.read()
        else:
            content = Path(file_path).read_text(encoding="utf-8")
        if kind == "code":
            if content.strip():
                seeds.append(Seed(text=content, kind="code"))
        else:
            # Split on blank lines (one or more empty lines).
            blocks = [b.strip() for b in re.split(r"\n\s*\n", content) if b.strip()]
            seeds.extend(Seed(text=b, kind="text") for b in blocks)

    return seeds
