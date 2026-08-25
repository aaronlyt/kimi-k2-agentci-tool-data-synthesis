"""Golden equivalence: new AgentInstructPipeline vs the legacy implementation.

Two scenarios, both against content-matched scripted clients (the SAME logical
script drives the old raw-``openai`` surface and the new ``BaseLLMClient``
surface; matching = first script entry whose ``match`` substring appears in
the LAST message content wins):

* **Text Modification (old vs new)** — the simplest flow chain (identity
  content transformation → one taxonomy agent → one Suggester-Editor pair), so
  the legacy in-process run is practical. The legacy directory is imported via
  a sys.path shim (``2407.03502_AgentInstruct`` → top-level ``src`` package,
  exactly how ``run.py`` imports it) and purged afterwards; the result dicts
  and the emitted JSON must match exactly. ``random.Random`` is patched to a
  fixed-seed subclass for the run so both sides pick the same taxonomy agent
  (the flows' "randomly picks one" RNG, §2.2 line 183, is otherwise unseeded).
* **Tool Use (new vs fixture)** — driving the legacy tool-use path through the
  SDK-shaped fake is disproportionate (the ApiOutputSimulator /
  verification-regeneration path issues ~50 scripted calls with overlapping
  match keys), so the new run is golden-tested against the committed fixture
  ``agent_instruct_tool_use.json`` (strategy "hypothesize", one code seed,
  max_turns=2, limit=2).

After the legacy directory is deleted, the fixture files keep guarding the new
implementation's behavior (the same pattern as test_self_instruct_golden.py).
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
LEGACY_ROOT = REPO / "2407.03502_AgentInstruct"
FIXTURE_TEXTMOD = Path(__file__).parent / "agent_instruct_text_modification.json"
FIXTURE_TOOLUSE = Path(__file__).parent / "agent_instruct_tool_use.json"

#: One inline text seed (§1 line 25 "raw documents as input").
SEED_TEXT = "The quick brown fox jumps over the lazy dog."

#: One inline code seed for Tool Use (§2.3 line 193 source-code snippet).
CODE_SEED = (
    "class Priority(str, Enum):\n"
    '    LOW = "low"\n'
    "\n"
    "\n"
    "def create_task(title: str, project_id: str) -> Task:\n"
    '    """Create a new task in the Acme task service."""\n'
    "    ...\n"
)


# --------------------------------------------------------------------------- #
# The shared logical scripts (first-match-wins on the last message content)    #
# --------------------------------------------------------------------------- #


def _textmod_script() -> list[dict]:
    """Text Modification: 1 taxonomy call → 2 instructions, each refined once."""
    return [
        # Editor prompts (contain both the current instruction and the
        # suggestion text; ordered before the Suggester entries on purpose).
        {
            "match": "make it rhyme",
            "content": "Rewrite the sentence in passive voice, rhyming with 'dog'.",
        },
        {
            "match": "use formal register",
            "content": "Translate the sentence into formal French.",
        },
        # Suggester prompts (contain the instruction text as the discriminator).
        {
            "match": "passive voice",
            "content": "Suggestion 1: make it rhyme.",
        },
        {
            "match": "into French",
            "content": "Suggestion 1: use formal register.",
        },
        # Taxonomy agent call (last message = the raw seed text).
        {
            "match": "quick brown fox",
            "content": (
                "1. Rewrite the sentence in passive voice.\n"
                "2. Translate the sentence into French."
            ),
        },
    ]


def _tooluse_script() -> list[dict]:
    """Tool Use (hypothesize): 1 synthesized API + 1 hypothesized API, 7 tasks
    (one per taxonomy category), each with a 1-tool-call FAILED conversation,
    each refined once with a regenerated conversation."""
    synth = json.dumps(
        {
            "name": "Create Task",
            "description": "Create a new task in the Acme task service.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short summary."},
                    "project_id": {"type": "string", "description": "Project id."},
                },
                "required": ["title", "project_id"],
            },
            "required": ["title", "project_id"],
        }
    )
    hypo = json.dumps(
        [
            {
                "name": "List Tasks",
                "description": "List tasks in a project.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "project_id": {
                            "type": "string",
                            "description": "Project id.",
                        }
                    },
                    "required": ["project_id"],
                },
                "required": ["project_id"],
            }
        ]
    )
    return [
        # Refinement Editor (its prompt embeds the conversation incl. the tool
        # result, so it must precede the conversation-final entry).
        {
            "match": "Rewrite ONLY the USER task",
            "content": (
                "List all urgent tasks created this week with a per-day "
                "breakdown and report the total count."
            ),
        },
        # Refinement Suggester.
        {
            "match": "Propose refinements that increase the number of steps",
            "content": "Suggestion 1: require a per-day breakdown.",
        },
        # The conversation's concluding turn (last message = the simulated
        # tool result). "FAILED" signals failure so the negative categories
        # (3/6/7) pass the outcome verifier without regeneration retries.
        {
            "match": '"task_id": "t-1"',
            "content": "FAILED: the required API is not available.",
        },
        # ApiOutputSimulator (§2.3 lines 376-399).
        {
            "match": "Execute this call:",
            "content": '{"task_id": "t-1", "status": "created"}',
        },
        # The assistant's tool-calling turn (last message = the task text).
        {
            "match": "urgent tasks created this week",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "Create_Task",
                        "arguments": '{"title": "File Q3 report", "project_id": "p-1"}',
                    },
                }
            ],
        },
        # API Hypothesizer (strategy 2; its prompt embeds the rendered list).
        {"match": "Hypothesize OTHER APIs", "content": hypo},
        # The 7 taxonomy agents (all see the rendered API list).
        {
            "match": '"name": "Create Task"',
            "content": (
                "List all urgent tasks created this week and report the total count."
            ),
        },
        # API Synthesizer (last message = the code seed).
        {"match": "Priority(str, Enum)", "content": synth},
    ]


# --------------------------------------------------------------------------- #
# Legacy-side fake: the raw openai SDK surface (`client.chat.completions.create`)
# --------------------------------------------------------------------------- #


class _FakeFunction:
    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments


class _FakeToolCall:
    def __init__(self, id: str, name: str, arguments: str) -> None:
        self.id = id
        self.type = "function"
        self.function = _FakeFunction(name, arguments)


class _FakeSDKMessage:
    """A minimal SDK-shaped assistant message (supports ``model_dump``)."""

    def __init__(self, content=None, tool_calls=None) -> None:
        self.role = "assistant"
        self.content = content
        self.tool_calls = tool_calls or []

    def model_dump(self, exclude_none: bool = False) -> dict:
        d = {
            "role": self.role,
            "content": self.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in self.tool_calls
            ],
        }
        if exclude_none:
            return {k: v for k, v in d.items() if v is not None}
        return d


def _fake_response(entry: dict):
    tool_calls = [
        _FakeToolCall(
            tc["id"],
            tc["function"]["name"],
            tc["function"]["arguments"],
        )
        for tc in entry.get("tool_calls", [])
    ]
    message = _FakeSDKMessage(
        content=entry.get("content") or None,
        tool_calls=tool_calls,
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeRawOpenAI:
    """Scripted stand-in for ``openai.OpenAI`` (the legacy ``Backend.client``).

    Matches the SAME logical script as the new side: the first entry whose
    ``match`` substring appears in the last message content wins.
    """

    def __init__(self, script: list[dict]) -> None:
        self._script = list(script)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, *, model=None, messages=None, **kwargs):
        last_content = messages[-1]["content"] if messages else ""
        for entry in self._script:
            if entry["match"] in last_content:
                self.calls.append({"last_message": last_content, "messages": messages})
                return _fake_response(entry)
        raise LookupError(f"no scripted response for last message: {last_content[:120]!r}")


# --------------------------------------------------------------------------- #
# Import shims                                                                 #
# --------------------------------------------------------------------------- #


def _import_new():
    """Import the new method package.

    Falls back to stubbing the ``toolsynth.methods`` parent package when a
    sibling method package is transiently broken mid-refactor (importing the
    parent triggers discovery of every method package; only the sibling is
    skipped — this method's own modules import identically either way).
    """
    try:
        import toolsynth.methods.agent_instruct as pkg  # noqa: F401

        return pkg
    except Exception:
        parent = types.ModuleType("toolsynth.methods")
        parent.__path__ = [str(REPO / "toolsynth" / "methods")]
        parent.__package__ = "toolsynth.methods"
        sys.modules["toolsynth.methods"] = parent
        import toolsynth.methods.agent_instruct as pkg  # noqa: F401

        return pkg


@pytest.fixture()
def legacy_src():
    """Put the legacy project root on sys.path (importing ``src.*`` the way
    ``run.py`` does) and purge the modules afterwards."""
    if not (LEGACY_ROOT / "src").exists():
        pytest.skip("legacy AgentInstruct directory removed (post-migration)")
    sys.path.insert(0, str(LEGACY_ROOT))
    try:
        yield
    finally:
        sys.path.remove(str(LEGACY_ROOT))
        for name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
            sys.modules.pop(name)


@pytest.fixture()
def deterministic_rng(monkeypatch):
    """Make every ``random.Random()`` the flows construct identically seeded.

    The flows' "randomly picks one" RNG (§2.1 line 99 / §2.2 line 183) is
    paper-silent and unseeded; for old-vs-new equality both sides must pick
    the same taxonomy agent.
    """
    import random

    class _FixedRandom(random.Random):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(1234)

    monkeypatch.setattr(random, "Random", _FixedRandom)


def _apply_limit(result: dict, limit: int) -> None:
    """Historical run.py --limit truncation (applied to the legacy result)."""
    runs = result.get("runs") if isinstance(result, dict) else None
    if runs is not None:
        for run in runs:
            run["instructions"] = run["instructions"][:limit]
            run["num_instructions"] = len(run["instructions"])
    elif isinstance(result, dict) and "instructions" in result:
        result["instructions"] = result["instructions"][:limit]
        result["num_instructions"] = len(result["instructions"])


# --------------------------------------------------------------------------- #
# Runners                                                                      #
# --------------------------------------------------------------------------- #


def _run_old_textmod() -> dict:
    from src.llm_client import Backend
    from src.pipeline import read_seeds, run_skill

    backend = Backend(client=FakeRawOpenAI(_textmod_script()), model_id="fake-teacher")
    seeds = read_seeds(text=SEED_TEXT, kind="text")
    result = run_skill(
        "Text Modification", seeds, model=backend, strategy="retrieval", max_turns=2
    )
    _apply_limit(result, 2)
    return result


def _run_new(skill: str, *, script: list[dict], tmp_path: Path, kind: str = "text",
             seed: str = SEED_TEXT, strategy: str = "retrieval"):
    from toolsynth.core.config import LLMSettings
    from toolsynth.llm.fake import FakeLLMClient

    pkg = _import_new()
    config = pkg.AgentInstructConfig(
        skill=skill,
        seed=seed,
        kind=kind,
        strategy=strategy,
        max_turns=2,
        limit=2,
        output=tmp_path / "instructions.json",
        output_dir=tmp_path / "run",
        llm=LLMSettings(api_key="test"),
    )
    pipeline = pkg.AgentInstructPipeline(config, client=FakeLLMClient(script))
    result = pipeline.run()
    return result, Path(config.output).read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# Golden tests                                                                 #
# --------------------------------------------------------------------------- #


def test_golden_text_modification_old_vs_new(legacy_src, deterministic_rng, tmp_path):
    old = _run_old_textmod()
    result, blob = _run_new("Text Modification", script=_textmod_script(), tmp_path=tmp_path)
    assert result.payload["result"] == old
    # The emitted file reproduces run.py's --output writing byte-for-byte.
    assert blob == json.dumps(old, indent=2, ensure_ascii=False) + "\n"
    # The full (pre-limit) count surfaces as a run metric.
    assert result.metrics["num_instructions.Text Modification"] == 4


def test_golden_text_modification_fixture(deterministic_rng, tmp_path):
    """New-pipeline output equals the committed fixture (survives legacy
    deletion)."""
    _, blob = _run_new("Text Modification", script=_textmod_script(), tmp_path=tmp_path)
    assert json.loads(blob) == json.loads(FIXTURE_TEXTMOD.read_text(encoding="utf-8"))


def test_golden_tool_use_fixture(deterministic_rng, tmp_path):
    """Tool Use new-vs-fixture: strategy "hypothesize", one code seed, one
    tool call per conversation, FAILED outcome (accepted by the outcome
    verifier for every category), one refinement with a regenerated
    conversation; limit=2 keeps the first two originals."""
    result, blob = _run_new(
        "Tool Use",
        script=_tooluse_script(),
        tmp_path=tmp_path,
        kind="code",
        seed=CODE_SEED,
        strategy="hypothesize",
    )
    assert json.loads(blob) == json.loads(FIXTURE_TOOLUSE.read_text(encoding="utf-8"))
    assert result.metrics["num_instructions.Tool Use"] == 14  # 7 originals + 7 refined


def test_tool_use_conversation_shape(deterministic_rng, tmp_path):
    """The serialized Tool-Use conversation keeps the historical wire-dict
    shape (content None on tool-call turns, tool messages with tool_call_id)."""
    result, _ = _run_new(
        "Tool Use",
        script=_tooluse_script(),
        tmp_path=tmp_path,
        kind="code",
        seed=CODE_SEED,
        strategy="hypothesize",
    )
    conversation = result.payload["result"]["instructions"][0]["payload"]["conversation"]
    assert [m["role"] for m in conversation] == [
        "system", "user", "assistant", "tool", "assistant",
    ]
    assert conversation[2] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {
                    "name": "Create_Task",
                    "arguments": '{"title": "File Q3 report", "project_id": "p-1"}',
                },
            }
        ],
    }
    assert conversation[3] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": '{"task_id": "t-1", "status": "created"}',
    }
    assert conversation[4]["content"].startswith("FAILED:")


def test_smoke_cli_registered():
    from toolsynth.core.registry import get_method_cls

    _import_new()
    assert get_method_cls("agent-instruct").name == "agent-instruct"
    assert get_method_cls("agent-instruct").config_cls.method == "agent-instruct"


def test_handle_special_args_list_skills(capsys):
    _import_new()
    from toolsynth.methods.agent_instruct.pipeline import AgentInstructPipeline

    class _Args:
        list_skills = True
        skill = None

    assert AgentInstructPipeline.handle_special_args(_Args()) == 0
    out = capsys.readouterr().out
    assert "Reading Comprehension" in out
    assert "Conversation" in out
    assert "[UNRESOLVED]" in out
    assert "wired (runnable)" in out

    class _NoSkill:
        list_skills = False
        skill = None

    assert AgentInstructPipeline.handle_special_args(_NoSkill()) == 2

    class _Run:
        list_skills = False
        skill = "Text Modification"

    assert AgentInstructPipeline.handle_special_args(_Run()) is None
