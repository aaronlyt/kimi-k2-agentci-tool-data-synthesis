"""tests/test_generation.py — tool loop, user sim finish protocol, context tree."""

from __future__ import annotations

import random

import pytest

from toolsynth.generation.context_tree import ContextTree
from toolsynth.generation.tool_loop import run_agentic_conversation, run_tool_segment
from toolsynth.generation.user_sim import BaseUserSimulator, is_finish_conversation
from toolsynth.llm.base import ChatCompletion, ChatMessage
from toolsynth.llm.fake import FakeLLMClient


def _tc(id_: str, name: str, args: str = "{}") -> dict:
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": args}}


# --- tool_loop: inner segment ---------------------------------------------------


def test_tool_segment_chains_dependent_calls_then_summary():
    calls: list[str] = []

    def execute(name: str, args: dict) -> str:
        calls.append(name)
        return f"obs-{name}"

    fake = FakeLLMClient(
        [
            {"match": None, "content": "", "tool_calls": [_tc("a", "search", '{"q": "x"}')]},
            {"match": "obs-search", "content": "", "tool_calls": [_tc("b", "fetch", '{"id": 1}')]},
            {"match": "obs-fetch", "content": "Here is the summary."},
        ]
    )
    messages = [ChatMessage(role="user", content="do it")]
    out = run_tool_segment(
        messages, fake, tools=[{"type": "function", "function": {"name": "search"}}],
        execute=execute, max_tool_steps=5,
    )
    assert calls == ["search", "fetch"]
    roles = [(m.role, m.tool_call_id) for m in out]
    assert roles == [
        ("user", None),
        ("assistant", None),
        ("tool", "a"),
        ("assistant", None),
        ("tool", "b"),
        ("assistant", None),
    ]
    assert out[-1].content == "Here is the summary."
    # the second decision saw the first observation (dependent chaining)
    assert fake.calls[1]["messages"][-1]["role"] == "tool"


def test_tool_segment_forced_summary_on_budget_exhaustion():
    # sequential script: the forced re-solicit sends the SAME conversation,
    # so content matching cannot distinguish the two decisions.
    fake = FakeLLMClient(
        [
            {"content": "", "tool_calls": [_tc("a", "f")]},
            {"content": "", "tool_calls": [_tc("b", "f")]},  # budget hit (steps=1)
            {"content": "forced summary"},  # tools=None re-solicit
        ],
        sequential=True,
    )
    messages = [ChatMessage(role="user", content="go")]
    out = run_tool_segment(messages, fake, tools=[{"type": "function", "function": {"name": "f"}}],
                           execute=lambda n, a: "ok", max_tool_steps=1)
    assert out[-1].role == "assistant" and out[-1].content == "forced summary"
    assert not out[-1].tool_calls  # never appends unexecuted tool calls
    # third call was made without tools
    assert fake.calls[2]["tools"] is None


def test_tool_segment_rejects_bad_budget():
    fake = FakeLLMClient()
    with pytest.raises(ValueError):
        run_tool_segment([ChatMessage(role="user", content="x")], fake, tools=None,
                         execute=lambda n, a: "", max_tool_steps=0)


# --- tool_loop: two-level conversation -------------------------------------------


def test_agentic_conversation_finish_token_ends_without_append():
    script = [
        {"match": None, "content": "segment one summary"},
        {"match": None, "content": "segment two summary"},
    ]
    fake = FakeLLMClient(script)
    user_turns = ["Open the task", "Finish conversation", "never used"]

    def opening() -> ChatMessage:
        return ChatMessage(role="user", content=user_turns[0])

    def react(msgs) -> ChatMessage:
        return ChatMessage(role="user", content=user_turns[1])

    out = run_agentic_conversation(
        system="sys", opening_user=opening, react=react, client=fake, tools=None,
        execute=lambda n, a: "", max_turns=5, max_tool_steps=1,
    )
    roles = [m.role for m in out]
    assert roles == ["system", "user", "assistant"]  # finish turn NOT appended
    assert len(fake.calls) == 1  # second segment never ran


# --- user_sim finish protocol -----------------------------------------------------


def test_is_finish_conversation_semantics():
    assert is_finish_conversation("please FINISH CONVERSATION now")
    assert not is_finish_conversation("one more question please")
    # exact_line is stricter: substring inside a longer line does not match
    assert not is_finish_conversation("please finish conversation now", exact_line=True)
    assert is_finish_conversation("Finish conversation", exact_line=True)
    assert is_finish_conversation("Finish conversation.", exact_line=True)


def test_base_user_simulator_hook():
    class Sim(BaseUserSimulator):
        def opening(self, instruction, *, persona=None):
            return ChatMessage(role="user", content=instruction)

        def react(self, messages, *, persona=None):
            return ChatMessage(role="user", content="Finish conversation")

    sim = Sim()
    assert sim.is_finish(sim.react([]))


# --- context tree ------------------------------------------------------------------


def test_context_tree_build_sample_roundtrip():
    tree = ContextTree(max_depth=2, max_children_per_node=3)
    ent = tree.insert_domain("Entertainment")
    tree.add_functionality(ent, "get the weather forecast")
    tree.add_functionality(ent, "send an email")
    music = tree.insert_domain("Music")
    tree.add_functionality(music, "play a track")

    assert tree.insert_domain("Entertainment") is ent  # idempotent
    assert tree.add_functionality(ent, "get the weather forecast").depth == 2  # dedupe returns existing

    rng = random.Random(0)
    sub = tree.sample_subtree(rng)
    assert sub.root in tree.all_nodes()

    # caps: max_children_per_node=3 blocks the 4th child
    for i in range(5):
        tree.add_functionality(music, f"f{i}")
    assert len(music.children) == 3

    restored = ContextTree.from_json(tree.to_json(), max_depth=2, max_children_per_node=3)
    assert len(restored.all_nodes()) == len(tree.all_nodes())
    assert restored.root.children[0].name == "Entertainment"


def test_subtree_diversity_level():
    tree = ContextTree(max_depth=3, max_children_per_node=10)
    ent = tree.insert_domain("Entertainment")
    weather = tree.add_functionality(ent, "get weather")
    tree.add_functionality(weather, "current conditions")
    empty_domain = tree.insert_domain("Empty")
    from toolsynth.generation.context_tree import Subtree

    # a childless domain subtree carries no functionality (diversity 0)
    assert Subtree(root=empty_domain).diversity_level == 0
    deep = Subtree(root=weather)
    assert deep.diversity_level == 2  # weather + conditions
