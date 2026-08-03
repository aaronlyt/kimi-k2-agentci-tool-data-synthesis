"""Offline verify suite for ACEBench Normal-data construction (G6).

Closes the gap left by ``normal_data_construction.md`` §6, which promised an
offline ``verify_normal.py`` that was never committed. Every LLM call goes
through :class:`FakeClient` (an OpenAI-shaped async stub returning canned
``choices[0].message.content``), so the suite needs no API key and exercises the
real construction code paths — type bridge, ToolFlow graph + Algorithm 1,
plan parsing + switch/adjust steering, the 3-agent protocol + filter, the full
``generate_dialogue`` router (incl. the new ``single_turn_parallel`` /
``multi_turn_switch`` / ``multi_turn_adjust`` keys), the ``classify_subset``
enforcement in ``select_candidates``, and the multi-candidate ground-truth hook.

Run: ``python -m tests.test_normal_construction`` (paper root) or ``pytest tests/``.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import sys
from collections import Counter

# Make ``src`` importable whether run via -m or as a plain script.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.data.api_synthesis import (  # noqa: E402
    ROOT_LABEL,
    ApiExampleBuffer,
    TreeNode,
    _api_def_to_tool_def,
    _coerce_api_def,
    apply_diversity_indicators,
    build_context_tree,
    is_duplicate_api,
    rule_check_api,
    sample_subtree,
    seed_real_apis,
    synthesize_api_pool,
)
from src.data.dialogue_plan import (  # noqa: E402
    _parse_plan,
    generate_plan,
    render_plan_text,
)
from src.data.normal import (  # noqa: E402
    _is_graph_subcategory,
    _make_instance,
    _sample_until_classified,
    generate_dialogue,
    select_candidates,
)
from src.data.normal_dialogue import filter_dialogue, synthesize_dialogue  # noqa: E402
from src.data.tool_graph import (  # noqa: E402
    ToolGraph,
    build_tool_graph,
    classify_subset,
    graph_sample,
)
from src.eval.normal import evaluate_normal  # noqa: E402
from src.prompts.api_synthesis import (  # noqa: E402
    DIVERSITY_OPERATOR_TEMPLATES,
    render_api_synthesis_prompt,
    render_diversity_prompt,
    render_doc_extraction_prompt,
    render_tree_expansion_prompt,
)


# ----------------------------------------------------------------------------
# FakeClient — OpenAI-shaped async stub over .chat.completions.create
# ----------------------------------------------------------------------------
class _FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = _FakeMessage(content)


class _FakeCompletion:
    def __init__(self, content: str) -> None:
        self.choices = [_FakeChoice(content)]


class _FakeCompletions:
    def __init__(self, responder) -> None:
        self._responder = responder

    async def create(self, **kwargs):
        messages = kwargs.get("messages", [])
        return _FakeCompletion(self._responder(messages, kwargs))


class _FakeChat:
    def __init__(self, responder) -> None:
        self.completions = _FakeCompletions(responder)


class FakeClient:
    """Async OpenAI-shaped stub.

    ``responder(messages, kwargs) -> str`` decides the canned ``content`` for
    each call, so a single stub can drive the plan / user / assistant / tool
    agents of the 3-agent loop in the right order regardless of plan length.
    """

    def __init__(self, responder) -> None:
        self.chat = _FakeChat(responder)


def json_stub_client(payload):
    """A FakeClient that always returns ``json.dumps(payload)`` (JSON mode)."""
    blob = json.dumps(payload, ensure_ascii=False)

    def _r(messages, kwargs):
        return blob

    return FakeClient(_r)


#: Marker separating a route-A format prompt's worked example from the tools the
#: generator must actually write for (``src.prompts.normal_format``).
_CONTINUATION_MARKER = "Here is the dialogue continuation you need to write:"


def _route_a_reply(prompt: str, args: dict) -> str:
    """Canned route-A ("Advanced Model Generation") dialogue for a format prompt.

    Reads the CANDIDATE tool names out of the prompt — only from the tail after
    :data:`_CONTINUATION_MARKER`, so the worked example's tools are not picked
    up — and emits a ``<user>`` turn plus one ``<tool_usage>`` per required call
    (two when the prompt asks for the parallel format). Values are echoed into
    the user turn so the sample is grounded the way Figure 23 requires.
    """
    tail = prompt.split(_CONTINUATION_MARKER)[-1]
    names = re.findall(r'"name":\s*"([^"]+)"', tail)
    wanted = 2 if "requiring two of the given tools" in prompt else 1
    names = names[:wanted] or ["unknown_tool"]
    args_json = json.dumps(args, ensure_ascii=False)
    stated = ", ".join(f"{k} is {v}" for k, v in args.items())
    calls = "\n".join(
        f"<tool_usage>{name}|{args_json}</tool_usage>" for name in names)
    return f"<user> Please help me with this request: {stated}. </user>\n{calls}"


def dialogue_client(call_name="weather.get_forecast", args=None):
    """A FakeClient that drives one full dialogue on either generation route.

    Branches on the prompt to play the right agent each call:
      - route-A format prompt (``continue the dialogue based on the given tool
        definition``) -> a ``<user>`` turn + ``<tool_usage>`` call(s)
      - plan gen (``conversation planning assistant``) -> 1-step tool plan
      - tool agent (``act as a tool``) -> ``[{"name", "results"}]`` JSON
      - assistant agent (system ``experienced assistant``) -> pipe-format call
        on the first call, plain prose on the post-tool follow-up
      - user agent (everything else) -> one ``<user>...</user>`` turn
    """
    args = args or {"city": "Beijing"}
    args_json = json.dumps(args, ensure_ascii=False)
    plan_text = "1. Tool Call Request: The user asks for the weather forecast.\n"

    def _r(messages, kwargs):
        sys_blob = "".join(m.get("content", "") for m in messages
                           if m.get("role") == "system")
        user_msg = next((m.get("content", "") for m in reversed(messages)
                         if m.get("role") == "user"), "")
        if _CONTINUATION_MARKER in user_msg:
            return _route_a_reply(user_msg, args)
        if "act as a tool" in user_msg:
            return json.dumps(
                [{"name": call_name, "results": {"ok": True}}],
                ensure_ascii=False)
        if "conversation planning assistant" in user_msg:
            return plan_text
        if "experienced assistant" in sys_blob:
            if "<tool>" in user_msg:  # post-tool follow-up -> narrate, no call
                return "Here is the information you requested."
            return f"Sure, calling the tool now. {call_name}|{args_json}"
        return f"<user>Please get the weather forecast using {call_name}.</user>"

    return FakeClient(_r)


def capturing_client(sink: dict):
    """A FakeClient that captures the prompt of the (single) call it serves."""
    def _r(messages, kwargs):
        sink["prompt"] = messages[0].get("content", "") if messages else ""
        return "1. Tool Call Request: The user makes a request.\n"
    return FakeClient(_r)


# ----------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------
def test_1_apidef_to_tool_def_bridge():
    api = {
        "name": "test.do",
        "description": "a test api",
        "parameters": {"type": "dict", "properties": {
            "n": {"type": "float", "description": "a number"},
            "b": {"type": "bool", "description": "a bool"},
            "arr": {"type": "array", "items": {"type": "integer"}},
            "obj": {"type": "dict", "properties": {"inner": {"type": "string"}},
                    "required": ["inner"]},
            "col": {"type": "string", "enum": ["red", "blue"]},
        }, "required": ["n", "b"]},
        "results": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
    }
    fn = _api_def_to_tool_def(api)["function"]
    assert fn["name"] == "test.do"
    props = fn["parameters"]["properties"]
    assert props["n"]["type"] == "number"          # float -> number
    assert props["b"]["type"] == "boolean"         # bool -> boolean
    assert props["arr"]["type"] == "array" and props["arr"]["items"]["type"] == "integer"
    assert props["obj"]["type"] == "object"        # dict -> object (recursive)
    assert props["obj"]["properties"]["inner"]["type"] == "string"
    assert props["obj"]["required"] == ["inner"]
    assert props["col"]["enum"] == ["red", "blue"]  # enum passthrough
    assert fn["parameters"]["required"] == ["n", "b"]
    assert fn["results"]["properties"]["ok"]["type"] == "boolean"


def test_2_build_tool_graph_and_classify_subset():
    # Controlled embeddings -> exact edge structure (no Sentence-BERT needed).
    # _slot_strings builds f"{name}: {description}"; every tool's param is named
    # "p", so the param slot string is "p: <desc>" and the result slot "r: <desc>".
    vec = {
        "p: shared": [1.0, 0.0],   # all three tools' param
        "r: uniqueA": [0.0, 1.0],  # tool A result (orthogonal -> no PR via A)
        "r: shared": [1.0, 0.0],   # tool B result (== params -> PR with A and C)
        "r: lonely": [0.0, 3.0],   # tool C result (orthogonal -> no PR via C)
    }

    class _Enc:
        def fit(self, texts):
            pass

        def embed(self, text):
            return vec.get(text, [0.0, 0.0])

    def _tool(name, p_desc, r_desc):
        return {"name": name, "description": name,
                "parameters": {"type": "dict",
                               "properties": {"p": {"type": "string", "description": p_desc}},
                               "required": ["p"]},
                "results": {"type": "object",
                            "properties": {"r": {"type": "string", "description": r_desc}}}}

    g = build_tool_graph(
        [_tool("A", "shared", "uniqueA"), _tool("B", "shared", "shared"),
         _tool("C", "shared", "lonely")],
        tau=0.82, encoder=_Enc())
    assert "PP" in g.edge_types(0, 1) and "PR" in g.edge_types(0, 1)  # A-B
    assert g.edge_types(0, 2) == {"PP"}                               # A-C PP only
    assert classify_subset(g, [0, 1]) == "multi_turn"                 # has PR
    assert classify_subset(g, [0, 2]) == "similar_apis"               # PP only


def test_3_graph_sample_reaches_n_and_restarts():
    path = ToolGraph(tools=[{"name": str(i)} for i in range(4)],
                     adjacency={(0, 1): {"PP"}, (1, 2): {"PP"}, (2, 3): {"PP"}})
    assert sorted(graph_sample(path, 4, rng=random.Random(0))) == [0, 1, 2, 3]
    # Star: node 0 is the hub; leaves dead-end -> fresh-seed must complete the set.
    star = ToolGraph(tools=[{"name": str(i)} for i in range(4)],
                     adjacency={(0, 1): {"PP"}, (0, 2): {"PP"}, (0, 3): {"PP"}})
    assert sorted(graph_sample(star, 4, rng=random.Random(0))) == [0, 1, 2, 3]


def test_4_rule_check_and_coerce():
    good = {"name": "x", "description": "d",
            "parameters": {"type": "dict", "properties": {"a": {"type": "string"}},
                           "required": ["a"]}}
    assert rule_check_api(good)["pass"] is True
    bad_type = {"name": "x", "description": "d",
                "parameters": {"type": "dict",
                               "properties": {"a": {"type": "notatype"}},
                               "required": ["a"]}}
    assert rule_check_api(bad_type)["pass"] is False
    assert _coerce_api_def({"description": "no name"}) is None
    minimal = _coerce_api_def({"name": "  y  "})
    assert minimal["name"] == "y" and minimal["description"] == "y"
    assert minimal["parameters"] == {"type": "dict", "properties": {}}


def test_5_diversity_templates_and_apply():
    for _name, template in DIVERSITY_OPERATOR_TEMPLATES:
        rendered = render_diversity_prompt(template, '{"name": "x"}')
        assert "[api_def]" not in rendered
        assert "[_APIDEF_SCHEMA]" not in rendered
    tree = render_tree_expansion_prompt(
        "API Domain > travel", "node", "gloss", 5, existing="a, b")
    assert "[ancestry]" not in tree and "[node_label]" not in tree
    assert "[existing]" not in tree and "[max_children]" not in tree
    doc = render_doc_extraction_prompt("Stripe Payments API Reference")
    assert "[document]" not in doc and "Stripe" in doc
    synth = render_api_synthesis_prompt(
        "API Domain > travel", "- book a flight", '{"name": "x"}')
    assert "[ancestry_path]" not in synth and "[functionalities]" not in synth
    assert "[exemplar]" not in synth
    # apply_diversity_indicators under a JSON stub yields a schema-valid ApiDef.
    out = asyncio.run(apply_diversity_indicators(good_api(), json_stub_client(good_api())))
    assert rule_check_api(out)["pass"] is True


def test_6_plan_parse_render_and_steering():
    plan = _parse_plan(
        "1. Tool Call Request: book a room.\n"
        "2. Chitchat: small talk.\n"
        "3. Tool call requirement: modify the room.\n")
    assert len(plan) == 3
    assert [p["kind"] for p in plan] == ["tool", "chitchat", "tool"]
    rebuilt = render_plan_text(plan)
    assert "1. Tool Call Request:" in rebuilt and "2. Chitchat:" in rebuilt
    # Steering is APPENDED only when a mode is set; verbatim template untouched.
    one_tool = [{"name": "t", "description": "d",
                 "parameters": {"type": "dict", "properties": {}, "required": []}}]
    sink_sw, sink_ad, sink_none = {}, {}, {}
    asyncio.run(generate_plan(one_tool, capturing_client(sink_sw), multi_turn_mode="switch"))
    asyncio.run(generate_plan(one_tool, capturing_client(sink_ad), multi_turn_mode="adjust"))
    asyncio.run(generate_plan(one_tool, capturing_client(sink_none)))
    assert "CHANGING TOPICS" in sink_sw["prompt"]
    assert "REFINING OR MODIFYING" in sink_ad["prompt"]
    assert "Additional constraint" not in sink_none["prompt"]
    # The verbatim Table 14 opening is still present in all three.
    for s in (sink_sw, sink_ad, sink_none):
        assert s["prompt"].startswith("You are a conversation planning assistant.")


def test_7_synthesize_dialogue_and_filter():
    tools = seed_real_apis()
    client = dialogue_client(call_name="weather.get_forecast", args={"city": "Beijing"})
    plan = [{"index": 1, "kind": "tool", "intent": "get the weather"}]
    res = asyncio.run(synthesize_dialogue(tools, plan, client, style="English"))
    dlg = res["dialogue"]
    assert dlg[0]["role"] == "user"
    assert "assistant" in [t["role"] for t in dlg]
    assert "tool" in [t["role"] for t in dlg]
    assert any(t.get("tool_calls") for t in dlg if t["role"] == "assistant")
    assert filter_dialogue(res) is True
    # A dangling assistant tool_calls with no following tool turn is rejected.
    bad = {"dialogue": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "x", "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "weather.get_forecast", "arguments": "{}"}}]},
        {"role": "assistant", "content": "done"}]}
    assert filter_dialogue(bad) is False


def test_8_generate_dialogue_routes_every_key():
    tools = seed_real_apis()
    atom_pool = [{"name": "num.add", "description": "add numbers",
                  "parameters": {"type": "dict",
                                 "properties": {"x": {"type": "integer", "description": "a number"}},
                                 "required": ["x"]}}]
    client = dialogue_client(call_name="weather.get_forecast", args={"city": "Beijing"})
    routed = [
        ("single_turn", tools, False), ("single_turn_parallel", tools, False),
        ("multi_turn", tools, True), ("multi_turn_switch", tools, True),
        ("multi_turn_adjust", tools, True), ("similar_apis", tools, False),
        ("preference", tools, False),
    ]
    for key, pool, mt in routed:
        inst = asyncio.run(generate_dialogue(pool, key, client, language="en"))
        assert inst["reference"]["multi_turn"] is mt, key
        grade = evaluate_normal(inst["answer"], inst["reference"]["ground_truth"], multi_turn=mt)
        assert grade["accuracy"] == 1, f"{key}: {grade}"
    # switch / adjust are tagged on the reference.
    assert asyncio.run(generate_dialogue(tools, "multi_turn_switch", client))[
        "reference"]["multi_turn_mode"] == "switch"
    assert asyncio.run(generate_dialogue(tools, "multi_turn_adjust", client))[
        "reference"]["multi_turn_mode"] == "adjust"
    # parallel emits >=2 calls.
    par = asyncio.run(generate_dialogue(tools, "single_turn_parallel", client))
    assert len(par["reference"]["ground_truth"][0]) >= 2
    # every atom_* routes and grades.
    for atom_key in ("atom_number", "atom_enum", "atom_list", "atom_bool", "atom_object"):
        inst = asyncio.run(generate_dialogue(atom_pool, atom_key, client))
        assert inst["reference"]["subcategory"] == "Atom"
        assert evaluate_normal(inst["answer"], inst["reference"]["ground_truth"],
                               multi_turn=False)["accuracy"] == 1


def test_9_select_candidates_enforces_structure():
    assert _is_graph_subcategory("similar_apis")
    assert _is_graph_subcategory("multi_turn")
    assert _is_graph_subcategory("multi_turn_switch")
    assert _is_graph_subcategory("multi_turn_adjust")
    assert not _is_graph_subcategory("single_turn")
    assert not _is_graph_subcategory("atom_number")
    # Graph where both structures are reachable: {0,2}=PP-only, {0,1}/{1,2}=have PR.
    adj = {(0, 1): {"PP", "PR"}, (0, 2): {"PP"}, (1, 2): {"PP", "PR"}}
    tools = [{"name": n} for n in ("A", "B", "C")]
    g = ToolGraph(tools=tools, adjacency=adj)
    sim_idx, sim_ok = _sample_until_classified(
        g, 2, "similar_apis", rng=random.Random(1))
    assert sim_ok and classify_subset(g, sim_idx) == "similar_apis"
    mt_idx, mt_ok = _sample_until_classified(
        g, 2, "multi_turn", rng=random.Random(1))
    assert mt_ok and classify_subset(g, mt_idx) == "multi_turn"
    # select_candidates returns the matching structure too, and reports that
    # classification succeeded.
    sim_report: dict = {}
    sim = select_candidates(tools, "similar_apis", graph=g, n_range=(2, 2),
                            rng=random.Random(7), report=sim_report)
    assert classify_subset(g, sorted(g.tools.index(t) for t in sim)) == "similar_apis"
    assert sim_report == {"target_label": "similar_apis",
                          "classification_fell_back": False}
    mt_report: dict = {}
    mt = select_candidates(tools, "multi_turn", graph=g, n_range=(2, 2),
                           rng=random.Random(7), report=mt_report)
    assert classify_subset(g, sorted(g.tools.index(t) for t in mt)) == "multi_turn"
    assert mt_report["classification_fell_back"] is False

    # A pool with NO P-R edge cannot produce a multi_turn structure. The draw
    # still returns (so a thin pool never crashes a build), but the fallback is
    # now VISIBLE — previously a similar-APIs-shaped subset came back silently
    # tagged multi_turn and was graded as an ordered sequence.
    pp_only = ToolGraph(tools=tools,
                        adjacency={(0, 1): {"PP"}, (0, 2): {"PP"}, (1, 2): {"PP"}})
    idx, ok = _sample_until_classified(
        pp_only, 2, "multi_turn", rng=random.Random(1), max_tries=5)
    assert ok is False and len(idx) == 2
    fb_report: dict = {}
    select_candidates(tools, "multi_turn", graph=pp_only, n_range=(2, 2),
                      rng=random.Random(7), report=fb_report)
    assert fb_report["classification_fell_back"] is True


def test_10_ground_truth_pool_hook():
    cand_a = [{"name": "weather.get_forecast", "arguments": {"city": "Beijing"}}]
    cand_b = [{"name": "weather.get_forecast", "arguments": {"city": "Shanghai"}}]
    inst = _make_instance("q", [{"name": "weather.get_forecast"}], cand_a, "single_turn",
                          multi_turn=False, language="en",
                          ground_truth_pool=[cand_a, cand_b])
    assert inst["reference"]["ground_truth"] == [cand_a, cand_b]
    assert "Beijing" in inst["answer"]                       # primary gold serialised
    pool = inst["reference"]["ground_truth"]
    assert evaluate_normal(inst["answer"], pool, multi_turn=False)["accuracy"] == 1
    assert evaluate_normal('weather.get_forecast|{"city": "Shanghai"}', pool,
                           multi_turn=False)["accuracy"] == 1  # alt candidate also matches
    # Default (None) preserves the single-candidate behaviour.
    inst2 = _make_instance("q", [{"name": "x"}], cand_a, "single_turn", multi_turn=False)
    assert inst2["reference"]["ground_truth"] == [cand_a]


def tss_client(sink: dict | None = None):
    """A FakeClient driving the whole TSS loop, recording every prompt it sees."""
    sink = sink if sink is not None else {}
    sink.setdefault("prompts", [])
    state = {"n": 0}

    def _r(messages, kwargs):
        prompt = messages[0].get("content", "") if messages else ""
        sink["prompts"].append(prompt)
        if "extract" in prompt and "DOCUMENT:" in prompt:  # Speciation pass 1
            domain = "payments" if "Stripe" in prompt else "weather"
            return json.dumps({"domain": domain, "functionalities": [
                {"label": f"{domain} action one", "gloss": "g1"},
                {"label": f"{domain} action two", "gloss": "g2"},
                {"label": f"{domain} action one", "gloss": "dup"},  # dedup target
            ]})
        if "organising an API domain hierarchy" in prompt:  # pass 2
            if "> deep" in prompt:
                return json.dumps({"children": []})
            # Over-produce so the max_children cap is exercised.
            return json.dumps({"children": [
                {"label": f"deep {i}", "gloss": "g"} for i in range(10)]})
        state["n"] += 1
        return json.dumps({  # synthesis + diversity rewrites
            "name": f"svc.op_{state['n']}",
            "description": f"Operation number {state['n']} doing thing {state['n']}.",
            "parameters": {"type": "dict",
                           "properties": {f"p{state['n']}": {"type": "string",
                                                             "description": "d"}},
                           "required": []}})

    return FakeClient(_r)


def test_11_speciation_runs_both_passes():
    sink: dict = {}
    client = tss_client(sink)
    # A REAL multi-line document must reach the extractor whole — the old
    # newline-split turned each line into a separate "domain".
    doc = "Stripe Payments API Reference\nPOST /v1/charges - create a charge\n"
    tree = asyncio.run(build_context_tree(
        client, seed_docs=[doc, doc], max_depth=3, max_children=4))
    extraction = [p for p in sink["prompts"] if "DOCUMENT:" in p]
    assert len(extraction) == 2, "one pass-1 call per document"
    assert "POST /v1/charges" in extraction[0], "document passed whole, not split"
    # Two identical docs -> ONE merged domain, and its duplicate functionality dropped.
    assert [c.label for c in tree.children] == ["payments"]
    pass1 = [c.label for c in tree.children[0].children if c.kind == "functionality"]
    assert pass1 == ["payments action one", "payments action two"], \
        "pass-1 functionalities survive, with the repeated label merged away"
    # Pass 2 then BROADENS the domain with further children (capped at 4).
    pass2 = [c for c in tree.children[0].children if c.kind == "subdomain"]
    assert len(pass2) == 4
    # A refinement of a functionality stays a functionality (kind is not just depth).
    assert all(g.kind == "functionality"
               for c in tree.children[0].children if c.kind == "functionality"
               for g in c.children)
    # Expansion is conditioned on the node's OWN ancestry, never a global blob.
    expansion = [p for p in sink["prompts"] if "organising an API domain" in p]
    assert expansion and all("Path from the root" in p for p in expansion)
    assert not any("Stripe" in p for p in expansion), "corpus must not be resent"
    # max_children is ENFORCED, not merely requested (stub offers 10, cap is 4).
    assert all(len(c.children) <= 4 for c in tree.children[0].children)
    # Fallback path: labels become literal level-1 nodes.
    plain = asyncio.run(build_context_tree(
        tss_client(), seed_domains=["finance", "health"], max_depth=1))
    assert [c.label for c in plain.children] == ["finance", "health"]


def test_12_adaptation_is_leaf_anchored():
    leaves = [TreeNode(f"f{i}", "functionality") for i in range(6)]
    sub = TreeNode("Music", "subdomain", children=leaves)
    dom = TreeNode("Entertainment", "domain", children=[sub])
    root = TreeNode(ROOT_LABEL, "root", children=[dom])
    rng = random.Random(0)
    cov: Counter = Counter()
    for _ in range(200):
        s = sample_subtree(root, rng, min_nodes=1, max_nodes=3, coverage=cov)
        assert s.functionalities, "payload is never empty"
        assert all(n.kind == "functionality" for n in s.functionalities)
        assert all(n.label != ROOT_LABEL for n in s.functionalities)
        # ancestry is a genuine root-to-parent chain
        assert s.ancestry[0] is root
        assert s.ancestry_path().startswith(f"{ROOT_LABEL} > Entertainment")
    # Coverage weighting spreads draws across leaves instead of fixating.
    assert len(cov) == 6 and min(cov.values()) > 0
    assert max(cov.values()) / min(cov.values()) < 3
    # An unexpanded tree is a hard error, not silent ungrounded synthesis.
    try:
        sample_subtree(TreeNode(ROOT_LABEL, "root"))
    except ValueError as exc:
        assert "empty" in str(exc)
    else:
        raise AssertionError("empty tree must raise")


def test_13_buffer_anchors_to_real_apis():
    buf = ApiExampleBuffer([{"name": "REAL_a"}, {"name": "REAL_b"}],
                           max_size=50, p_real=0.3)
    for i in range(200):
        buf.add(None, {"name": f"synth_{i}"})
    assert buf.n_real == 2, "real exemplars are never evicted"
    assert buf.n_synth == 50, "only synthetic entries are evicted"
    rng = random.Random(0)
    draws = [buf.sample(rng)["api"]["name"] for _ in range(4000)]
    share = sum(1 for d in draws if d.startswith("REAL")) / len(draws)
    assert 0.25 < share < 0.35, f"p_real not honoured: {share:.2%}"
    # An empty buffer yields None rather than raising.
    assert ApiExampleBuffer().sample(rng) is None


def test_14_dedup_gates_the_pool():
    mk = lambda n, d: {"name": n, "description": d,  # noqa: E731
                       "parameters": {"type": "dict",
                                      "properties": {"city": {"type": "string"}}}}
    pool = [mk("weather.get_forecast", "Get the weather forecast for a city.")]
    assert is_duplicate_api(mk("weather.get_forecast", "unrelated text"), pool)
    assert is_duplicate_api(
        mk("weather.forecast_get", "Get weather forecast for a city"), pool)
    assert not is_duplicate_api(
        mk("stocks.get_price", "Get the stock price for a ticker symbol."), pool)
    assert not is_duplicate_api(mk("x.y", "z"), [])
    # The pool loop enforces it end-to-end: a stub that always returns the SAME
    # API can never fill a pool of 3.
    same = {"name": "dup.api", "description": "always the same api",
            "parameters": {"type": "dict", "properties": {"a": {"type": "string"}}}}
    tree = TreeNode(ROOT_LABEL, "root", children=[
        TreeNode("d", "domain", children=[TreeNode("f", "functionality")])])
    pool_out = asyncio.run(synthesize_api_pool(
        json_stub_client(same), target_size=3, max_iters=6, tree=tree))
    assert len(pool_out) == 1, f"dedup should cap at 1, got {len(pool_out)}"
    # ...and with dedup off the same stub fills the pool.
    pool_off = asyncio.run(synthesize_api_pool(
        json_stub_client(same), target_size=3, max_iters=6, tree=tree, dedup=False))
    assert len(pool_off) == 3


def test_15_pool_loop_end_to_end():
    sink: dict = {}
    pool = asyncio.run(synthesize_api_pool(
        tss_client(sink), seed_docs=["Stripe Payments API Reference\nPOST /v1/charges"],
        target_size=3, max_iters=12, rng=random.Random(0)))
    assert len(pool) == 3
    assert all(rule_check_api(a)["pass"] for a in pool)
    assert len({a["name"] for a in pool}) == 3, "no duplicate names survive"
    # Synthesis prompts separate the ancestry PATH from the functionality SET.
    synth = [p for p in sink["prompts"] if "designing a new synthetic API" in p]
    assert synth and all("hierarchy (root -> ... -> parent)" in p for p in synth)
    assert all("unordered set" in p for p in synth)


# ----------------------------------------------------------------------------
# Shared fixture + runner
# ----------------------------------------------------------------------------
def good_api():
    return {"name": "x", "description": "d",
            "parameters": {"type": "dict", "properties": {"a": {"type": "string"}},
                           "required": ["a"]}}


def _run_all() -> bool:
    tests = [(k, v) for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
            passed += 1
        except Exception as exc:  # noqa: BLE001
            import traceback
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
    print(f"\n{passed}/{len(tests)} test groups passed")
    return passed == len(tests)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
