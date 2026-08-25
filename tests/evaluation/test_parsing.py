"""tests/evaluation/test_parsing.py — the shared 4-format parsing spine (Alg-1).

Ported from ``2501.12851_ACEBench/tests/test_graders.py`` (test_1) plus
targeted additions for the unified layer.
"""

from __future__ import annotations

from toolsynth.evaluation.parsing import (
    parse_function_call,
    parse_function_calls,
)


def _call(name: str, **arguments) -> dict:
    return {"name": name, "arguments": arguments}


# ----------------------------------------------------------------------------
# All four accepted formats + source order + the None-vs-[] contract
# ----------------------------------------------------------------------------
def test_parser_all_formats() -> None:
    # (a) Python-call syntax, in SOURCE order (§A.1 line 294 needs order).
    assert parse_function_calls('b(x=2)\na(y=1)') == [
        _call("b", x=2), _call("a", y=1)]
    # (b) Figure 9 <tool_usage>name|{json}</tool_usage>.
    assert parse_function_calls(
        '<tool_usage>calculate_triangle_area|{"base": 5, "height": 10}'
        '</tool_usage>') == [_call("calculate_triangle_area", base=5, height=10)]
    # (c) ToolFlow bare pipe format, braces balanced through nesting/quotes.
    assert parse_function_calls('f|{"a": {"b": "}"}}') == [
        _call("f", a={"b": "}"})]
    # (d) OpenAI shape AND the Figure 30 name-as-key shape.
    assert parse_function_calls('{"name": "f", "arguments": {"x": 1}}') == [
        _call("f", x=1)]
    assert parse_function_calls('{"FontAdvisor_rec": {"n": 3}}') == [
        _call("FontAdvisor_rec", n=3)]
    # (e) Unparseable -> None, never [] (callers distinguish the two).
    assert parse_function_calls("") is None
    assert parse_function_calls("just prose, no call") is None
    assert parse_function_calls(123) is None  # type: ignore[arg-type]
    # (f) Argument key order is canonicalized, so equality is order-free.
    assert (parse_function_calls('f|{"b": 1, "a": 2}')
            == parse_function_calls('f|{"a": 2, "b": 1}'))


def test_parser_additional_contracts() -> None:
    # Dotted namespaces parse in the pipe and tool_usage formats.
    assert parse_function_calls('travel.book_flight|{"from": "A"}') == [
        _call("travel.book_flight", **{"from": "A"})]
    assert parse_function_calls(
        '<tool_usage>travel.book_flight|{"from": "A"}</tool_usage>') == [
        _call("travel.book_flight", **{"from": "A"})]
    # An empty <tool_usage> payload is {} — an empty call list is never [].
    assert parse_function_calls("<tool_usage>f|</tool_usage>") == [_call("f")]
    # A present-but-malformed payload rejects the WHOLE parse -> None.
    assert parse_function_calls("<tool_usage>f|not json</tool_usage>") is None
    assert parse_function_calls('f|{"a": truncated') is None
    # A JSON object whose name-as-key values are all scalars derives no call.
    assert parse_function_calls('{"f": 3}') is None
    # A JSON array of OpenAI-shape calls yields one Call per element, in order.
    assert parse_function_calls(
        '[{"name": "a", "arguments": {}}, {"name": "b"}]') == [
        _call("a"), _call("b")]
    # Whitespace-only input is unparseable.
    assert parse_function_calls("   \n  ") is None


def test_parse_function_call_legacy_wrapper() -> None:
    # First call as a (name, arguments) tuple; None when unparseable.
    assert parse_function_call('b(x=2)\na(y=1)') == ("b", {"x": 2})
    assert parse_function_call("no call here") is None
