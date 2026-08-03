"""Alg-5 Rule R1 -- API Definition Clarity.

This module realizes **Rule R1 (API Definition Clarity)** of the Alg-5 rule
verification layer (paper.md Sec. 2.3 line 112; Appendix B / Table 4 line 296).
Table 4 enumerates the two R1 sub-rules verbatim:

* "Check if the API definition complies with JSON Schema specifications."
* "Check if the API definition contains all necessary fields."

The first is realized via :meth:`jsonschema.Draft7Validator.check_schema` over
the API's ``parameters`` and ``returns`` JSON Schemas (the context7-confirmed
``jsonschema`` API: ``check_schema`` raises :class:`SchemaError` on a
non-conforming schema). The second is realized via membership of the
``NECESSARY_API_FIELDS`` set (``name`` / ``description`` / ``parameters`` /
``required`` / ``returns``, ``[INFERRED, Sec. B line 296]``).

R1 is applied per-API over the dialog's ``api_pool_subset`` by
:class:`~toolace.dlv.rule_verifier.RuleVerifier`.

Ties to: ``§2 / Alg-5`` (R1); ``§1 / jsonschema``
(``Draft7Validator.check_schema`` / ``SchemaError``).
"""

from __future__ import annotations

from jsonschema import Draft7Validator
from jsonschema.exceptions import SchemaError

from ...config import NECESSARY_API_FIELDS
from ...schemas import ApiDef, RuleVerdict

# Aspect name used in every R1 RuleVerdict. Pinned here so the rule-verifier
# entry and the per-rule modules agree on the spelling without a circular
# import.
ASPECT = "api_definition_clarity"


def check(api: ApiDef) -> RuleVerdict:
    """Apply R1 to one ``api`` definition (Sec. B line 296).

    Runs the two R1 sub-rules in order and returns a :class:`RuleVerdict` that
    is failing (``passed=False``) on the first sub-rule that fires; when both
    pass the verdict is ``passed=True`` with an empty detail.
    """
    # R1.2 -- "contains all necessary fields" (Sec. B line 296). The five
    # ``NECESSARY_API_FIELDS`` are exactly the ``ApiDef`` dataclass fields; the
    # check additionally rejects empty ``name`` / ``description`` (a blank name
    # or description fails "all necessary fields" in spirit, since an empty
    # string carries no information) and mistyped ``parameters`` / ``returns``
    # / ``required``.
    missing = _missing_or_blank_fields(api)
    if missing:
        return RuleVerdict(
            aspect=ASPECT,
            rule="R1.2",
            passed=False,
            detail=(
                "API definition is missing or blank necessary field(s): "
                f"{', '.join(sorted(missing))}"
            ),
        )

    # R1.1 -- "complies with JSON Schema specifications" (Sec. B line 296).
    # ``Draft7Validator.check_schema`` validates that a document is a legal
    # Draft-7 schema; it raises ``SchemaError`` on a non-conforming schema
    # (context7-confirmed ``jsonschema`` API).
    try:
        Draft7Validator.check_schema(api.parameters)
        Draft7Validator.check_schema(api.returns)
    except SchemaError as exc:
        return RuleVerdict(
            aspect=ASPECT,
            rule="R1.1",
            passed=False,
            detail=f"API definition does not comply with JSON Schema: {exc.message}",
        )

    return RuleVerdict(aspect=ASPECT, rule="R1", passed=True, detail="")


def _missing_or_blank_fields(api: ApiDef) -> set[str]:
    """Return the subset of ``NECESSARY_API_FIELDS`` missing or blank on ``api``.

    A field is "missing" when it is ``None``; "blank" when it is an empty
    string (``name`` / ``description``); "wrong type" when ``parameters`` /
    ``returns`` is not a dict or ``required`` is not a list. Each of these
    fails the Sec. B line 296 "contains all necessary fields" requirement.
    """
    missing: set[str] = set()
    for field_name in NECESSARY_API_FIELDS:
        value = getattr(api, field_name, None)
        if value is None:
            missing.add(field_name)
            continue
        if field_name in {"name", "description"} and not isinstance(value, str):
            missing.add(field_name)
            continue
        if field_name in {"name", "description"} and not value.strip():
            missing.add(field_name)
            continue
        if field_name in {"parameters", "returns"} and not isinstance(value, dict):
            missing.add(field_name)
            continue
        if field_name == "required" and not isinstance(value, list):
            missing.add(field_name)
            continue
    return missing
