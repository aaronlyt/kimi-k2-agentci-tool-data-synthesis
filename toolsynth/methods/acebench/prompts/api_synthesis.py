"""Reconstructed ToolACE API-synthesis prompts (TSS, §2.1).

Unlike :mod:`src.prompts.normal_dialogue` (ToolFlow Tables 14/16-18, which ARE
full text in the paper and are transcribed verbatim), ToolACE §2.1 describes the
TSS pipeline **in prose only** — it releases no prompt boxes for context-tree
expansion, API synthesis, or the four diversity operators. The templates here are
therefore **reconstructed** to realise the mechanism §2.1 describes, and every
template carries a ``[UNRESOLVED — ToolACE §2.1, prompts not released]`` note.

Substitution uses :func:`str.replace` (not :func:`str.format`) because the
templates embed literal JSON braces in their schema/example bodies; slots are
square-bracket tokens that cannot collide: ``[document]``, ``[ancestry]``,
``[node_label]``, ``[node_gloss]``, ``[existing]``, ``[max_children]``,
``[ancestry_path]``, ``[functionalities]``, ``[exemplar]``, ``[api_def]``.

Speciation is TWO passes in ToolACE §2.1, and this module supplies a prompt for
each:

  1. :data:`DOC_EXTRACTION_PROMPT_TEMPLATE` — "we prompt an agent ... to extract
     an API domain along with all possible API functionalities or use cases from
     **each document**" (one call per raw document).
  2. :data:`TREE_EXPANSION_PROMPT_TEMPLATE` — "children nodes of the context tree
     are **recursively generated at each step**".
"""

from __future__ import annotations

# A compact, in-prompt description of the ApiDef schema — based on ToolACE
# Figs 13/15/16, with documented extensions (``bool`` and ``enum`` are not in
# ToolACE's five-type vocabulary; ``results`` is sourced from ToolFlow Fig 2,
# not ToolACE). Shared by the synthesis + diversity prompts so the generator
# emits valid JSON.
_APIDEF_SCHEMA: str = """\
The API MUST be a JSON object with EXACTLY this shape:
{
  "name": "<dotted namespace, e.g. music.streaming.play>",
  "description": "<what the API does; embed defaults and constraints inline in this text>",
  "parameters": {
    "type": "dict",
    "properties": {
      "<param>": {"type": "integer|float|string|array|dict|bool", "description": "...",
                  "pattern": "<optional regex, string params only>",
                  "enum": ["<optional closed value set>"],
                  "items": {"type": "<element type>", ...}            // only if type == "array"
                  "properties": {"<field>": {...}, ...},              // only if type == "dict"
                  "required": ["<required nested field>", ...]}        // only if type == "dict"
    },
    "required": ["<required top-level param>", ...]
  },
  "results": {"type": "object", "properties": {"<field>": {"type": "...", "description": "..."}, ...}}
}
Rules: every parameter has a "type"; "required" lists names that ALSO appear in "properties";
"items" only on arrays; "properties"/"required" (nested) only on dicts; the "results" object
declares the returned value's shape."""


# ----------------------------------------------------------------------------
# Speciation pass 1 — one raw document -> (domain, [functionalities])
# ----------------------------------------------------------------------------
# [UNRESOLVED — ToolACE §2.1] — the extraction prompt is not released. This
# reconstruction realises the VERBATIM §2.1 mechanism: "Starting with API-related
# raw documents from the pretraining data (e.g., technical manuals, API
# documentation, product specifications, user guides, and tutorials), we prompt an
# agent powered by a frontier LLM to extract an API domain along with all possible
# API functionalities or use cases from each document."
DOC_EXTRACTION_PROMPT_TEMPLATE: str = """\
You are cataloguing the space of software APIs. Read the document below and extract \
(a) the ONE API domain it belongs to, and (b) ALL API functionalities or use cases the \
document implies — not only the ones it explicitly implements.

Each functionality must be a concrete capability a single API call could provide \
(e.g. "get the weather forecast", "get the stock price", "send an email"), NOT a broad \
category. Do not invent a domain broader than the document supports.

DOCUMENT:
\"\"\"
[document]
\"\"\"

Respond as JSON with EXACTLY this schema (output ONLY the JSON object, no prose):
{"domain": "<one short top-level API domain>",
 "functionalities": [{"label": "<short verb phrase>", "gloss": "<one-sentence purpose>"}, ...]}
If the document is not about an API or software service, return {"domain": "", "functionalities": []}.
"""


def render_doc_extraction_prompt(document: str) -> str:
    """Render the Speciation **pass 1** prompt (one raw document -> domain node).

    ``[UNRESOLVED — ToolACE §2.1]`` — the true extraction prompt is not released;
    this is a reconstruction of the mechanism §2.1 states in prose.
    """
    return DOC_EXTRACTION_PROMPT_TEMPLATE.replace("[document]", document)


# ----------------------------------------------------------------------------
# Speciation pass 2 — recursive context-tree expansion (ToolACE §2.1 / Fig 9)
# ----------------------------------------------------------------------------
# [UNRESOLVED — ToolACE §2.1 / Fig 9] — the TRUE recursion prompt is not released
# (Fig 9 is an image of the tree, not the prompt). This reconstruction asks the
# LLM to propose up to [max_children] sub-functionalities of a node, grounded in
# THAT NODE'S OWN ancestry (not a global seed blob), emitting a JSON list so the
# tree can be grown mechanically. ``[existing]`` carries the siblings already
# present so the model does not re-propose synonyms (the Adaptation step's
# "unique functionalities" property has to start here).
TREE_EXPANSION_PROMPT_TEMPLATE: str = """\
You are organising an API domain hierarchy. Propose concrete child functionalities \
that sit ONE level below the parent node. Each child must be strictly narrower than \
the parent, mutually distinct, and a useful capability a real API could offer.

Path from the root of the hierarchy to the parent:
[ancestry]

Parent node:
- label: [node_label]
- gloss: [node_gloss]

Children that ALREADY exist under this parent (do NOT repeat or paraphrase these):
[existing]

Propose at most [max_children] NEW children. Respond as JSON with EXACTLY this schema \
(output ONLY the JSON object, no prose):
{"children": [{"label": "<short functional name>", "gloss": "<one-sentence description>"}, ...]}
If the parent is already at the granularity of a single API call, return {"children": []}.
"""


def render_tree_expansion_prompt(
    ancestry: str, node_label: str, node_gloss: str, max_children: int,
    existing: str = "(none)",
) -> str:
    """Render the Speciation **pass 2** prompt (context-tree expansion).

    ``ancestry`` is the node's own root-to-parent path — ToolACE grows children
    of *this* node, so the node's context is what conditions the call (the prior
    version pasted a global seed-domain blob into every expansion instead, which
    both mis-grounded the call and re-sent the whole corpus once per node).

    ``[UNRESOLVED — ToolACE §2.1 / Fig 9]`` — the true recursion prompt is not
    released; this is a reconstruction (see the template note).
    """
    return (
        TREE_EXPANSION_PROMPT_TEMPLATE
        .replace("[ancestry]", ancestry)
        .replace("[node_label]", node_label)
        .replace("[node_gloss]", node_gloss)
        .replace("[existing]", existing)
        .replace("[max_children]", str(max_children))
    )


# ----------------------------------------------------------------------------
# Evolution — synthesize one ApiDef from a subtree path + an exemplar (ToolACE §2.1)
# ----------------------------------------------------------------------------
# [UNRESOLVED — ToolACE §2.1] — the synthesis prompt is not released. This
# reconstruction grounds the new API in the subtree path (the sampled context)
# and a real/synthesized exemplar API (the ApiExampleBuffer seed), per §2.1's
# "guided by ... both real and synthesized APIs".
API_SYNTHESIS_PROMPT_TEMPLATE: str = """\
You are designing a new synthetic API. Ground it in the given functional context and \
mirror the STRUCTURE of the exemplar API, but produce a DIFFERENT, self-consistent API \
that serves the functionalities below.

Where this sits in the API domain hierarchy (root -> ... -> parent):
[ancestry_path]

Functionalities this API must cover (an unordered set — they are siblings in the \
hierarchy, NOT a nesting path):
[functionalities]

Exemplar API to mirror (do NOT copy it — use it only as a structural guide; the new \
API must not reuse its name, its domain, or its parameter names):
[exemplar]

[_APIDEF_SCHEMA]

Respond with the new API as a SINGLE JSON object matching the schema above, and \
nothing else.
"""


def render_api_synthesis_prompt(
    ancestry_path: str, functionalities: str, exemplar: str
) -> str:
    """Render the Evolution prompt (synthesize one :class:`ApiDef`).

    The context arrives as TWO slots, because ToolACE's Adaptation step samples a
    *subtree* — an ancestry path plus a set of sibling functionalities. Rendering
    both through one ``a > b > c`` string (as the prior version did) told the model
    that siblings were ancestors of one another.

    ``[UNRESOLVED — ToolACE §2.1]`` — the synthesis prompt is not released; this
    is a reconstruction. ``exemplar`` is a JSON-serialised exemplar API from the
    :class:`~src.data.api_synthesis.ApiExampleBuffer`.
    """
    return (
        API_SYNTHESIS_PROMPT_TEMPLATE
        .replace("[ancestry_path]", ancestry_path)
        .replace("[functionalities]", functionalities)
        .replace("[exemplar]", exemplar)
        .replace("[_APIDEF_SCHEMA]", _APIDEF_SCHEMA)
    )


# ----------------------------------------------------------------------------
# Diversity indicators — the 4 VERBATIM ToolACE §2.1 mutation operators
# ----------------------------------------------------------------------------
# Each operator rewrites an ApiDef to introduce diversity. VERBATIM operator
# intent (ToolACE §2.1): (1) add new functionalities/parameters; (2) include
# additional constraints; (3) mutate parameter type; (4) update returned results.
# [UNRESOLVED — ToolACE §2.1] — the operator prompts are not released; these are
# reconstructions of the four named operators.
_ADD_FUNCTIONALITY_TEMPLATE: str = """\
Rewrite the given API to ADD diversity by introducing new functionalities or \
parameters (ToolACE diversity operator 1: "incorporating new functionalities and \
parameters"). Keep the API's core purpose; add one or two meaningful new \
parameters (or broaden its scope) that a caller might realistically need.

[_APIDEF_SCHEMA]

Input API:
[api_def]

Respond with the rewritten API as a SINGLE JSON object matching the schema, and nothing else.
"""

_ADD_CONSTRAINT_TEMPLATE: str = """\
Rewrite the given API to ADD diversity by including additional constraints on its \
parameters (ToolACE diversity operator 2: "including additional constraints"). Add \
a "pattern" (regex) or "enum" constraint to a suitable string parameter, or tighten \
an existing one, so the API exercises constrained-value handling.

[_APIDEF_SCHEMA]

Input API:
[api_def]

Respond with the rewritten API as a SINGLE JSON object matching the schema, and nothing else.
"""

_MUTATE_TYPE_TEMPLATE: str = """\
Rewrite the given API to ADD diversity by mutating one parameter's TYPE (ToolACE \
diversity operator 3: "mutating parameter types"). Change exactly one parameter to \
a different valid type, adjusting its description (and, for array/dict, its \
items/properties) so the API stays self-consistent.

[_APIDEF_SCHEMA]

Input API:
[api_def]

Respond with the rewritten API as a SINGLE JSON object matching the schema, and nothing else.
"""

_UPDATE_RESULTS_TEMPLATE: str = """\
Rewrite the given API to ADD diversity by updating its RETURNED RESULTS (ToolACE \
diversity operator 4: "updating returned results"). Modify the "results" schema so \
the API returns a different (but plausible) value shape for its output.

[_APIDEF_SCHEMA]

Input API:
[api_def]

Respond with the rewritten API as a SINGLE JSON object matching the schema, and nothing else.
"""


#: The four VERBATIM ToolACE §2.1 diversity operators as ``(name, template)``.
#: Order matches the paper's listing. Each template carries an ``[api_def]`` slot.
DIVERSITY_OPERATOR_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("add_functionality", _ADD_FUNCTIONALITY_TEMPLATE),
    ("add_constraint", _ADD_CONSTRAINT_TEMPLATE),
    ("mutate_type", _MUTATE_TYPE_TEMPLATE),
    ("update_results", _UPDATE_RESULTS_TEMPLATE),
)


def render_diversity_prompt(template: str, api_def: str) -> str:
    """Render one diversity-operator prompt by injecting ``api_def`` + the schema."""
    return (
        template
        .replace("[_APIDEF_SCHEMA]", _APIDEF_SCHEMA)
        .replace("[api_def]", api_def)
    )
