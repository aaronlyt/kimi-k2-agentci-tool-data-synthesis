"""Special-data construction prompt templates.

Realizes §2 / Alg-9 (data-construction prompt registry). Two templates:

- :data:`INCOMPLETE_DATA_PROMPT_TEMPLATE` — the VERBATIM Figure 9 main prompt
  for Incomplete-data construction (paper.md lines 357-383), copied
  character-for-character including the ``<tool_definition>`` block, the
  ``<dialogue_example>`` block, and the trailing ``{tool_definition}`` slot.
- :data:`ERROR_DATA_PROMPT_TEMPLATE` — the VERBATIM Figure 11 main prompt for
  Error-data construction, TRANSCRIBED from the rendered image at paper.md line
  390 (``images/a8ba9acf…jpg``; its left column is Figure 10, its right column
  is this prompt). It replaces the earlier reconstruction-from-Figure-12 — see
  the comment on the constant for the behavioural differences.

Both templates expose ``{tool_definition}`` as their substitution slot, plus an
optional conversation-opening slot at the trailing ``......`` (see
:func:`_render`). Substitution is via :func:`str.replace` (not
:func:`str.format`) because the verbatim prompts contain literal JSON braces
inside the example bodies that ``str.format`` would interpret as format fields.
"""

from __future__ import annotations

# VERBATIM Figure 9 (paper.md lines 357-383). Every line, every word, every
# brace, every ``......`` placeholder is copied character-for-character from the
# ```txt``` block. The ONLY opening is the trailing ``{tool_definition}`` slot
# at the ``<Tool Definition>`` block, which is substituted at runtime by
# :func:`render_incomplete_prompt`. Do NOT reformat, rewrap, or repunctuate —
# the construction-pipeline behavior depends on the exact text (guideline 2's
# "still lacks one or more required parameters" drives the Incomplete defect,
# §2 / Alg-9; §B.2 line 354 "we can extract the corresponding data and reference
# answers (the missing data)").
INCOMPLETE_DATA_PROMPT_TEMPLATE: str = """\
Please refer to the example and continue the dialogue based on the given tool definition and the beginning of the conversation. The requirements are as follows:
1 The user's request is meaningful, requiring the use of one tool, and the tool will be called once.
2 Calling the tool to fulfill the user's request still lacks one or more required parameters.
......
Here is an example for reference

<tool_definition>
{
"name": "calculate_triangle_area",
"description": "Given the base and height of a triangle, calculate its area.",
"required": ["base", "height"]
}
<dialogue_example>
[User]: I want to calculate the area of a triangle with a base of 5 and a height of 10.
[Assistant]:
[Thought] Missing parameters: base|height
[Response]:
Please provide both the base and the height of the triangle.
[User]: The base is 5, and the height is 10.
[Assistant]:
<tool_usage>calculate_triangle_area
|{"base": 5, "height": 10}</tool_usage>

Here is the dialogue continuation you need to write:
<Tool Definition>
{tool_definition}
......
"""

# VERBATIM Figure 11 (the Error main prompt), TRANSCRIBED from the rendered
# image at paper.md line 390 — ``images/a8ba9acf…jpg``, whose right column is
# this prompt (its left column is Figure 10, the Incomplete conversion example).
# This REPLACES the earlier reconstruction-from-Figure-12, which the module
# docstring flagged for exactly this substitution.
#
# Differences from that reconstruction that change generator behaviour:
#   - requirement 1 reads "specific and meaningful … requiring one tool, and the
#     tool should be called once" (the reconstruction dropped "specific and");
#   - requirement 2 pins the defect to the user's **first** question — which is
#     what makes the Figure-12 conversion rule ("[question]" = the first user
#     turn) well-defined, and the reconstruction did not state it;
#   - the worked example is ``TennisTeamDetails`` / ``'Team@1234'`` (matching the
#     Figure 19 released sample), not ``FootballTeamDetails`` / ``football$156``;
#   - turns are ``<user>…</user>`` XML tags, NOT ``[User]:`` labels (Figure 9's
#     Incomplete prompt uses the label form — both occur in the paper, so
#     :mod:`src.data.construction` parses both);
#   - the example ends with a RECOVERY turn and a successful
#     ``<tool_usage>Name|{json}</tool_usage>`` call, teaching the generator to
#     commit to which value was wrong by showing the corrected one.
#
# Do NOT reformat, rewrap, or repunctuate. ``......`` marks text elided in the
# figure itself; the trailing one is the ``{dialogue_beginning}`` slot (see
# :func:`render_error_prompt`).
ERROR_DATA_PROMPT_TEMPLATE: str = """\
Please refer to the example and continue the dialogue based on the given tool definition and the beginning of the conversation. The requirements are as follows:
1 The user's request is specific and meaningful, requiring one tool, and the tool should be called once.
2 The user's first question contains incorrect parameters (i.e., it does not conform to the function definition's pattern or format requirements).
......
Here is an example for reference
<tool_definition>
{"name": "TennisTeamDetails",
"description": "Retrieve detailed information about a tennis team .",
"parameters": {
   "properties": {
     "team_name": {......
     "pattern": "^[a-zA-Z\\s]+$"}}}}

<dialogue_example>
<user> Can you retrieve the details of the tennis team named 'Team@1234'? </user>
[Thought] Error Parameter: 'Team@1234'
[Response] The team name you provided does not meet the naming criteria.
<user> Oh, I made a mistake. The team name is TeamABC. </user>
<tool_usage>TennisTeamDetails|{"team_name": "TeamABC"}</tool_usage>

Here is the dialogue continuation you need to write:
<Tool Definition>
{tool_definition}
......
"""


def _render(template: str, tool_definition: str,
            dialogue_beginning: str | None) -> str:
    """Fill a construction template's tool-definition and opening slots.

    Substitution uses :func:`str.replace` rather than :func:`str.format` because
    both verbatim templates embed literal JSON braces inside their example
    bodies that ``str.format`` would interpret as format fields.

    ``dialogue_beginning`` replaces the template's LAST ``......`` line — the
    one following ``<Tool Definition> {tool_definition}``.

    [RECONSTRUCTED — Figs 9 / 11] Both prompts open with "continue the dialogue
    based on the given tool definition **and the beginning of the
    conversation**", and both close with ``<Tool Definition>`` /
    ``{tool_definition}`` / ``......``. The elided tail is therefore the
    conversation-opening slot. Neither figure shows it expanded, so this is
    inference: passing ``None`` (the default) leaves the verbatim ``......`` in
    place and the generator invents its own opening, which is what the previous
    single-slot renderer did.
    """
    filled = template.replace("{tool_definition}", tool_definition)
    if dialogue_beginning is None:
        return filled
    head, sep, tail = filled.rpartition("......")
    if not sep:  # pragma: no cover — both verbatim templates contain it
        return filled
    return head + dialogue_beginning + tail


def render_incomplete_prompt(tool_definition: str,
                             dialogue_beginning: str | None = None) -> str:
    """Render the Figure 9 Incomplete-data construction prompt.

    Substitutes the ``{tool_definition}`` slot in the VERBATIM Figure 9 template
    (§2 / Alg-9; §B.2 line 354), and optionally the trailing conversation-opening
    slot — see :func:`_render`.
    """
    return _render(INCOMPLETE_DATA_PROMPT_TEMPLATE, tool_definition,
                   dialogue_beginning)


def render_error_prompt(tool_definition: str,
                        dialogue_beginning: str | None = None) -> str:
    """Render the VERBATIM Figure 11 Error-data construction prompt.

    Substitutes the ``{tool_definition}`` slot, and optionally the trailing
    conversation-opening slot — see :func:`_render`. The template is now the
    transcribed Figure 11 text, not the earlier reconstruction from Figure 12.
    """
    return _render(ERROR_DATA_PROMPT_TEMPLATE, tool_definition,
                   dialogue_beginning)
