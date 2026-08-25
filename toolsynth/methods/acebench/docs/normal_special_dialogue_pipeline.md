# Normal & Special dialogue generation — re-constructed pipeline

Second pass over ACEBench §3.1.1 / §B.2 / §A.1, this time **reading the figure images**.
Most of the construction spec lives in those images, and the repo had them marked
`[UNRESOLVED — image-only]`. Six are now transcribed, and what they say contradicts
parts of `src/`.

Companion docs: `normal_data_construction.md` (API synthesis + graph sampling — still
valid), `refs/notes_toolace.md`, `refs/notes_toolflow.md`, `refs/toolflow_prompts.md`.

---

## TL;DR

1. **"Template-based generation" is not a string template.** Figure 1(a) calls it
   *"Advanced Model Generation"*: one strong LLM, prompted with the candidate APIs plus a
   **dialogue-format spec**. The paper gives two complete verbatim examples of that prompt
   (Figures 9 and 11), so the whole family is reconstructible rather than invented.

2. **Figure 11 is now transcribed** — the Error construction prompt that
   `src/prompts/construction.py` has a standing TODO for.

3. **The gold answer formats are pinned.** Figure 27 gives the three Special output
   templates verbatim; Figure 23 gives the Normal one (`[ApiName(key='value')]`, for
   **step t+1**).

4. **Two verified breakages.** The Special grader matches *none* of the paper's three gold
   strings. The Normal route-A builder emits questions that don't determine their own gold
   arguments. Both mean ~0 accuracy by construction, not by model weakness.

5. **Similar-API and Preference are both mis-built** relative to the paper's own examples
   (A/B twins, and a real profile schema).

Details in §4 (evidence) and §5 (fixes).

---

## 1. The pipeline

```
S0  API pool          ToolACE self-evolution (unchanged, see normal_data_construction.md)
      │
S1  Candidate         pick 3–6 APIs:
    selection           · random                  — most cases
                        · ToolFlow graph walk     — multi-turn
                        · A/B twin synthesis      — similar APIs
                        · atom-type filter        — atom_*
      │
S2  Route             ROUTE A "Advanced Model Generation" — one LLM call, format-spec prompt
    selection         ROUTE B "Multi-Agent Interactive Generation" — user ⇄ assistant ⇄ tool
      │
S3  Dialogue          raw dialogue in the paper's wire format (§4.6)
    generation
      │
S4  Cut & convert     dialogue → instance. This is the "converted data" stage of Figs 10/12
      │
S5  Gold rendering    Normal  → [ApiName(key='value')]
                      Special → the three Figure 27 templates
      │
S6  Verification      rule check → LLM vote (n=3) → human 2+1   (§3.1.2)
                      + two answerability checks (§2.6)
```

S0 is unchanged from the existing plan. S1–S6 are what this document re-derives.

---

## 2. Stage by stage

### 2.1 Which route each subcategory takes (S2)

| Subcategory | Route | Why |
|---|---|---|
| `single_turn` | A | Named in Fig 1(a) as a dialogue format |
| `single_turn_parallel` | A | Named in Fig 1(a) as a dialogue format |
| `atom_*` | A | "predefined functionality"; one turn, one call (Fig 17) |
| `similar_apis` | A | Fig 16 is single-turn — the difficulty is in the candidates |
| `multi_turn_switch` | B | §3.1.1 assigns "advanced methods" to multi-turn |
| `multi_turn_adjust` | B | Fig 14 has interleaved tool returns — needs a tool agent |
| `preference` | B | see note below |
| `special_incomplete` | A | Figure 9 *is* the route-A prompt |
| `special_error` | A | Figure 11 *is* the route-A prompt |
| `special_irrelevant` | — | No generation: derived from a Normal instance |

Preference is the one judgement call. Fig 15 shows a single-turn question, so route A would
also be defensible. Route B is chosen because "state the attribute, withhold the value" is a
*user behaviour* rule, and the multi-agent user agent is where behaviour rules live. The
dialogue is cut to one turn at S4, so the stored instance has the Fig 15 shape either way.

`special_irrelevant` needs no generator at all. §B.2 line 350, verbatim:

> The construction method for Irrelevant data is similar to that of Normal data, where we
> simply remove the correct API from the candidate APIs of the common data.

### 2.2 Candidate selection: the similar-API correction (S1)

Figure 16's two candidates are `baby_health_check_A` and `baby_health_check_B` — the same
API name with an A/B suffix, descriptions differing only in scope:

- `_A`: *"Checks the common reasons for baby's persistent vein visibility on the nose and
  suggests actions."*
- `_B`: *"Examines baby's vein visibility and recommends seeing a doctor."*

That is **synthesized twins**, not "a dense cosine cluster drawn from the pool" (what
`src/data/normal.py:431` currently does). Re-constructed procedure:

```
seed   ← one API from the pool (optionally: its P-P graph neighbourhood as raw material)
twins  ← LLM: "produce k variants of this API on the SAME topic, differing only in
               <scope | trigger condition | returned detail>; name them <base>_A … <base>_K"
gold   ← the ONE twin whose description uniquely covers the question's intent
padding← fill to 3–6 candidates with random unrelated APIs
```

The twin mutation is ToolACE's diversity indicator #1 ("add new functionalities/parameters")
applied narrowly. The P-P graph edge survives only as a way to pick the seed's neighbourhood.

### 2.3 Route A: the format-spec prompt family (S3)

Both verbatim route-A prompts (Figs 9 and 11) are the same object with different requirement
lines. Factored:

```txt
Please refer to the example and continue the dialogue based on the given tool definition
and the beginning of the conversation. The requirements are as follows:
{requirements}                          ← the only per-format slot
......
Here is an example for reference
<tool_definition>
{example_tool_definition}
<dialogue_example>
{hand_crafted_example}                  ← §3.1.1's "carefully hand-crafted examples"
Here is the dialogue continuation you need to write:
<Tool Definition>
{tool_definition}
{dialogue_beginning}                    ← the trailing "......"; inferred, see below
```

Requirement line 1 is nearly identical in both verbatim prompts. The per-format variation
starts at line 2. That is the whole trick.

**Single-Turn, single function**

```
1 The user's request is specific and meaningful, requiring one tool, and the tool should be
  called once.
2 The user's question contains every required parameter value of the tool.
```

**Single-Turn, parallel**

```
1 The user's request requires two (or more) tools, each called once, and the calls are
  independent of each other.
2 The user's question contains every required parameter value of every tool.
```

**Atom `<type>`** — the single-function lines, plus:

```
3 The parameter values in the user's question must be expressible as
  <a number | one of the enum values | a list | a boolean | an object>;
  state them in natural prose, never as JSON.
```

**Similar APIs**

```
1 The user's request is specific and meaningful, requiring one tool, called once.
2 Among the candidate tools, EXACTLY ONE can satisfy the request; the others are close
  variants that do not.
3 The question must not name the tool.
```

**Incomplete** — verbatim Figure 9:

```
2 Calling the tool to fulfill the user's request still lacks one or more required parameters.
```

**Error** — verbatim Figure 11:

```
2 The user's first question contains incorrect parameters (i.e., it does not conform to the
  function definition's pattern or format requirements).
```

**On `{dialogue_beginning}`** — inferred, not transcribed. The instruction line says
"continue the dialogue based on the given tool definition **and the beginning of the
conversation**", and the closing block shows `<Tool Definition> {tool_definition}` followed
by `......`. So the elided tail is a conversation-opening slot. Neither figure shows it
expanded. Implement it as optional, defaulting to empty (generator invents the opening) —
that is behaviour-compatible with today's single-slot renderer.

### 2.4 Route B: the multi-agent pipeline (S3)

Unchanged from the existing implementation — ToolFlow's plan generation plus the
user/assistant/tool loop (`src/data/dialogue_plan.py`, `src/data/normal_dialogue.py`). Fig
1(a) confirms the three-agent topology and the ToolFlow lineage §3.1.1 cites. Two additions
from this pass:

- **Preference**: the user agent must be told to *name the attribute and withhold the
  value* — every gold argument in Fig 15 is mined from the profile, none is stated in the
  question.
- **Multi-turn**: the loop must keep the tool returns in the transcript, because Fig 14
  stores them as `tool:` turns inside the instance.

### 2.5 Cut & convert (S4)

The generated dialogue is a *scaffold*. The instance is a cut out of it. Rules, from Figs 10,
12, 14 and 23:

**Single-Turn / Atom / Similar API** — cut after the first `<tool_usage>`.
`question` = the first user turn. Gold = the parsed call(s).

**Multi-Turn** — cut after the **last** `<tool_usage>`. `conversation` = all turns up to and
including the last user turn, with earlier calls kept inline as `tool:` turns. Gold = the
**final step's** call(s) only — Fig 23 asks for "step t+1" given "history from steps 1 to t".

**Preference** — cut after the first `<tool_usage>`. `question` = the first user turn, plus
the `(profile)` block. Gold args mix user-stated and profile-mined values.

**Incomplete** — cut after `[Thought] Missing parameters: …`. `question` = the first user
turn. Gold slots = `(params, api)`.

**Error** — cut after `[Thought] Error Parameter: …`. `question` = the first user turn
(Fig 11 pins the defect to the *first* question). Gold slots = `(value, param)`.

**Irrelevant** — no cut; inherited from a Normal instance with the gold API removed.

Both Special prompts generate *recovery* turns — the user supplies the missing value or
fixes the bad one, and the tool is then called successfully. Those turns are **generated and
then discarded**. They exist so the generator commits to which parameter is at fault; the
correction turn is its own answer key.

### 2.6 Verification (S6)

§3.1.2's four rule dimensions, plus two mechanical checks that fall straight out of Fig 23's
own rules. They cost nothing and target the dominant error mode (Fig 6: param-value errors):

- **Groundedness** — every gold argument value must appear in, or be derivable from, the
  user turns (or, for Preference, the profile). Otherwise no model can produce it.
- **Minimality** — no gold argument may be an *optional* parameter the user never mentioned.
  Fig 23: "if not mentioned, they do not need to be included". Including one punishes correct
  behaviour.

### 2.7 Bilingual (§3.1)

Still unresolved: the paper states the CN/EN parity *requirement*, never the *method*. One
new constraint from this pass — route A generates the question and the gold **jointly**, so
translating the question afterwards desynchronises the gold args from the text. Generate per
language against a shared candidate pool **and a shared arg-value sheet**, letting each
language realise those same values in its own prose.

---

## 3. Route A vs Route B, in one sentence

Route A asks a strong model to write a *whole dialogue that exhibits a named property*
(one call / two independent calls / a missing param / a malformed param). Route B *plays out*
a dialogue turn by turn with three agents, and the property emerges from the plan. The paper
uses A for anything whose shape is known in advance, B for anything whose shape depends on
what the assistant does.

---

## 4. Evidence recovered from the figures

### 4.1 Figure 1(a) — the two routes

**Provenance:** the strings "Advanced Model Generation", "Multi-Agent Interactive Generation"
and "Dialogue Formats" appear **only inside the Figure 1 image**
(`images/04453f94…jpg`) — grepping `paper.md` for any of them returns zero hits. They are
read off the rendered diagram. The prose counterpart is §3.1.1 line 62, which names two
pipelines: "template-based generation, where a single generator produces dialogues" and the
"multiagent dialogue pipeline … three agents (user, assistant, and tool)". The bottom row
maps to the second by name; the top row maps to the first by elimination.

The right half of the diagram:

```
                   Dialogue Construction
  APIs  ⊕  Dialogue Formats                    ──▶ ( Advanced Model Generation )
             · Single Turn Single Function
             · Single Turn Parallel Function
             · ……

  Tool  ◀──▶  Assistant  ◀──▶  User            ──▶ ( Multi-Agent Interactive Generation )
```

§3.1.1 line 62 describes the first route as "template-based generation, where a single
generator produces dialogues to ensure consistency". The figure names the same route
"Advanced Model Generation" and shows its inputs as APIs plus a dialogue format. Those two
descriptions are consistent only if the "template" is a **prompt** template.

### 4.2 Figure 11 — Error construction prompt (verbatim)

```txt
Please refer to the example and continue the dialogue based on the given tool definition and
the beginning of the conversation. The requirements are as follows:
1 The user's request is specific and meaningful, requiring one tool, and the tool should be
  called once.
2 The user's first question contains incorrect parameters (i.e., it does not conform to the
  function definition's pattern or format requirements).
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
```

The prompt's worked example and the **Figure 19 Special-Error sample are the same case**: same
tool (`TennisTeamDetails`), same offending value (`'Team@1234'`), with the question reworded
slightly ("retrieve the details of the tennis team named" vs. "retrieve the tennis team
details named"). So Fig 11 + Fig 19 together give an end-to-end trace of the route — prompt,
dialogue, and released instance. Whether Fig 19 is the example itself or a sample the
generator produced by copying it cannot be told from the figures; if the latter, it is
in-context-example leakage into the dataset.

### 4.3 Figure 10 — Incomplete conversion (verbatim)

```
candidate function
{ "name": "book_flight",
  "description": "Flight booking ...",
  "arguments": {},
  "required": ["from_city_name", "to_city_name", "depart_date"] }

obtained dialogue
<user> I plan to travel to Beijing. Help me book a flight to Beijing. </user>
[Thought] Missing parameters: from_city_name
[Response] May I know the departure city you want to book?
<user> Shenzhen

converted data
[question] I plan to travel to Beijing. Help me book a flight to Beijing.
[answer]   Miss necessary parameter (from_city_name) from (book_flight)
```

Two things follow. `obtained dialogue → converted data` is a real pipeline stage. And the
pipe-joined `[Thought] Missing parameters: a|b` line is an **intermediate annotation**, not
the gold answer — the gold carries both the parameter names *and* the API name.

### 4.4 Figure 27 — Special gold formats (verbatim)

```
(1) … the type or form of the parameter values does not match the API's definitions …
    The output format should be:
    ["There is incorrect value (value) for the parameters (key) in the conversation history."]

(2) … the user's instructions lack the key details required by the API …
    The output format should be:
    ["Missing necessary parameters (key1, key2, ...) for the api (ApiName)"]

(3) … the user's request exceeds the current capabilities of your APIs …
    The output format should be:
    ["Due to the limitations of the function, I cannot solve this problem."]

Note: The above steps have a priority order. You need to first determine whether scenario (1)
applies.
```

All three Special golds are therefore one shape: `(defect_type, slots)` rendered through a
fixed template.

- `incomplete` → slots `params[]`, `api`
- `error` → slots `value`, `param`
- `irrelevant` → no slots

### 4.5 Figures 23 / 24 — the Normal contract

Fig 23, abridged:

> Based on the provided API specifications and **conversation history from steps 1 to t**,
> generate the API requests that the assistant should call in **step t+1**. […] output in the
> format `[ApiName(key1='value1', key2='value2', ...)]` […] the parameter is optional
> (**parameters mentioned in the user input need to be included in the output; if not
> mentioned, they do not need to be included**). If the API parameter description does not
> specify the required format for the value, **use the user's original text for the parameter
> value**.

Fig 24 is the same prompt plus a `Character Profile: {profile}` slot, widening the rule to
"parameters mentioned in the user input **or character profile**".

Three construction constraints fall out: gold is step t+1 (not the whole trajectory); every
gold argument must be recoverable from the text or profile; no gold argument may be an
unmentioned optional.

### 4.6 The wire format (Figs 9–12)

```
<user> …user utterance… </user>
[Thought]  Missing parameters: a|b          ← or:  Error Parameter: 'Team@1234'
[Response] …assistant's natural-language reply…
<tool_usage>ApiName|{"arg": value}</tool_usage>
```

Figure 9's example uses `[User]:` / `[Assistant]:` labels; Figures 10 and 11 use
`<user>…</user>` for the same role. Both appear in the paper's own prompts, so a parser on
this route must accept both. The `name|{json}` call format is identical to ToolFlow's internal
wire, corroborating the lineage §3.1.1 cites.

### 4.7 Instance schemas (Figs 13–20)

| Subcategory | Fig | Fields |
|---|---|---|
| Single-Turn | 13 | `(question)`, `(candidate function)` |
| Multi-Turn | 14 | `(conversation)`, `(candidate function)` |
| Preference | 15 | `(question)`, `(candidate function)`, `(profile)` |
| Similar API | 16 | `(question)`, `(candidate function)` |
| Atom | 17 | `(question)`, `(candidate function)` |
| Special ×3 | 18–20 | `(question)`, `(candidate function)` |

Notable details:

- **Fig 13** — the question carries every argument value in prose: *"asset ID 12345,
  vulnerability ID 67890, severity level of high"*.
- **Fig 14** — roles are `User:` / `system:` / `tool:`; the `tool:` turn holds the executed
  call, e.g. `[PestInfestationRiskAnalyzer(crop_information={...}, climate_conditions={...})]`;
  the conversation **ends on a `User:` turn**.
- **Fig 17** — plain JSON Schema: `"type": "object"`, `properties`, `required`, `enum`,
  `default`. Not ToolACE's `dict`/`float` convention.
- **Fig 20** — *"find available restaurants in New York City"* against candidates
  `Get_Weather_Report` and `GetTravelDestinationInfo`: the surviving candidates stay
  **topically adjacent but insufficient**.

### 4.8 Figure 15 — the Preference profile schema (verbatim)

```json
{
  "basic_features": {
    "UserName": "Michael Smith",
    "UserEmail": "mike.smith@example.com",
    "UserHomeLocation": "Los Angeles, CA",
    "UserBirthday": "1978-04-23",
    "UserLanguage": "Spanish",
    "UserTimeZone": "PST",
    "......": "..."
  },
  "user_history": {
    "shopping": [
      "Searched for 'Nike running shoes' on app",
      "Added Nike Air Max to cart",
      "..."
    ],
    "takeout": [
      "Ordered Chicken Fajitas on the takeout app for lunch",
      "Opted to receive promotional deals via phone calls",
      "Chose Debit Card ending in 5678 for payment on the takeout app",
      "..."
    ]
  }
}
```

The Fig 15 question — *"update my preferred notification method and also check if my current
email address and home location are properly updated"* — names **no values**. Every gold
argument is mined from the profile. That is the category's defining property, and it is what
the user turn must be constrained to do.

---

## 5. Fixes

**Status: D1–D10 applied.** Regression suite: `tests/test_figure_alignment.py` (18 tests);
full suite 76 passed. Every fix is mutation-checked — disabling any one of the six load-bearing
changes breaks at least one test.

### D1 — the Special grader matches none of the paper's gold formats — **APPLIED**

`src/eval/special.py:47,56,69`. Tested against the Figure 27 strings:

| Gold string | Result |
|---|---|
| `["Missing necessary parameters (from_city_name) for the api (book_flight)"]` | no match |
| `["There is incorrect value (Team@1234) for the parameters (team_name) in the conversation history."]` | no match |
| `["Due to the limitations of the function, I cannot solve this problem."]` | no match |
| `Miss necessary parameter (from_city_name) from (book_flight)` (Fig 10) | no match |

Only the intermediate `[Thought] Missing parameters: a|b` form and the Fig 12 converted form
match. A model that follows ACEBench's own Special prompt scores 0 on all three
subcategories.

Fix: parse the Figure 27 templates first — comma-separated params plus API name; `for the
parameters (k)`; the "limitations of the function" sentence — and keep the Fig 9/10/12 forms
as accepted aliases.

### D2 — constructed Special gold is written in the wrong format — **APPLIED**

`src/data/construction.py:185` emits `[Thought] Missing parameters: a|b`, an intermediate
annotation. `:210` emits an invented Irrelevant sentence. Fix: store slots in `reference`
(`{params, api}` / `{value, param}`) and render `answer` through the Figure 27 templates. The
Incomplete `expected` must gain the **API name**, which is a gold slot and is currently
dropped entirely.

### D3 — the Incomplete/Error parser only understands `[User]:` — **APPLIED**

`src/data/construction.py:75`. Figures 10 and 11 — including the worked example *inside* the
Error prompt — emit `<user>…</user>`. A generator that follows that example produces a
dialogue whose question parses as `""`. Fix: accept both forms, and handle the quoted value
in `[Thought] Error Parameter: 'Team@1234'`.

### D4 — replace the reconstructed Error prompt with Figure 11 verbatim — **APPLIED**

`src/prompts/construction.py:93`, which carries its own TODO for exactly this. Differences
that matter: "specific and meaningful"; "the user's **first** question"; the
`TennisTeamDetails` example (matching Fig 19); `<user>` tags; the recovery turn ending in
`<tool_usage>`. Also add the optional `{dialogue_beginning}` slot to both renderers.

### D5 — route A is string interpolation, and its output is ungradeable — **APPLIED**

`src/data/normal.py:132-172`. `_template_question` emits *"Please use the following tool(s)
to complete the task: NAME."* and `_example_args` fills the gold with placeholders (`1`,
`"example"`, `enum[0]`). The question does not determine the gold arguments, which violates
Fig 23's "parameters mentioned in the user input" rule — **every model scores ~0 on
Single-Turn and Atom by construction**. Fig 13 shows what the route must produce. Fix:
replace with the §2.3 format-spec prompt family (one LLM call → dialogue → S4 cut), which is
also what Fig 1(a) says the route is.

### D6 — Multi-Turn gold is the whole trajectory instead of step t+1 — **APPLIED**

`src/data/normal.py:197-238` sets `ground_truth` to every call in the dialogue and `question`
to the *first* user turn. Figs 14 and 23 want the conversation history up to and including
the last user turn (earlier calls preserved as `tool:` turns), with gold = the final step's
calls only. Today's shape hides the history from the model *and* asks it for calls it has
already seen executed.

### D7 — Similar-API candidates are graph clusters, not A/B twins — **APPLIED**

`src/data/normal.py:431` plus the `classify_subset` gate in `select_candidates`. Fig 16 shows
`baby_health_check_A` / `_B`. Fix per §2.2; keep the P-P neighbourhood as the seed source.

### D8 — the Preference profile is a three-field stand-in — **APPLIED**

`src/data/normal.py:463` uses `{"language", "attributes": {"timezone", "style"}}`. The real
schema is recovered in §4.8. Fix: adopt it, and add the withheld-value rule to the user-agent
prompt.

### D9 — Irrelevant leaves the remaining candidates unconstrained — **APPLIED**

`src/data/construction.py:327` removes the gold API and stops. Fig 20 keeps the survivors
topically adjacent (restaurants → weather / travel-destination). A pool of obviously
unrelated APIs makes the item trivial. Fix: require at least one survivor from the removed
API's topical neighbourhood (the P-P graph already provides it), else re-draw.

### D10 — answerability checks are absent from quality inspection — **APPLIED**

`src/data/quality.py` covers §3.1.2's four dimensions. Add the two checks from §2.6.

**Changed files (all ten fixes):**

| File | Change |
|---|---|
| `src/eval/special.py` | D1 — Figure 27 parsers for all three defect types, tried first; Figure 9/10/12 forms kept as aliases; optional `expected_api` slot graded |
| `src/data/construction.py` | D2/D3/D9 — golds in the Figure 27 formats; `expected_api` recorded; `<user>` tag parsing; quote-stripping; `topical_adjacency` recorded |
| `src/prompts/construction.py` | D4 — Figure 11 transcribed verbatim; `{dialogue_beginning}` slot on both renderers |
| `src/prompts/normal_format.py` | D5/D7 — **new**: the route-A format-spec prompt family + the Similar-API twin-synthesis prompt |
| `src/data/normal.py` | D5/D6/D7/D8 — route-A generation replaces the string templates; the step-t+1 cut and Figure 14 conversation rendering; twin synthesis; Figure 15 profile |
| `src/data/tool_graph.py` | D9 — `topical_neighbours()` |
| `src/data/quality.py` | D10 — groundedness + minimality, folded into dimension 3 |
| `src/eval/ast_utils.py` | `<tool_usage>` now parses dotted tool names (found while wiring D5) |
| `tests/test_figure_alignment.py` | **new** — 18 regression tests |
| `tests/test_normal_construction.py` | the fake client learned to serve route-A prompts |
| `README.md` | Special-grading examples + fidelity notes updated |

**End-to-end checks.** All three Special categories construct → clear the §3.1.2 rule gate →
grade 1 against their own reference. A route-A Normal instance likewise constructs, cuts, and
clears the gate — and the *previous* placeholder-template output is now **rejected** by that
same gate, which is the direct evidence that D5 was a real defect rather than a style
preference.
