# ToolFlow — Implementation-Grade Extraction Notes

> ## ⚠️ CORRIGENDUM (post-audit — read first)
>
> A fidelity audit against the PDF found **three errors** in this notes file that had propagated
> into the plan; all are corrected in `normal_data_construction.md`, and the verbatim prompts are
> now transcribed in `refs/toolflow_prompts.md`:
> 1. **Algorithm 1 was mis-transcribed.** Real line 8 is `v_j ← Uniform(N(v_i))` (ALL neighbours),
>    and the `if v_j ∉ V̂` guard is **load-bearing**, not a no-op. Corrected block below.
> 2. **"All 5 prompt templates are image-only" is FALSE.** Tables 14–18 are **full text** in the
>    PDF (table numbers are 14–18, not 8–12). Transcribed into `refs/toolflow_prompts.md`.
> 3. **The `{id,type,intent}` plan schema is fabricated.** Table 14 emits a numbered plain-text
>    list (`N. Tool Call Request | Chitchat : <prose>`) plus a `[tgt_turn_num]` input.
>
> Treat the per-section text below as background; where it conflicts with this corrigendum, the
> corrigendum + `normal_data_construction.md` + `refs/toolflow_prompts.md` are authoritative.

Source: ToolFlow: Boosting LLM Tool-Calling Through Natural and Coherent Dialogue Synthesis.
Wang, Zeng, Liu, Li, Wang, Shang, Jiang, Liu, Wong. CUHK + Huawei Noah's Ark Lab.
arXiv:2410.18447 (v1 Oct 2024; v2 17 Mar 2025). Published NAACL 2025 (Long).
PDF: `refs/ToolFlow_2410.18447.pdf` (in this repo). Verbatim prompts: `refs/toolflow_prompts.md`.

Page citations below use the PDF's printed page numbers (the PDF is 18 pages; main body
pp.1-9, appendix pp.10-18). Citations look like "(p.3)".

---

## Pipeline Overview

Three-stage "sampling → planning → generation" pipeline (stated verbatim in §3 intro, p.3,
and reinforced in the contributions, p.2):

1. **Graph-based Sampling** — pick a subset of `n` related tools from a pool of ~16,000
   RESTful APIs (sourced from ToolBench, Qin et al. 2023) by walking a precomputed
   *tool graph*.
2. **Dialogue Plan Generation** — an LLM (GPT-4) turns the tool subset into a *dialogue
   plan*: an ordered list of user requirements (some tool-using, some chitchat/non-tool)
   that will drive the multi-turn flow.
3. **Multi-Agent Dialogue Synthesis** — three LLM-backed agents (`user`, `assistant`,
   `tool`) take turns producing one dialogue following the plan, until the plan is
   exhausted or a turn cap is hit. A rule-based filter drops malformed outputs.

End-to-end scale (p.2 abstract; p.4 §3.4; p.5 Table 1): **8,000 synthetic dialogues**,
~8M tokens total, used to SFT LLaMA-3.1-8B-Instruct. Tool pool: **>16,000 RESTful APIs**
from ToolBench. Generator LLM: **GPT-4** ("Multiple versions of GPT-4 are randomly
selected for each dialogue, potentially enhancing diversity." — Table 1 note, p.5).
Tool-format standardization: a LLaMA-3.1-8B is prompted to convert every ToolBench API
to OpenAI-Function-Calling-style JSON (Figure 2, p.4).

The ablations studied (Table 1, p.5) cross two factors {Graph on/off} × {Plan on/off},
yielding four 8k-dialogue datasets = 32k dialogues total (used later for correlation
analysis, §6 p.7).

---

## Graph Construction  (§3.1.1, p.3)

**What it is.** An **undirected, unweighted** graph `G = (V, E)`:
- **Nodes** `v_i ∈ V`: one node per **tool** (i.e. per API). `|V| = N` (~16,000).
- **Edges** `e_{i,j} ∈ E ∈ {0,1}`: an edge exists iff tool `i` and tool `j` are
  "related" by parameter/return-value similarity. No edge weights; no direction.

**Edge rule (verbatim from Eq. 2, p.3).** An edge is added when **any one** of the
following holds:
- **P-P similarity** — ∃ parameter `p_k^i` of `v_i` and parameter `p_l^j` of `v_j` with
  cosine similarity `cos(p_k^i, p_l^j) > τ`; OR
- **P-R similarity** — ∃ return value `r_k^i` of `v_i` and parameter `p_l^j` of `v_j`
  with `cos(r_k^i, p_l^j) > τ`.

```
e_{i,j} = 1  if  ∃ p_k^i ⊆ v_i, p_l^j ⊆ v_j : cos(p_k^i, p_l^j) > τ
              or  ∃ r_k^i ⊆ v_i, p_l^j ⊆ v_j : cos(r_k^i, p_l^j) > τ
        = 0  otherwise
```
(for `i, j = 1…N`, `i ≠ j`). `⊆` means "is a parameter/return-value of".

**Embedding details (p.3).**
- Each parameter or return value is rendered to a string via the template
  `"(Name): (Description)"` — e.g. `"Date: Departure date, format as dd/mm/yyyy"`.
- Strings are encoded with **Sentence-BERT** (Reimers & Gurevych 2019) to get
  embeddings `p_k^i`, `r_l^i`.
- Similarity = cosine.
- **Threshold τ = 0.82** (chosen by "preliminary study", p.3).

**Worked examples given in the paper (p.2-3):**
- P-P: `get_weather` and `book_flight` both have a location-ish parameter → edge.
- P-R: `check_calendar` returns an event location; `navigate` takes a location as input
  → edge (this is the canonical "multi-turn dependency" pattern: one tool's output
  feeds another's input).

**Source corpus.** Tools come from **ToolBench** (>16k RESTful APIs); their
JSON-normalized descriptions (name + description per parameter/return value) are the
sole input to graph construction. No dialogue corpus, no co-occurrence logs — the
graph is built **purely from tool-schema similarity**.

**Structure sketch (Figure 1 left, p.3 — image-only but caption-described):**
```
  [get_weather] ─── location ─── [book_flight] ─── destination ─── [find_hotel]
        │                              │
     (date)                        (date)
        │                              │
  [check_calendar] ── event_loc ── [navigate]
```
Purple boxes are parameters/return-values shared across tools; blue boxes are the tools
themselves. An edge ≡ "the two tools share at least one purple box above the τ bar".

---

## Sampling Algorithm  (§3.1.2 + Algorithm 1, p.3)

**It is a random walk on the graph** (not community detection, not BFS, not edge-prob
sampling). Start at a uniformly random node; repeatedly jump to a uniformly-random
neighbour of the current node; collect visited nodes until the walk has size `n`.

**Algorithm 1 — Graph-based Sampling (verbatim, p.4 — CORRECTED):**

```
 1:  // Randomly choose a node from V and add it to V̂
 2:  V̂ ← {Uniform(V)}
 3:  while |V̂| < n do
 4:      v_i ← last element of V̂
 5:      // Find all neighbors of v_i
 6:      N(v_i) ← Find all neighbors of v_i
 7:      // Randomly choose a neighbor of v_i
 8:      v_j ← Uniform(N(v_i))
 9:      if v_j ∉ V̂ then
10:          // Add v_j to V̂ if not already included
11:          V̂ ← V̂ ∪ {v_j}
12:      end if
13:  end while
14:  return V̂
```

**Correction (see corrigendum at top):** line 8 samples `Uniform(N(v_i))` over **ALL**
neighbours — there is **no** `V\V̂` constraint (the earlier transcription of the candidate set
was wrong). The `if v_j ∉ V̂` guard on lines 9-12 is **load-bearing**: it is the *only* thing
that prevents re-adding an already-visited node. Behavioural consequence: a node whose entire
neighbourhood is already in `V̂` will **livelock** (keep re-picking visited nodes) — the
restart logic in the plan handles this dead-end.

**Properties worth noting for implementation:**
- **Size target `n`**: free parameter. ACEBench fixes `n ∈ [3, 6]` (ACEBench §3.1.1).
  ToolFlow itself does not pin a single `n`; the size 3-6 cited by ACEBench is
  ACEBench's choice using ToolFlow's algorithm.
- **No explicit "similar vs multi-turn" branching.** ToolFlow's algorithm produces
  *connected subgraphs of the similarity graph* in one shot. The reason it happens to
  satisfy both ACEBench cases:
  - *"Similar APIs"* ← short walks on dense P-P clusters (e.g. several weather APIs
    sharing `location`).
  - *"Multi-turn / dependent"* ← walks that traverse a P-R bridge
    (`check_calendar` → `navigate`), giving a sequence where one tool's return value
    is the next tool's parameter.
- **Failure mode**: if the current node has **no unvisited neighbour**, the walk is
  stuck. The paper does not specify restart behaviour. Safe implementation: restart
  from a fresh random seed node, keeping the partial subset, OR fall back to uniform
  random sampling from `V \ V̂` until `|V̂| = n` (this matches the spirit of "random
  for most cases" in ACEBench). Flag this as **under-specified**.
- **Weighted variant**: not present. Edges are binary; neighbour selection is
  uniform. (If a similarity-weighted walk is desired for ACEBench, that is our
  extension, not ToolFlow's.)

---

## Plan Generation  (§3.2, p.3)

**What a "plan" is.** An ordered list of **user requirements** for the dialogue — one
entry (roughly) per future turn. Verbatim from §1 (p.2): the plan specifies
"the requests that users need to make in each turn of the dialogue". Each requirement
is EITHER:
- a **tool-call request** — a task that necessitates one of the sampled tools, OR
- a **non-tool interaction** — e.g. chitchat, which "facilitates seamless transitions
  between topics, naturally leading to new requirements" (p.2).

The plan deliberately does **not** specify phrasing or which exact tool to call — only
the logical intent/need (§3.2, p.3: "the LLM focuses solely on the logic, coherence,
and natural flow of the requirements, without delving into the phrasing of
interactions").

**Schema (reconstructed — see Caveats).** The plan is a JSON / numbered list of
requirement objects. Based on §3.2 + §3.3 + the intro (p.2) and Figure 1 middle panel
(image-only), each requirement carries at least:

```json
{
  "requirements": [
    {"id": 1, "type": "tool",     "intent": "book a flight from HK to Tokyo next Friday"},
    {"id": 2, "type": "tool",     "intent": "check the weather in Tokyo on that day"},
    {"id": 3, "type": "non-tool", "intent": "ask for packing advice (chitchat)"},
    {"id": 4, "type": "tool",     "intent": "find a hotel near Tokyo Tower"}
  ]
}
```
(Exact field names are **image-only** in the paper — Figure 1 middle panel and
Table 8. The structure above matches the paper's prose; the field labels are
inferred.)

**How it is generated.** Single LLM call. Input = the sampled tool subset (JSON
descriptions). Output = the plan. The prompt is **Table 8: "Prompt for plan
generation"** (p.17) — **image-only in both PDF and HTML**; we have only the caption.
Generator LLM = GPT-4 (§3.4, p.4).

**How it drives the multi-turn flow.** The plan is consumed turn-by-turn by the **user
agent** (see next section): the user agent holds a pointer to the "current"
requirement and only advances the pointer once that requirement is satisfied. So the
plan is effectively a turn-indexed script that the user agent reads from.

---

## 3-Agent Turn Protocol  (§3.3, p.4) — LOAD-BEARING SECTION

This is the part the repo currently lacks. Three LLM-backed agents collaborate; the
right side of Figure 1 (p.3) shows "the synthesis process for one dialogue turn".

### The three agents and their exact roles (verbatim, p.4)

| Agent | Role (paraphrased from p.4, faithful) |
|---|---|
| **user** | "responsible for initiating requests based on the dialogue plan. It first **checks whether the current request in the plan has completed**, which determines whether to **continue with the current task** or **move on to the next one**. This ensures that the dialogue stays aligned with the plan's flow and sequence." |
| **assistant** | "evaluates the user's request to **determine if a tool is required**. In cases where no tool is needed, such as chitchat, the assistant responds directly. If a tool call is necessary, the assistant **verifies whether all required parameters are present** based on the tool documentation. If any parameters are missing, the assistant **requests clarification from the user**; otherwise, it **generates the tool call statement**." |
| **tool** | "**simulates the return values** of the requested tool based on the tool documentation and the assistant's call statement." |

### Turn-by-turn protocol (the implementer's view)

A "turn" = one user utterance → one assistant reaction (which may fan out into a tool
call → tool return → assistant follow-up). Per-turn flow, derived verbatim from §3.3:

```
FOR each dialogue turn until STOP:

  STEP A  (user agent)
    input  : dialogue plan, conversation-so-far, "current requirement" pointer
    logic  : is current requirement satisfied?
             - NO  → produce a user utterance that continues/clarifies it
                     (e.g. answer an assistant clarification question, supply a
                     missing parameter value like "the date is 25/07/2026")
             - YES → advance pointer to next requirement; produce a user utterance
                     that opens the new requirement (or a chitchat utterance if
                     the next requirement is type=non-tool)
    output : {user_utterance, pointer_state}
    append : {"role":"user", "content": user_utterance}

  STEP B  (assistant agent)
    input  : user_utterance, tool subset docs, conversation-so-far
    logic  : does this need a tool?
             - NO  → respond directly (chitchat / factual)  ──► go to STEP E
             - YES → look up the relevant tool's required params;
                     are they all present in the conversation?
                     - NO  → ask the user to supply missing params  ──► go to STEP E
                             (next iteration's STEP A will receive this as a
                             "current requirement not yet complete" → continue)
                     - YES → emit the tool-call statement         ──► go to STEP C
    output : {assistant_message, optional tool_call}
    append : {"role":"assistant", "content":..., "tool_calls":[...]?}

  STEP C  (tool agent)  — only if STEP B emitted a tool_call
    input  : tool_call statement, tool documentation (esp. "results" schema)
    logic  : simulate a plausible return value consistent with the schema
    output : {tool_return}
    append : {"role":"tool", "name":..., "content": json_string(tool_return)}

  STEP D  (assistant agent, SECOND call)
    input  : tool_return + conversation-so-far
    logic  : produce a natural-language response to the user based on the return
    output : {assistant_followup}
    append : {"role":"assistant", "content": assistant_followup}
             (the user agent's next STEP A will see this and treat the current
             requirement as satisfied → advance the pointer)

  STEP E  (loop control)
    if   all requirements in plan are addressed  → STOP
    elif turn_count >= TURN_LIMIT                → STOP
    else                                          → next turn
```

### Stop conditions (verbatim, p.4)

"The interaction among the three agents continues for each dialogue turn **until all
requests in plan are addressed or the preset turn limit is reached**." So:
- **Plan-completion signal**: user-agent's pointer has passed the last requirement AND
  that requirement is satisfied.
- **Hard turn cap**: a preset `TURN_LIMIT` (value not given in the paper — **under-
  specified**; safe default 10-15 turns based on dataset stats: ~8M tokens / 8k
  dialogues ≈ 1k tokens/dialogue, which on GPT-4 tokenizer is roughly 6-10 turns).

### How a tool result feeds the next turn (p.4)

The `tool` agent's simulated return value is appended to the conversation as a
`role=tool` message, then a second `assistant` call produces a natural-language
follow-up. The **next iteration's `user` agent** sees this follow-up, recognises the
current requirement is now complete, advances the plan pointer, and opens the next
requirement. This is exactly the mechanism by which **P-R edges in the graph become
multi-turn dependencies in the dialogue**: tool `i` returns a value (e.g. event
location) that becomes a parameter for tool `j` in a later turn — the user agent's
next requirement can reference "the location of this afternoon's meeting" without
re-stating it.

### Post-processing (p.4)

"Afterward, all dialogue turns are collected and a **rule-based data filtering
module** is applied to remove low-quality data (Li et al. 2024a,b). The filtering
rules primarily check the **format of tool-call statements**, as well as other issues
such as **incomplete dialogues** or **missing tool-call turns**."

---

## Dialogue Output Format

**Roles present in the output** (derive from §3.3 + Figure 1 right, p.3-4):
`user`, `assistant`, `tool` — exactly the three OpenAI-Function-Calling roles. No
`system` role is described in the main body (system prompts live inside each agent's
LLM call, not in the emitted dialogue).

**Tool-call serialization** (p.4 §3.4 + Figure 2): standardised to the
**OpenAI Function Calling JSON** schema. Each tool's spec is a JSON object:
```json
{
  "type": "function",
  "function": {
    "name": "getcurrency",
    "description": "...",
    "parameters": { "type":"object", "properties": { ... }, "required": [ ... ] },
    "results":    { "type":"object", "properties": { ... } }
  }
}
```
(Figure 2, p.4 — verbatim). The tool-call statement the assistant emits and the
`role=tool` return both follow this schema; the exact wire format of the call (e.g.
`{"name":"...","arguments":{...}}`) is **image-only** in Tables 10/11/12 but is
clearly OpenAI-Function-Calling-compatible.

**Multi-turn structure**: alternating `user` → `assistant` (with optional
`tool_calls`) → `tool` (one per call) → `assistant` (natural-language follow-up) →
`user` (next requirement). A single dialogue averages ~6-10 turns (inferred from
8M tok / 8k dialogues, p.5 Table 1).

**System-prompt scaffolding**: none is emitted into the final dialogue. Each of the
three agents has its **own** system prompt (Tables 10, 11, 12, p.17-18 —
**image-only**). Captions:
- Table 10: "Prompt for User agent"
- Table 11: "Prompt for Assistant agent"
- Table 12: "Prompt for Tool agent"

---

## Naturalness Enforcement

Mechanisms, in order of importance:
1. **Plan-first** (§3.2, p.3): separating "what to say" (plan) from "how to say it"
   (agent turns) lets the planner optimise coherence without being distracted by
   phrasing. This is the primary naturalness lever; the paper's correlation analysis
   (§6, Table 8 p.7) shows data coherence (SS, EnR) strongly correlates with MTBench
   Turn-2 performance.
2. **Non-tool / chitchat requirements** in the plan (§1 p.2; §3.2 p.3): explicitly
   mixes tool-using turns with social turns to avoid the "every turn is a tool call"
   artefact. Table 1 (p.5): the Plan variant has *fewer* tool-call turns and *more*
   non-tool interactions than the no-Plan variant.
3. **Parameter-clarification sub-dialogues** (§3.3, p.4): when the assistant detects
   missing required params, it asks the user → produces a natural back-and-forth
   rather than the user front-loading every detail.
4. **Tool-version diversity** (Table 1 note, p.5): "Multiple versions of GPT-4 are
   randomly selected for each dialogue, potentially enhancing diversity." — i.e. the
   generator is itself sampled across GPT-4 snapshots.
5. **Rule-based filtering** (§3.3, p.4): drops malformed tool calls and incomplete
   dialogues.
6. **Graph sampling** indirectly boosts naturalness via diversity (H, D-3 — §4.2 p.5).

No persona / character / demographic is applied to the user agent; naturalness comes
from plan-driven coherence, not role-play.

---

## Implementable Primitives

Concrete functions / data structures an implementer can write directly from this
note:

- `build_tool_graph(tools: list[ToolSpec], tau=0.82, encoder=SentenceBERT) -> Graph`
  — For each tool, embed every `(name): (description)` string of its parameters and
  return-values; for every unordered pair `(i, j)`, add an undirected edge iff
  `max cos(p_i, p_j) > τ` OR `max cos(r_i, p_j) > τ` OR `max cos(p_i, r_j) > τ` OR
  `max cos(r_i, r_j) > τ`. (Paper writes only P-P and R-P; symmetric R-P / P-R is
  implied by undirectedness.)
- `graph_sample(g: Graph, n: int, restart_policy="fresh-seed") -> set[Node]`
  — Algorithm 1 verbatim. Add a restart/unvisited-fallback for stuck walks.
- `generate_plan(tool_subset: list[ToolSpec], llm=GPT4, prompt=TABLE_8) -> Plan`
  — Plan ≈ ordered list of `{id, type ∈ {tool, non-tool}, intent}`. Prompt template
    is image-only; must be authored (see Caveats).
- `class UserAgent` with `step(plan, history, pointer) -> (utterance, new_pointer)`
  — checks if `plan[pointer]` is satisfied in `history`; if not, continues; if yes,
    advances and opens next requirement.
- `class AssistantAgent` with `step(user_utt, tool_docs, history) -> (msg, tool_call?)`
  — branches: chitchat → respond; tool needed & params complete → emit call; tool
    needed & params missing → ask user.
- `class ToolAgent` with `step(tool_call, tool_doc) -> json_return`
  — simulate a schema-consistent return value.
- `synthesize_dialogue(tool_subset, plan, agents, turn_limit=12) -> Dialogue`
  — the turn loop in §"3-Agent Turn Protocol" above; append messages with roles
    `user / assistant / tool`; stop on plan-completion or turn cap.
- `filter_dialogue(d: Dialogue) -> bool` — rule-based checks: valid tool-call JSON,
  no missing tool turns, minimum length, all plan requirements addressed.

**Recommended defaults**: τ=0.82, Sentence-BERT encoder, n∈[3,6] (ACEBench spec),
generator = GPT-4 (or any strong instruct LLM), turn_limit ≈ 12, dataset size 8,000.

---

## Caveats (what is NOT reproducible from the text alone)

1. **All five prompt templates are image-only**:
   - Table 8 — Prompt for plan generation (p.17)
   - Table 10 — Prompt for User agent (p.17)
   - Table 11 — Prompt for Assistant agent (p.17)
   - Table 12 — Prompt for Tool agent (p.18)
   - Table 9 — Prompt for GPT-4 Data Evaluation (p.17)
   In both the PDF and the arxiv HTML these are rendered as `arxiv.org/x3.png … x6.png`
   with no text layer. **The exact prompt wording cannot be extracted from the paper.**
   An implementer must **author** these prompts from the role descriptions in §3.3
   (which are detailed enough to drive this).
2. **Plan JSON schema is image-only** (Figure 1 middle panel). The
   `{id, type, intent}` structure in these notes is inferred from the prose; the real
   schema may use different field names. Verifiable from released code if available
   (the paper does not give a code link in the body; check author/cuhk repos).
3. **Turn-limit value is not given**.
4. **Random-walk restart behaviour is unspecified** when a node has no unvisited
   neighbour.
5. **No code release URL** is printed in §3.4 or the abstract. The authors are at
   CUHK + Huawei; check `github.com/OpenDCAI` (the AgentFlow repo) or the authors'
   personal pages. Without code, prompts must be reconstructed.
6. The paper **does not separate "similar APIs" from "multi-turn" subsets** — that
   distinction is **ACEBench's** gloss on ToolFlow. ToolFlow produces *one family* of
   connected subgraphs; the two ACEBench cases emerge naturally from P-P vs P-R
   edges. If ACEBench needs them as distinct generators, the discriminator is: "subset
   whose induced subgraph has ≥1 P-R edge → multi-turn; otherwise → similar-API".
   This discriminator is **our construction**, not ToolFlow's.
7. The PDF page images returned by the Read tool were OCR-quality; numerical values
   in tables (BFCL/API-Bank/ToolAlpaca scores, Table 1 token counts) were visible
   but the exact tool-call JSON example in Figure 2 was confirmed via the arxiv HTML
   text layer.
