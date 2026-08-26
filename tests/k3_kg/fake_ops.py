"""FakeOps — deterministic test doubles for the K3 KG pipeline (golden driver).

The fake LLM dispatches on ``response_format`` (every ``agent_*`` operator
passes a distinct Pydantic model class, so no substring scripting is needed);
the two plain-text calls (``agent_summarize`` / ``summarize_to_goal``) are
keyed on their system prompts. The searcher/fetcher produce URL-stable,
image-free pages so Phase-D materials are always ``blog``-typed and only the
Knowledge synthesizer is feasible — keeping the golden flow single-path.

``leaky=True`` flips the Phase-F trivial/leak judge to "leaked", driving every
candidate task to a gate drop (the ``SynthesisStalled`` test path).
"""

from __future__ import annotations

import hashlib
import random
import re
from typing import Any, Optional, Union

from toolsynth.llm.fake import FakeEmbedder

from toolsynth.methods.k3_kg.operators.agent_ops import (
    AtomicityJudge,
    CandidateList,
    CrossQuery,
    FactList,
    KeywordList,
    QAPair,
    QueryList,
    RelationJudge,
    TestList,
    VisualQuestion,
)
from toolsynth.methods.k3_kg.operators.interfaces import (
    FetchedDoc,
    Ops,
    SearchHit,
)
from toolsynth.methods.k3_kg.operators.summarizer import MaterialClassification
from toolsynth.methods.k3_kg.phases.phase_e_knowledge import ObfuscatedQuestion
from toolsynth.methods.k3_kg.phases.phase_f_gate import (
    GroundedJudge,
    SolvableJudge,
    TrivialLeakJudge,
)
from toolsynth.methods.k3_kg.operators.summarizer import LLMMaterialSummarizer
from toolsynth.methods.k3_kg.tasks import Candidate, CodingSpec, Fact

#: Static QA payload — the answer never appears in the obfuscated question, so
#: the deterministic word-boundary leak check in Alg-13 passes.
_QUESTION = (
    "Which project, whose name starts with the letter A, released the "
    "framework called Beta?"
)
_ANSWER = "Alpha Project"
_OBFUSCATED = (
    "Which project, whose name starts with a certain letter, released the "
    "framework called Beta?"
)


def _field(text: str, key: str) -> str:
    """Extract ``key: value`` from a rendered node brief / prompt block."""
    match = re.search(rf"^{key}: (.*)$", text, flags=re.MULTILINE)
    return match.group(1).strip() if match else ""


class FakeK3LLM:
    """Deterministic ``LLMClient`` double dispatching on ``response_format``."""

    def __init__(self, *, leaky: bool = False) -> None:
        self.leaky = leaky
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: Optional[str] = None,
        response_format: Any = None,
        temperature: Optional[float] = None,
        tools: Optional[list[Any]] = None,
    ) -> Union[str, Any]:
        system = messages[0]["content"] if messages else ""
        user = messages[-1]["content"]
        self.calls.append(
            {
                "system_prefix": system[:32],
                "response_format": getattr(response_format, "__name__", None),
                "user": user,
            }
        )

        if response_format is QueryList:
            name = _field(user, "Concept") or "concept"
            return QueryList(queries=[f"{name} research query"])
        if response_format is KeywordList:
            return KeywordList(keywords=["alpha kw"])
        if response_format is AtomicityJudge:
            depth = _field(user, "depth")
            # Leaves (depth >= 1) are atomic; the depth-0 seed must expand.
            return AtomicityJudge(is_atomic=depth not in ("", "0"))
        if response_format is CandidateList:
            parent = _field(user, "name") or "concept"
            return CandidateList(
                candidates=[
                    Candidate(
                        name=f"{parent}::sub",
                        gloss="Finer fake sub-concept for golden tests.",
                    )
                ]
            )
        if response_format is RelationJudge:
            return RelationJudge(relation="NONE")
        if response_format is CrossQuery:
            return CrossQuery(query="fake cross-concept query")
        if response_format is FactList:
            return FactList(
                facts=[Fact(s="Alpha Project", p="released", o="the Beta framework")]
            )
        if response_format is QAPair:
            return QAPair(question=_QUESTION, answer=_ANSWER)
        if response_format is ObfuscatedQuestion:
            return ObfuscatedQuestion(question=_OBFUSCATED)
        if response_format is MaterialClassification:
            return MaterialClassification(type="blog")
        if response_format is GroundedJudge:
            return GroundedJudge(is_grounded=True)
        if response_format is SolvableJudge:
            return SolvableJudge(is_solvable=True)
        if response_format is TrivialLeakJudge:
            return TrivialLeakJudge(is_trivial_or_leaked=self.leaky)
        if response_format is CodingSpec:
            return CodingSpec(
                title="Fake coding problem",
                problem_statement="Reverse a list.",
                function_signature="def reverse(xs: list) -> list",
            )
        if response_format is TestList:
            return TestList(tests=[])
        if response_format is VisualQuestion:
            return VisualQuestion(question="Fake visual question?")

        # Plain-text calls keyed on the system prompt.
        if "summarizing web evidence" in system:  # agent_summarize (Alg-4)
            return "Fake concept profile for golden tests."
        if "research assistant" in system:  # summarize_to_goal (Alg-8)
            return "Fake goal-scoped summary for golden tests."
        raise LookupError(
            f"FakeK3LLM has no scripted response for system={system[:48]!r} "
            f"response_format={response_format!r}"
        )


class FakeSearcher:
    """One URL-stable hit per query (URL = sha256(query)[:8])."""

    def search(
        self, queries: Union[list[str], str], topk: int = 10
    ) -> list[SearchHit]:
        if isinstance(queries, str):
            queries = [queries]
        hits: list[SearchHit] = []
        for query in queries:
            slug = hashlib.sha256(query.encode("utf-8")).hexdigest()[:8]
            hits.append(
                SearchHit(
                    url=f"https://fake.example/{slug}",
                    title=f"Fake page {slug}",
                    snippet=f"Snippet about {query}.",
                    query=query,
                )
            )
        return hits


class FakeFetcher:
    """Image-free deterministic pages (keeps ``Vision`` infeasible)."""

    def fetch(self, url: str) -> FetchedDoc:
        return FetchedDoc(
            url=url,
            markdown=(
                f"# Fake page {url}\n\n"
                "Deterministic body text for golden tests."
            ),
            status=200,
        )


def make_fake_ops(*, seed: int = 0, leaky: bool = False) -> Ops:
    """Assemble the deterministic ``Ops`` bundle driving the golden run."""
    llm = FakeK3LLM(leaky=leaky)
    return Ops(
        llm=llm,
        embedder=FakeEmbedder(),
        searcher=FakeSearcher(),
        fetcher=FakeFetcher(),
        summarizer=LLMMaterialSummarizer(llm),
        code_exec_verifier=None,
        rng=random.Random(seed),
    )
