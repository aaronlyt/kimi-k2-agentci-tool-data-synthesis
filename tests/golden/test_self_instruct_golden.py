"""Golden equivalence: new SelfInstructPipeline vs the legacy implementation.

Both pipelines run in-process against the SAME scripted Completions-surface
client; their emitted machine-task records must match exactly. After the
legacy directory is deleted, the fixture file keeps guarding the new
implementation's behavior.
"""

from __future__ import annotations

import json
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
LEGACY_SRC = REPO / "2212.10560_SelfInstruct" / "src"
LEGACY_DATA = REPO / "2212.10560_SelfInstruct" / "data" / "seed_tasks.jsonl"
FIXTURE = Path(__file__).parent / "self_instruct_machine_tasks.json"


@pytest.fixture(autouse=True)
def _fail_loudly_on_hang():
    """Convert an infinite bootstrap loop into a clear timeout failure.

    The faithful port has no batch cap (the paper's loop runs until the
    target is reached); a scripted-reply mismatch could otherwise spin
    forever at 100% CPU instead of failing the test.
    """
    def _handler(signum, frame):
        raise TimeoutError("golden run exceeded 120s (bootstrap loop not converging)")

    old = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(120)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


class FakeCompletions:
    """A scripted client for the Completions surface (``completions.create``)."""

    def __init__(self, script: list[dict]) -> None:
        self.script = list(script)
        self.calls: list[dict] = []

    @property
    def completions(self):
        return self

    def create(self, prompt=None, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        for entry in self.script:
            if entry["when"] in prompt:
                return SimpleNamespace(choices=[SimpleNamespace(text=entry["text"])])
        raise LookupError(f"no scripted response for prompt: {prompt[:120]!r}")


def _script() -> list[dict]:
    """One bootstrap batch: Alg-2 emits 2 novel instructions, both non-clf."""
    return [
        {
            "when": "Come up with a series of tasks:",
            "text": (
                " Write a haiku about autumn.\n"
                "Task 10: Name three everyday uses for a paperclip.\n"
                "Task 11: Explain why the sky appears blue at noon."
            ),
        },
        {"when": "Can the following task be regarded", "text": " No"},
        {
            "when": "Come up with examples for the following tasks",
            # Table 7 parse format: "Example N" chunking + capitalized
            # Input:/Output: markers (see instance_generation.parse_input_first_block).
            "text": (
                "\nExample 1.\nInput: a quiet autumn evening\nOutput: red leaves drift down\n\n"
                "Example 2.\nInput: winter's first snow\nOutput: white silence falls\n\n"
            ),
        },
    ]


def _records(tasks) -> list[dict]:
    return [
        {
            "id": t.id,
            "instruction": t.instruction,
            "instances": [{"input": x, "output": y} for x, y in t.instances],
            "is_classification": t.is_classification,
            "instances_input_first": t.instances_input_first,
        }
        for t in tasks
    ]


@pytest.fixture()
def legacy_pipeline():
    if not LEGACY_SRC.exists():
        pytest.skip("legacy SelfInstruct directory removed (post-migration)")
    sys.path.insert(0, str(LEGACY_SRC))
    try:
        from self_instruct.pipeline import SelfInstructPipeline as OldPipeline  # noqa

        yield OldPipeline
    finally:
        sys.path.remove(str(LEGACY_SRC))
        sys.modules.pop("self_instruct", None)
        sys.modules.pop("self_instruct.pipeline", None)
        sys.modules.pop("self_instruct.filtering", None)
        sys.modules.pop("self_instruct.seed", None)
        sys.modules.pop("self_instruct.data", None)
        sys.modules.pop("self_instruct.instance_generation", None)
        sys.modules.pop("self_instruct.instruction_generation", None)
        sys.modules.pop("self_instruct.classification_identification", None)


def _run_new(tmp_path):
    from toolsynth.core.config import LLMSettings
    from toolsynth.methods.self_instruct.config import SelfInstructConfig
    from toolsynth.methods.self_instruct.pipeline import SelfInstructPipeline

    config = SelfInstructConfig(
        target=176,
        rng_seed=0,
        out=tmp_path / "machine_tasks.jsonl",
        llm=LLMSettings(api_key="test"),
    )
    pipeline = SelfInstructPipeline(config, lm_client=FakeCompletions(_script()))
    result = pipeline.run()
    return _records(result.payload["machine_tasks"]), result, pipeline


def test_golden_old_vs_new(legacy_pipeline, tmp_path):
    old = legacy_pipeline(
        lm_client=FakeCompletions(_script()),
        seed_path=str(LEGACY_DATA),
        target_num_instructions=176,
        rng_seed=0,
    )
    _, old_machine = old.run()
    new_records, result, _ = _run_new(tmp_path)
    assert _records(old_machine) == new_records
    # the written artifact matches the payload records
    written = [json.loads(line) for line in result.artifacts[0].read_text().splitlines()]
    assert written == new_records
    assert result.metrics["n_machine_tasks"] == len(new_records)


def test_golden_fixture(tmp_path):
    """New-pipeline output equals the committed fixture (survives legacy deletion).

    The ``id`` field is ``machine_{abs(hash(instruction))}`` (the historical
    formula) and is salted per process (PYTHONHASHSEED), so ids are masked
    before comparison; every other field must match exactly.
    """
    new_records, _, _ = _run_new(tmp_path)
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    mask = lambda records: [{**r, "id": "<hash>"} for r in records]  # noqa: E731
    assert mask(new_records) == mask(fixture)


def test_smoke_cli_registered():
    from toolsynth.core.registry import get_method_cls, list_methods

    assert "self-instruct" in list_methods()
    assert get_method_cls("self-instruct").name == "self-instruct"
