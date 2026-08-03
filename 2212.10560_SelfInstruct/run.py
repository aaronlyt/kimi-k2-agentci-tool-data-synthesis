#!/usr/bin/env python3
"""Run the SELF-INSTRUCT data-generation pipeline on DeepSeek.

Executes the real ``SelfInstructPipeline.run()`` (Alg-1..Alg-6) end-to-end against
the DeepSeek ``deepseek-v4-flash`` backend configured in ``config.local.py``.

By default the run is CONSTRAINED to a single generation batch: the task pool is
pre-filled with the 175 seed tasks and ``--target`` defaults to 176 (175 seeds +
1), so the bootstrapping loop executes exactly one Alg-2 -> Alg-3 -> Alg-4/5 ->
Alg-6 round and then stops. Raise ``--target`` toward 52_000 for a full
paper-scale run. The generated machine tasks are written to ``data/machine_tasks.jsonl``.

Usage (from the paper dir, uv venv on PATH)::

    PYTHONPATH=src ../../.venv/bin/python -u run.py [--target 176] [--seed 0] \\
        [--out data/machine_tasks.jsonl]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

PAPER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PAPER, "src"))
os.chdir(PAPER)

from self_instruct import DeepSeekLMClient
from self_instruct.pipeline import NUM_SEED_TASKS, SelfInstructPipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run SELF-INSTRUCT on DeepSeek.")
    p.add_argument(
        "--target",
        type=int,
        default=NUM_SEED_TASKS + 1,
        help=f"target_num_instructions (default {NUM_SEED_TASKS + 1} = one batch; "
        f"pool is pre-filled with {NUM_SEED_TASKS} seeds). "
        f"Use ~52000 for a full paper-scale run.",
    )
    p.add_argument("--seed", type=int, default=0, help="RNG seed (default 0)")
    p.add_argument(
        "--out",
        default=os.path.join("data", "machine_tasks.jsonl"),
        help="output JSONL path for the generated machine tasks",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    print("constructing DeepSeekLMClient (from config.local.py)...")
    client = DeepSeekLMClient()
    print(
        f"  model={client.model}  base_url={client._client.base_url}  "
        f"disable_thinking={client.disable_thinking}"
    )

    print(
        f"target_num_instructions = {args.target}  "
        f"(pool pre-filled with {NUM_SEED_TASKS} seed tasks)"
    )
    pipeline = SelfInstructPipeline(
        lm_client=client,
        seed_path=os.path.join(PAPER, "data", "seed_tasks.jsonl"),
        target_num_instructions=args.target,
        rng_seed=args.seed,
    )

    t0 = time.time()
    seed_tasks, machine_tasks = pipeline.run()
    dt = time.time() - t0

    print(f"\n=== pipeline.run() finished in {dt:.1f}s ===")
    print(
        f"#seed_tasks={len(seed_tasks)}  "
        f"#machine_tasks_surviving_filter={len(machine_tasks)}"
    )

    # Persist the generated tasks (the run's real artifact).
    out_path = args.out if os.path.isabs(args.out) else os.path.join(PAPER, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fout:
        for task in machine_tasks:
            fout.write(
                json.dumps(
                    {
                        "id": task.id,
                        "instruction": task.instruction,
                        "instances": [
                            {"input": x, "output": y} for x, y in task.instances
                        ],
                        "is_classification": task.is_classification,
                        "instances_input_first": task.instances_input_first,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"wrote {len(machine_tasks)} machine tasks -> {out_path}")

    for i, task in enumerate(machine_tasks):
        print(
            f"\n--- machine task {i}  "
            f"(is_classification={task.is_classification}, "
            f"input_first={task.instances_input_first}) ---"
        )
        print(f"  instruction: {task.instruction}")
        for j, (x, y) in enumerate(task.instances[:2]):
            xs = (x[:120] + "…") if len(x) > 120 else x
            ys = (y[:120] + "…") if len(y) > 120 else y
            print(f"  instance {j}:  X={xs!r}\n             Y={ys!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
