#!/usr/bin/env bash
# Post-fix VERIFICATION run (Fix #1: experts see all user turns; Fix #2:
# non_tool_use honored by the generator). Same cost-reduced TSS caps as the
# diagnostic, but n_dialogs=3 so the type sampler covers a tool-use type
# (multi-turn grounding -> Fix #1) and non_tool_use (Fix #2). DEBUG so the
# per-dialog verdicts + generated dialogue surface; HTTP noise silenced in
# run.py. seed 0 = the canonical seed that was 100% rejected before the fix.
# logs -> examples/tss_verify.log ; dataset -> examples/tss_verify.jsonl
# candidate dialogs (pre-DLV) -> examples/tss_verify_candidates.jsonl
set -u
# Run from anywhere: cd to the repo root (this script lives in examples/).
cd "$(dirname "$0")/.." || exit 1

LOG=examples/tss_verify.log
OUT=examples/tss_verify.jsonl
CAND=examples/tss_verify_candidates.jsonl

echo "=== TSS post-fix VERIFICATION run (started) ===" > "$LOG"
echo "config: caps 2/3 target_api_count=4 n_dialogs=3 log=DEBUG seed=0" >> "$LOG"
echo "Fix#1: experts see ALL user turns | Fix#2: non_tool_use honored by generator" >> "$LOG"
echo >> "$LOG"

TOOLACE_MAX_TREE_DEPTH=2 \
TOOLACE_MAX_CHILDREN_PER_NODE=3 \
TOOLACE_DUMP_CANDIDATES="$CAND" \
PYTHONPATH=src python -m toolace \
  --raw-docs examples/raw_docs_tss.json \
  --target-api-count 4 \
  --n-dialogs 3 \
  --out "$OUT" \
  --log-level DEBUG \
  --seed 0 \
  >> "$LOG" 2>&1
RC=$?

echo >> "$LOG"
echo "=== EXIT CODE: $RC ===" >> "$LOG"
echo "=== DLV verdict lines ===" >> "$LOG"
grep -E "DLV candidate|REJECTED|PASSED|passed DLV|persisted" "$LOG" >> "$LOG" 2>/dev/null || true
echo "=== FINAL DATASET ($OUT, post-DLV verified) ===" >> "$LOG"
if [ -s "$OUT" ]; then
  echo "dataset lines: $(wc -l < "$OUT")" >> "$LOG"
else
  echo "(empty -- no dialog passed DLV verification)" >> "$LOG"
fi
echo "TSS_VERIFY_DONE rc=$RC"
