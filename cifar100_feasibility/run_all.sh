#!/usr/bin/env bash
# Phase 6: run phases 2-5 for every seed, then aggregate into outputs/summary.md.
# --quick: single seed, few epochs, small data subset — smoke test, <5 min.
set -euo pipefail
cd "$(dirname "$0")"

QUICK_FLAG=""
SEEDS=(0 1 2)
if [[ "${1:-}" == "--quick" ]]; then
    QUICK_FLAG="--quick"
    SEEDS=(0)
fi

PY="venv/bin/python"

for SEED in "${SEEDS[@]}"; do
    echo "=== Seed ${SEED}: Phase 2 (base training) ==="
    $PY src/train_base.py $QUICK_FLAG --seed "$SEED"

    echo "=== Seed ${SEED}: Phase 3 (update) ==="
    $PY src/update.py $QUICK_FLAG --seed "$SEED" --track_epochs

    echo "=== Seed ${SEED}: Phase 4 (extraction) ==="
    $PY src/extract.py $QUICK_FLAG --seed "$SEED"

    echo "=== Seed ${SEED}: Phase 5 (analysis) ==="
    $PY src/analyze.py $QUICK_FLAG --seed "$SEED"
done

echo "=== Phase 6: multi-seed summary ==="
SEEDS_CSV=$(IFS=,; echo "${SEEDS[*]}")
$PY src/analyze.py $QUICK_FLAG --aggregate --seeds "$SEEDS_CSV"
