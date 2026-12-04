#!/usr/bin/env bash
# Ablation: risk-guided replay selection vs the random-replay baseline.
# Reuses outputs/seed_{SEED}/base_model.pt; does not touch outputs/.
set -euo pipefail
cd "$(dirname "$0")"

PY="venv/bin/python"
SEED="${1:-0}"

declare -A OUTDIRS=( [feat_relmargin]=outputs_replay_featrelmargin [margin_risk]=outputs_replay_marginrisk )

for METHOD in feat_relmargin margin_risk; do
    OUT="${OUTDIRS[$METHOD]}"
    echo "=== seed ${SEED}: replay_select (${METHOD}) ==="
    $PY src/replay_select.py --method "$METHOD" --outputs_dir "$OUT" --seed "$SEED"

    echo "=== seed ${SEED}: update (${METHOD}) ==="
    $PY src/update.py --outputs_dir "$OUT" --seed "$SEED" --track_epochs

    echo "=== seed ${SEED}: extract (${METHOD}) ==="
    $PY src/extract.py --outputs_dir "$OUT" --seed "$SEED"

    echo "=== seed ${SEED}: analyze (${METHOD}) ==="
    $PY src/analyze.py --outputs_dir "$OUT" --seed "$SEED"
done

echo "=== compare ==="
$PY src/compare_replay.py --seed "$SEED"
