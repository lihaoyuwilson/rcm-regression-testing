#!/usr/bin/env bash
# Reproduce every experiment in the report from configs/experiments.json.
#
#   bash scripts/reproduce.sh            # NVD data .. RQ1-RQ3, SUMMARY.md
#   bash scripts/reproduce.sh cifar100   # also RQ3 generalization (Leo's CIFAR-100)
#
# Each stage skips work that is already finished, so the script can be re-run
# after an interruption. Results go to results/pipeline/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
$PY -m rcm.pipeline plan
$PY -m rcm.pipeline all
if [[ "${1:-}" == "cifar100" ]]; then
  $PY -m rcm.pipeline cifar100 rq3 report
fi
