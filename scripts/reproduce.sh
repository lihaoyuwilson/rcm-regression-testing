#!/usr/bin/env bash
# Reproduce every experiment in the report from configs/experiments.json.
#
#   bash scripts/reproduce.sh            # NVD data .. RQ1-RQ3, robustness, SUMMARY.md
#   bash scripts/reproduce.sh cifar100   # also Leo's CIFAR-100 generalization experiment
#
# Each stage skips work that is already finished, so the script can be re-run
# after an interruption. Results go to results/pipeline/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
$PY -m rcm.pipeline plan
$PY -m rcm.pipeline all
if [[ "${1:-}" == "cifar100" ]]; then
  $PY -m rcm.pipeline cifar100 report
fi
