#!/usr/bin/env bash
# Staged end-to-end reproduction of every result in the repository.
# Usage: bash scripts/reproduce.sh <stage> [<stage> ...]
# Stages, in order (see docs/reproduce.md):
#   check     CPU: unit tests and every offline synthetic demo (minutes)
#   data      Download NVD 2022-2025 once, prepare the one 25->22 split, freeze checksums
#   core      GPU: V0, frozen pre-update scores, 25->47 update (seed 42), RQ1 ranking, optional analyses
#   rq12      CPU: Ariful's RQ1 APFD + RQ2 taxonomy/culprit analysis on the core outputs
#   rq3       GPU then CPU: Felix's seed, replay and incoming-class sweeps + comparisons
#   suite     GPU: 18-condition controlled experiment suite (reuses data + V0 from above)
#   robust    CPU: Sami's advantage diagnostics, RCM variants and final ranking robustness
#   consistency  Verify every run used the same old-class test set
#   collect   Copy small result tables/figures into results/reproduced/
#   all       Every stage above in order
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
OUT=outputs
DATA=data/processed/cve_25_22
CWE_XML=${CWE_XML:-data/raw/cwec.xml}   # MITRE CWE catalog XML (see docs/reproduce.md, stage rq12)
SUITE=${SUITE:-$OUT/experiment_suite}
REPRO=results/reproduced
SUITE_CONFIG=${SUITE_CONFIG:-configs/experiment_reproduce.json}   # use configs/experiment_reproduce_mps.json on a Mac

log() { printf '\n=== [%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
sha256() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }   # macOS has shasum only
need() { for p in "$@"; do [[ -e $p ]] || { echo "Missing $p: run the earlier stage first." >&2; exit 1; }; done; }

stage_check() {
  log "Environment"; $PY -c "import sys,torch,transformers,numpy,pandas;print(sys.version.split()[0],'torch',torch.__version__,'transformers',transformers.__version__,'cuda',torch.cuda.is_available())"
  log "Unit tests"; $PY -m pytest -q
  rm -rf work/repro-check && mkdir -p work/repro-check
  log "Experiment-suite smoke (tiny synthetic model, CPU)"
  $PY -m scripts.run_experiments --config configs/experiment_smoke.json --profile smoke --output-dir work/repro-check/suite-smoke --resume
  log "Advantage diagnostics on synthetic artifacts"
  $PY -m rcm.diagnostics.fixture --output work/repro-check/advantage
  $PY -m scripts.visualize_regressions --experiment-root work/repro-check/advantage --allow-integration
  log "Final ranking robustness on synthetic artifacts"
  $PY -m rcm.diagnostics.final_ranking_fixture --output work/repro-check/robust
  $PY -B -m scripts.final_ranking_robustness --experiment-root work/repro-check/robust --allow-synthetic-fixture
  log "RQ2 manual-review summary from committed ratings"
  $PY scripts/summarize_rq2_diagnostic_review.py --input results/ariful_seed42/followup/rq2_review_results.csv --output work/repro-check/rq2_review_summary.csv
  $PY -c "import pandas as pd;a=pd.read_csv('results/ariful_seed42/followup/rq2_review_summary.csv');b=pd.read_csv('work/repro-check/rq2_review_summary.csv');pd.testing.assert_frame_equal(a,b,rtol=1e-12);print('rq2_review_summary.csv matches the committed table')"
}

stage_data() {
  # One frozen dataset for every stage. Never re-download once it exists:
  # the live NVD feeds change, and a second download would give a different test set.
  mkdir -p $REPRO
  if [[ -f $DATA/manifest.json ]]; then
    log "Frozen dataset already present; not downloading again"
  else
    log "Download NVD feeds and prepare the one split used everywhere"
    [[ -f data/raw/cve.csv ]] || $PY -m scripts.prepare_data --stage download --years 2022 2023 2024 2025
    $PY -m scripts.prepare_data --stage prepare --input data/raw/cve.csv
  fi
  local sums; sums=$(sha256 data/raw/cve.csv $DATA/*.csv $DATA/manifest.json)
  if [[ -f $REPRO/data_checksums.txt ]]; then
    diff <(echo "$sums") $REPRO/data_checksums.txt >/dev/null && echo "Dataset matches results/reproduced/data_checksums.txt" \
      || { echo "Dataset differs from the recorded checksums. Restore the frozen copy before continuing." >&2; exit 1; }
  else
    echo "$sums" | tee $REPRO/data_checksums.txt
  fi
}

stage_consistency() {
  log "Check that every run used the same old-class test set"
  $PY - "$OUT" "$SUITE" "$DATA" <<'PYEOF'
import csv, glob, json, sys
out, suite, data = sys.argv[1:]
manifest = json.load(open(f"{data}/manifest.json"))
old = set(manifest["old_cwes"])
with open(f"{data}/test.csv", newline="", encoding="utf-8") as f:
    expected = {r["cve_id"] for r in csv.DictReader(f) if r["cwe_id"] in old}
files = sorted(set(glob.glob(f"{out}/update_seed*/old_test_regressions.csv")
                   + glob.glob(f"{out}/incoming_*/update*/old_test_regressions.csv")
                   + glob.glob(f"{suite}/runs/*/old_test_regressions.csv")))
if not files:
    sys.exit("No run outputs found yet.")
bad = 0
for path in files:
    with open(path, newline="", encoding="utf-8") as f:
        ids = {r["cve_id"] for r in csv.DictReader(f)}
    ok = ids == expected
    bad += not ok
    print(f"{'OK  ' if ok else 'DIFF'} {len(ids):>6} tests  {path}")
print(f"{len(files) - bad}/{len(files)} runs use the {len(expected)}-test old-class cohort from {data}")
sys.exit(1 if bad else 0)
PYEOF
}

stage_core() {
  need $DATA/manifest.json
  log "Train V0 (25 classes)"
  $PY -m scripts.train --stage old --output-dir $OUT/old_cwe_seed42 --seed 42
  log "Frozen pre-update scores"
  $PY -m scripts.evaluate --stage preupdate --model-dir $OUT/old_cwe_seed42/best_model --output-dir $OUT/preupdate_seed42
  log "Update 25->47, 5% random replay, seed 42"
  $PY -m scripts.train --stage update --old-model-dir $OUT/old_cwe_seed42/best_model \
    --preupdate-csv $OUT/preupdate_seed42/preupdate_scores.csv --output-dir $OUT/update_seed42 --seed 42 --replay-fraction 0.05
  log "RQ1 ranking"
  $PY -m scripts.evaluate --stage ranking --regressions $OUT/update_seed42/old_test_regressions.csv --output-dir $OUT/rq1_seed42
  log "Optional analyses"
  for e in budget ablation mechanism diagnosis; do $PY -m scripts.analyze --experiment $e; done
}

stage_rq12() {
  need $OUT/update_seed42/old_test_regressions.csv $OUT/preupdate_seed42/preupdate_scores.csv
  [[ -f $CWE_XML ]] || { echo "Set CWE_XML to the MITRE CWE catalog XML (docs/reproduce.md, stage rq12)." >&2; exit 1; }
  local dst=$OUT/rq12_seed42
  log "RQ1 APFD + RQ2 taxonomy, culprit, dominant destination, triage"
  $PY -m scripts.analyze_rq2_apfd --regressions $OUT/update_seed42/old_test_regressions.csv \
    --preupdate $OUT/preupdate_seed42/preupdate_scores.csv --data-dir $DATA --cwe-xml "$CWE_XML" --output-dir $dst
  log "RQ2 class-level chance baselines (script reads a zip with a fixed layout)"
  $PY - "$dst" "$DATA" "$OUT" <<'PYEOF'
import sys, zipfile, pathlib
dst, data, out = map(pathlib.Path, sys.argv[1:])
with zipfile.ZipFile(dst / "inputs.zip", "w") as z:
    z.write(out / "update_seed42/old_test_regressions.csv", "outputs/update_seed42/old_test_regressions.csv")
    z.write(data / "train.csv", "processed/cve_25_22/train.csv")
    z.write(data / "manifest.json", "processed/cve_25_22/manifest.json")
    z.write(dst / "rq2_dominant_destinations.csv", "outputs/ariful_analysis/rq2_dominant_destinations.csv")
PYEOF
  $PY scripts/analyze_class_dominant_chance.py --archive $dst/inputs.zip --output-dir $dst/followup
}

stage_rq3() {
  need $OUT/update_seed42/summary.json
  log "Update seeds 0 and 21 (same settings as seed 42)"
  for s in 0 21; do
    [[ -f $OUT/update_seed$s/summary.json ]] || $PY -m scripts.train --stage update \
      --old-model-dir $OUT/old_cwe_seed42/best_model --preupdate-csv $OUT/preupdate_seed42/preupdate_scores.csv \
      --output-dir $OUT/update_seed$s --seed $s --replay-fraction 0.05
  done
  log "Replay sweep 1/2.5/5/10%, seed 42"; $PY -m scripts.sweep_replay
  log "Incoming-class sweep 3/5/8/10/15/18, seed 42"; $PY -m scripts.sweep_incoming
  log "Training strategies at 22 classes (replay, full data, fresh), seed 42"; $PY -m scripts.sweep_strategy
  log "Old-margin term for RCM3 (frozen V0)"
  [[ -f $OUT/preupdate_seed42/old_margin_scores.csv ]] || $PY -m scripts.evaluate --stage old-margin
  log "Comparisons"; for e in seeds replay incoming strategy hybrids; do $PY -m scripts.analyze --experiment $e; done
}

stage_suite() {
  need $DATA/manifest.json $OUT/old_cwe_seed42/best_model
  log "Plan"; $PY -m scripts.run_experiments --config "$SUITE_CONFIG" --profile all --plan-only
  log "Run 18 conditions (resumable)"; $PY -m scripts.run_experiments --config "$SUITE_CONFIG" --profile all --resume
}

stage_robust() {
  need $SUITE/suite_status.json
  log "Advantage diagnostics (c22)"; $PY -m scripts.visualize_regressions --experiment-root $SUITE
  log "RCM variants (c22)"; $PY -m scripts.compare_rcm_variants --experiment-root $SUITE
  log "Final ranking robustness"; $PY -B -m scripts.final_ranking_robustness --experiment-root $SUITE
}

stage_collect() {
  log "Collect small outputs into $REPRO"
  mkdir -p $REPRO
  copy() { local src=$1 dst=$REPRO/$2; [[ -e $src ]] || { echo "skip $src (not produced)"; return; }; mkdir -p "$dst"; \
    find "$src" -maxdepth 1 -type f \( -name '*.csv' -o -name '*.json' -o -name '*.png' -o -name '*.md' \) -size -5M -exec cp {} "$dst"/ \; ; echo "copied $src"; }
  copy $OUT/rq1_seed42 core_rq1
  for e in experiment2_seed42 experiment3_seed42 experiment4_seed42 diagnostics_seed42; do copy $OUT/$e core_$e; done
  copy $OUT/rq12_seed42 rq12; copy $OUT/rq12_seed42/followup rq12/followup
  copy $OUT/rq3_seed_comparison rq3_seeds; copy $OUT/rq3_incoming_comparison rq3_incoming
  copy $OUT/rq3_replay_comparison rq3_replay; copy $OUT/rq3_strategy_comparison rq3_strategy; copy $OUT/hybrid_seed42 hybrid_seed42
  copy $SUITE/summary suite_summary
  copy $SUITE/diagnostics/rcm_variants_c22 variants_c22
  local latest; latest=$(ls -d $SUITE/diagnostics/final_ranking_robustness/attempt-* 2>/dev/null | tail -1 || true)
  [[ -n $latest ]] && copy "$latest" final_ranking_robustness
  $PY -c "import json,platform,subprocess,sys;import torch,transformers;json.dump({'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'python':sys.version.split()[0],'torch':torch.__version__,'transformers':transformers.__version__,'cuda':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'platform':platform.platform()},open('$REPRO/environment.json','w'),indent=2)"
}

[[ $# -ge 1 ]] || { sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 1; }
for s in "$@"; do
  if [[ $s == all ]]; then for t in check data core rq12 rq3 suite robust consistency collect; do stage_$t; done
  else declare -F stage_$s >/dev/null || { echo "Unknown stage $s" >&2; exit 1; }; stage_$s; fi
done
