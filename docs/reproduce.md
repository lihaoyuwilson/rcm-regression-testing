# Reproduce every result from scratch

This runbook regenerates every result in the repository from a fresh clone. `scripts/reproduce.sh` runs it in stages, so you can stop after any stage, check the numbers, and resume later. Every training step skips work that has already finished.

```bash
git clone https://github.com/lihaoyuwilson/rcm-regression-testing.git && cd rcm-regression-testing
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt        # includes requirements-analysis.txt
bash scripts/reproduce.sh check                   # CPU, ~3 minutes
```

## Running on a Mac

- Use Python 3.11 in a fresh clone, not an existing working folder, so old `outputs/` don't get mixed in.
- `check`, `data`, `rq12`, `robust`, `consistency` and `collect` run fine on a Mac CPU.
- `core` and `rq3` train on Apple's MPS GPU automatically, but slowly.
- For `suite`, use the fp32 config, because the suite only allows bf16 on CUDA: `SUITE_CONFIG=configs/experiment_reproduce_mps.json bash scripts/reproduce.sh suite`. It keeps the same effective batch of 32. Expect it to take far longer than the roughly 3 GPU-hours it took on a CUDA GPU in bf16; a Colab GPU is the practical choice for this stage.
- To reuse a dataset you already downloaded, copy `data/raw/cve.csv` and `data/processed/cve_25_22/` into the new clone before running `data`; it will freeze those files instead of downloading.

## One dataset, one model, one test set

The final results come from a single run of this runbook. Every stage shares the same inputs, so every number in the report describes the same test set:

- **One dataset.** The `data` stage downloads NVD once, prepares the 25→22 split once, and records SHA-256 checksums in `results/reproduced/data_checksums.txt`. Rerunning it never downloads again; it verifies the files against those checksums and stops if anything changed. The live NVD feeds change over time, so keep `data/raw/cve.csv` and `data/processed/cve_25_22/` (for example on the team Drive) for as long as the results need to be checked.
- **One original model (V0).** The `core` stage trains V0 once. Felix's sweeps reuse it, and the suite reuses it through `configs/experiment_reproduce.json` (`prepared_data_dir` and `v0_checkpoint`), so the suite does not download or split its own data.
- **One test set, checked.** The `consistency` stage reads the old-class test IDs from every update the runbook trained (core, extra seeds, replay and incoming sweeps, all 18 suite runs) and fails if any run differs from the frozen split.

Earlier team results came from separate downloads (for example 11,345 vs 11,339 old-class test cases), so they are superseded by this run, not compared against it.

Analyses that read saved predictions give identical numbers from identical inputs; the scripts re-check this themselves. Retraining is not bit-identical on a GPU, so a second full rerun will differ slightly in the trained models.

## Stages

| Stage | Hardware | Produces | Author |
|---|---|---|---|
| `check` | CPU, minutes | 126 unit tests; synthetic end-to-end demos of the suite, advantage diagnostics and robustness study; RQ2 manual-review summary recomputed and compared with the committed table | everyone |
| `data` | CPU, network | The one frozen `data/raw/cve.csv` and `data/processed/cve_25_22/`, with checksums | core |
| `core` | GPU | V0, frozen pre-update scores, seed-42 25→47 update, RQ1 ranking (`outputs/rq1_seed42`), budget/ablation/mechanism/diagnosis analyses | core |
| `rq12` | CPU | RQ1 APFD and RQ2 taxonomy, culprit, dominant destination, triage, class-level chance baselines (`outputs/rq12_seed42`) | Ariful |
| `rq3` | GPU, then CPU | All on update seeds 0/21/42: seed comparison, replay sweep 1/2.5/5/10%, incoming sweep 3/5/8/10/15/18 classes, training strategies (replay, full data, fresh) at 22 classes, and their comparison tables and figures | Felix, with Sami's extra conditions |
| `suite` | GPU | 18 controlled conditions: 3/5/8/22 incoming classes × replay, plus full-data continuation and fresh training at 22, seeds 43/44/45 (`outputs/experiment_suite`) | Sami |
| `robust` | CPU | Advantage diagnostics, RCM variants, final ranking robustness, all read from the suite folder | Sami |
| `consistency` | CPU | Confirms every trained update used the same old-class test set | everyone |
| `collect` | CPU | Small CSV/JSON/PNG/MD outputs copied to `results/reproduced/`, plus `environment.json` (commit, versions, GPU) | everyone |

Run them one at a time (`bash scripts/reproduce.sh core`) or all at once (`bash scripts/reproduce.sh all`). The order matters: `rq12` and `rq3` need `core`; `suite` needs `data` and `core`; `robust` needs `suite`; run `consistency` after the training stages.

### Notes per stage

- **`core`** uses the repository defaults (fp32, batch 8, gradient accumulation 2, three epochs, seed 42), which match Ariful's documented run.
- **`rq12`** needs the MITRE CWE catalog XML. Ariful used CWE 5.0 (2026-10-28), SHA-256 `47165a9593def89c69b9ef50c34d99ac68db55df8373613e85e9cc9ceecefb1d`. Download it from the MITRE CWE site and point `CWE_XML=/path/to/cwec.xml` at it; check the hash with `sha256sum` before trusting a comparison. The class-chance script only reads a zip with a fixed layout, so the stage builds that zip from the core outputs.
- **`rq3`** trains 2 extra seeds, 3 extra replay fractions and 5 subset updates (each subset also re-scores its own pre-update RCM). This is the most GPU time of any stage outside the suite.
- **`suite`** uses `configs/experiment_reproduce.json`: bf16, batch 32, which matches the step counts in Sami's summary (1,041 optimizer steps for 33,282 examples) and the name of their output folder (`rcm-all-bf16-b32-v1`). Ask Sami for their `resolved_config.json` to confirm every setting. Based on `runtime_seconds` in their summary, the 18 updates took about 3 GPU-hours in bf16, most of it the three fresh-training runs. bf16 needs a CUDA GPU. Smoke-test the same machinery first with `check`.
- **`robust`** writes to `outputs/experiment_suite/diagnostics/`. Read tables only from an attempt whose `validation.json` says `complete`.

## Previous results, for context only

These came from earlier runs on different data downloads. They show roughly what to expect, not targets to match.

- Core seed-42 (Ariful): APFD RCM 82.15% vs Softmax 87.84%; Recall@5% RCM 46.01% vs Softmax 37.91%; RQ2 exact-culprit Top-1 46.90% vs 6.60% permutation null.
- Suite c22 replay (Sami): Recall@5% RCM about 45–47% vs Softmax about 35–37% across seeds 43/44/45.
- RCM variants (Sami): original RCM + Softmax Recall@5% 42.56 / 67.93 / 58.17% for replay / full data / fresh training.
- RQ3 (Felix): Kendall τ-b 0.60 between mean pre-update RCM and flip rate across five incoming candidates.

## Not covered

- Sami's "sequential guided replay" study (`Result/Sami/primary-results/`, 120 trainings) has no code in the repository, so it cannot be reproduced from here.
