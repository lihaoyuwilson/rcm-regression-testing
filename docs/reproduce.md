# Reproduce every result from scratch

This runbook regenerates every result in the repository from a fresh clone. `scripts/reproduce.sh` runs it in stages, so you can stop after any stage, check the numbers, and resume later. Every training step skips work that has already finished.

```bash
git clone https://github.com/lihaoyuwilson/rcm-regression-testing.git && cd rcm-regression-testing
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt        # includes requirements-analysis.txt
bash scripts/reproduce.sh check                   # CPU, ~3 minutes
```

## What "reproducible" means here

There are two levels, and each result belongs to one of them.

| Level | What it covers | What to expect |
|---|---|---|
| **Exact** | Every analysis that reads saved predictions/scores (RQ1 APFD, RQ2 taxonomy and chance baselines, RQ3 comparisons, suite summaries, variants, robustness). | Identical numbers from identical inputs. The scripts verify this themselves: Ariful's analysis re-checks its tables to `rtol=1e-9`, Sami's diagnostics re-derive every saved score and checksum before ranking. |
| **Statistical** | Anything that trains a model (V0, every update, every sweep, the suite). | Close, not identical. GPU training is not bit-deterministic (`torch_deterministic_algorithms=false` in the saved provenance), so judge a rerun against the seed-to-seed spread, not against one number. |

Two things decide whether a rerun can match the team's numbers at all:

1. **The data snapshot.** `prepare_data --stage download` pulls the live NVD feeds, which change over time. The team's runs already differ: Ariful's seed-42 run has 11,345 old-class test cases and Sami's suite has 11,339. For a reproducible package, freeze one `data/raw/cve.csv`, share it, and record its SHA-256 (the `data` stage writes `results/reproduced/data_checksums.txt`). To match an existing run exactly, get that person's `cve.csv` (or prepared `data/processed/cve_25_22/`) and skip the download.
2. **One shared V0.** The runbook trains V0 once and reuses it for the core pipeline, Felix's sweeps and the suite (`configs/experiment_reproduce.json` points `v0_checkpoint` at it). Then every analysis describes the same original model. Sami's existing suite results used their own suite-trained V0, so they are a reference point, not an exact target.

## Stages

| Stage | Hardware | Produces | Author |
|---|---|---|---|
| `check` | CPU, minutes | 126 unit tests; synthetic end-to-end demos of the suite, advantage diagnostics and robustness study; RQ2 manual-review summary recomputed and compared with the committed table | everyone |
| `data` | CPU, network | `data/raw/cve.csv`, `data/processed/cve_25_22/`, checksums | core |
| `core` | GPU | V0, frozen pre-update scores, seed-42 25→47 update, RQ1 ranking (`outputs/rq1_seed42`), budget/ablation/mechanism/diagnosis analyses | core |
| `rq12` | CPU | RQ1 APFD and RQ2 taxonomy, culprit, dominant destination, triage, class-level chance baselines (`outputs/rq12_seed42`) | Ariful |
| `rq3` | GPU, then CPU | Update seeds 0/21, replay sweep 1/2.5/5/10%, incoming sweep 5/8/10/15/18 classes, and their comparison tables and figures | Felix |
| `suite` | GPU | 18 controlled conditions: 3/5/8/22 incoming classes × replay, plus full-data continuation and fresh training at 22, seeds 43/44/45 (`outputs/experiment_suite`) | Sami |
| `robust` | CPU | Advantage diagnostics, RCM variants, final ranking robustness, all read from the suite folder | Sami |
| `collect` | CPU | Small CSV/JSON/PNG/MD outputs copied to `results/reproduced/`, plus `environment.json` (commit, versions, GPU) | everyone |

Run them one at a time (`bash scripts/reproduce.sh core`) or all at once (`bash scripts/reproduce.sh all`). The order matters: `rq12` and `rq3` need `core`; `suite` needs `data` and `core`; `robust` needs `suite`.

### Notes per stage

- **`core`** uses the repository defaults (fp32, batch 8, gradient accumulation 2, three epochs, seed 42), which match Ariful's documented run.
- **`rq12`** needs the MITRE CWE catalog XML. Ariful used CWE 5.0 (2026-10-28), SHA-256 `47165a9593def89c69b9ef50c34d99ac68db55df8373613e85e9cc9ceecefb1d`. Download it from the MITRE CWE site and point `CWE_XML=/path/to/cwec.xml` at it; check the hash with `sha256sum` before trusting a comparison. The class-chance script only reads a zip with a fixed layout, so the stage builds that zip from the core outputs.
- **`rq3`** trains 2 extra seeds, 3 extra replay fractions and 5 subset updates (each subset also re-scores its own pre-update RCM). This is the most GPU time of any stage outside the suite.
- **`suite`** uses `configs/experiment_reproduce.json`: bf16, batch 32, which matches the step counts in Sami's summary (1,041 optimizer steps for 33,282 examples) and the name of their output folder (`rcm-all-bf16-b32-v1`). Ask Sami for their `resolved_config.json` to confirm every setting. Based on `runtime_seconds` in their summary, the 18 updates took about 3 GPU-hours in bf16, most of it the three fresh-training runs. bf16 needs a CUDA GPU. Smoke-test the same machinery first with `check`.
- **`robust`** writes to `outputs/experiment_suite/diagnostics/`. Read tables only from an attempt whose `validation.json` says `complete`.

## Reference numbers to compare against

Use these to judge a rerun. They come from the committed results and from the files in the shared `Result/` folder.

**Core seed-42 run (Ariful, `docs/rq2_apfd_analysis.md`).** 10,261 V0-correct old tests, 802 negative flips (7.82%), V0 test accuracy 90.45%.

| Ranking | APFD | Recall@5% | Recall@10% |
|---|---:|---:|---:|
| RCM | 82.15% | 46.01% | 63.09% |
| Softmax | 87.84% | 37.91% | 60.35% |

RQ2, over the 710 incoming-destination flips: taxonomy-related 32.82% (permutation null 9.94%), exact culprit Top-1 46.90% (null 6.60%), dominant destination 10/25 classes.

**Controlled suite (Sami, `Result/Sami/summary/individual.csv`).** 10,324 eligible old tests.

| Condition | Flips (seeds 43/44/45) | RCM Recall@5% | Softmax Recall@5% |
|---|---|---|---|
| c22 replay | 870 / 928 / 887 | 46.9 / 45.0 / 44.9% | 37.4 / 35.1 / 35.4% |
| c22 full-data continuation | 233 / 228 / 222 | 59.7 / 57.5 / 61.3% | 63.9 / 63.2 / 59.5% |
| c22 fresh training | 313 / 290 / 340 | 50.8 / 53.4 / 49.7% | 55.3 / 54.8 / 53.8% |

**RCM variants (Sami, `RCM_latest_experiment_summary.pdf`)**, mean Recall@5% for replay / full data / fresh: Softmax 35.96 / 62.19 / 54.64%; original RCM 45.60 / 59.46 / 51.32%; original RCM + Softmax 42.56 / 67.93 / 58.17%.

**RQ3 sweeps (Felix, notes in `Result/Felix/image.png`).** Mean pre-update RCM vs flip rate across the five incoming candidates: Kendall τ-b = 0.60. Recall@5% at 5 incoming CWEs: RCM 38.73% vs Softmax 57.23%; at 18: 43.27% vs 37.35%.

**Final ranking robustness.** No real-data output has been shared yet, so there is nothing to compare against. The first `robust` run produces the reference.

## Not covered

- Sami's "sequential guided replay" study (`Result/Sami/primary-results/`, 120 trainings) has no code in the repository, so it cannot be reproduced from here.
- Felix's RQ3 numbers have only figures as a reference, not tables, so a comparison is visual until the first `rq3` run is committed.
