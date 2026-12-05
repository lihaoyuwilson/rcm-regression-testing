# Reproduce every result

One command regenerates every result in the report from a fresh clone. Each stage skips work that is already finished, so you can stop at any point, check the numbers, and resume.

```bash
git clone https://github.com/lihaoyuwilson/rcm-regression-testing.git && cd rcm-regression-testing
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q                      # CPU, seconds
python -m rcm.pipeline plan              # what will be trained
python -m rcm.pipeline all               # everything except CIFAR-100
python -m rcm.pipeline cifar100 rq3 report   # optional: RQ3 generalization (Leo's CIFAR-100)
```

`bash scripts/reproduce.sh` (add `cifar100` to include it) runs the same commands. Results go to `results/pipeline/`; `SUMMARY.md` explains every method and metric, then collects every section and `environment.json` records the commit, library versions and GPU.

## Stages

Run `python -m rcm.pipeline <stage> [<stage> ...]`. `all` runs them in this order.

| Stage | Hardware | Produces |
|---|---|---|
| `data` | CPU, network | `data/raw/cve.csv` and the frozen split `data/processed/cve_25_22/`, with checksums in `results/pipeline/data_checksums.txt` |
| `v0` | GPU | `outputs/old_cwe_seed42/` (25 classes) |
| `scores` | GPU | `outputs/preupdate_seed42/`: A, B, C, RCM, Extended RCM's old margin, Softmax margin for every test |
| `updates` | GPU | The 14 update runs (`plan` lists them). Class-subset runs also score their own pre-update RCM |
| `evaluate` | CPU | `<run>/rankings.csv`: every method x metric for each finished run. Fails if runs do not share one old-class test set and V0 predictions |
| `rq1` | CPU (diagnosis loads V0) | `results/pipeline/rq1/`; `--no-supplementary` skips the budget/ablation/mechanism/diagnosis analyses |
| `rq2` | CPU | `results/pipeline/rq2/` |
| `rq3` | CPU | `results/pipeline/rq3/`: update conditions, paired bootstrap 95% CIs for every run (`bootstrap_ci.csv`), plus `robustness/` (paired method differences over all runs) and, once `cifar100` has run, the CIFAR-100 section |
| `cifar100` | GPU | `results/pipeline/rq3/generalization_cifar100/`, from `cifar100_feasibility/` for seeds 0, 1, 2 (install `cifar100_feasibility/requirements.txt` first) |
| `report` | CPU | `results/pipeline/SUMMARY.md`, `environment.json` |

`evaluate`, the analyses and `report` read only saved outputs, so they can be re-run at any time and include whatever runs have finished.

## One dataset, one model, one test set

- **One dataset.** `data` downloads NVD once and records checksums. Re-running never downloads again; it checks the files against the recorded checksums and stops if anything changed. The live NVD feeds change over time, so keep `data/raw/cve.csv` and `data/processed/cve_25_22/` (for example on the team Drive) for as long as the results need to be checked. To reuse a dataset you already downloaded, copy those two paths into the new clone before running `data`.
- **One original model (V0).** Trained once; every update starts from it, except fresh training, which starts from pretrained CySecBERT.
- **One test set, checked.** `evaluate` compares the old-class test IDs, labels and V0 predictions of every run and fails on any difference.

Analyses that read saved predictions give identical numbers from identical inputs. Retraining is not bit-identical on a GPU, so a second full rerun will differ slightly.

## Notes

- **Run folders.** Runs keep the folder names used during the project (`outputs/update_seed42`, `outputs/update_seed42_replay_1pct`, `outputs/incoming_3_subsetseed42_1/update`, `outputs/update_seed42_full_data`, ...), so finished runs are reused rather than retrained.
- **RQ2** needs the MITRE CWE catalog XML at `data/raw/cwec.xml` (path set in the config). Ariful used CWE 5.0 (2026-10-28), SHA-256 `47165a9593def89c69b9ef50c34d99ac68db55df8373613e85e9cc9ceecefb1d`; check the hash with `sha256sum` before comparing numbers.
- **Mac.** Training uses Apple's MPS GPU automatically; it is slower than CUDA. Everything else runs on the CPU.
- **Time.** On a single GPU, V0 and each 5%-replay update take minutes to tens of minutes; full-data continuation and fresh training (10 epochs on all data) take the longest.
- **Changing the experiment.** Edit `configs/experiments.json` (factor levels, recipe, budgets) or pass `--config other.json`. Each factor varies alone around the `base` cell.

## Earlier results, for context only

These came from the contributors' separate scripts, on earlier data downloads and settings. They show roughly what to expect, not targets to match.

- Ariful, seed 42: APFD RCM 82.15% vs Softmax 87.84%; Recall@5% RCM 46.01% vs Softmax 37.91%; RQ2 exact-culprit Top-1 46.90% vs 6.60% permutation null.
- Sami's suite, 22 classes with replay, seeds 43-45 (bf16): Recall@5% RCM about 45-47% vs Softmax about 35-37%.
- Felix: Kendall tau-b 0.60 between mean pre-update RCM and flip rate across five incoming-class candidates.

## Not covered

- Sami's "sequential guided replay" study (`Result/Sami/primary-results/`, 120 trainings) has no code in the repository, so it cannot be reproduced from here.
