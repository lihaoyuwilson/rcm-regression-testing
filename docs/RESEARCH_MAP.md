# Experiment map (current branch)

| Stage | Script | Input | Output | Needed to replicate the core method? |
| --- | --- | --- | --- | --- |
| Download | `scripts.download_nvd` | Public NVD yearly feeds | `data/raw/cve.csv` | Yes, unless using an existing labeled CSV |
| Dataset preparation | `scripts.prepare_cve` | Labeled CSV | `train.csv`, `val.csv`, `test.csv`, `manifest.json` | Yes |
| Original model | `scripts.train_old_cwe` | Old train/validation | `outputs/old_cwe_seed42/best_model/` | Yes |
| RCM scores | `scripts.score_preupdate` | Frozen old model, old/incoming train, old test | `outputs/preupdate_seed42/preupdate_scores.csv` | Yes |
| Model update | `scripts.update_cwe` | Old checkpoint, incoming train, random old replay, pre-update CSV | `outputs/update_seed42/old_test_regressions.csv` | Yes |
| RQ1 | `scripts.evaluate_rq1` | Post-update aligned outcomes | `outputs/rq1_seed42/ranking_metrics.json` | Yes |
| Budget / CWE exploration | `scripts.analyze_regressions` | Outcomes, manifest | Charts and class tables | No |
| Experiment 2 | `scripts.experiment2_ablation` | Outcomes, manifest | Ablation metrics + paired bootstrap intervals | No |
| Experiment 3 | `scripts.experiment3_diagnosis` | Old model, train/test CSV, outcomes | Top-1/Top-3 destination and class-risk analyses | No |
| Experiment 4 | `scripts.experiment4_mechanism` | Outcomes, manifest | RCM decomposition / subtype / missed-case reports | No |

## Research questions

- **RQ1:** Can pre-update embedding geometry prioritize future negative flips? Primary comparisons: RCM, softmax-margin uncertainty, incoming proximity, random ranking.
- **RQ2:** Does RCM provide diagnostic information? Destination Top-1/Top-3 among incoming-destination flips, class-level associations, failure patterns. Destination agreement **does not establish a causal culprit**.
- **RQ3 (not yet completed):** Does performance persist across seeds, incoming-class subsets, replay fractions and domains?

## One update's current pilot metrics

- 25→47 CWE classes; 5% old training replay; old classifier seed 42, single update seed 42.
- 10,321 originally correct old-class held-out tests; 818 negative flips.
- RCM Average Precision 0.6352, Recall@5% 0.4841, Recall@10% 0.6553.
- Softmax-margin Average Precision 0.5439, Recall@5% 0.3692, Recall@10% 0.6100.
- RCM Top-1 predicted incoming destination 375/743 and Top-3 572/743.
- Exploratory mechanism result: at a 10% common testing budget, RCM finds 510 old→incoming and 26 old→old regressions; softmax finds 431 and 68 respectively.

**Interpretation:** RCM is promising particularly at small test budgets and for errors landing in incoming classes, but softmax has higher global AUROC and better old→old regression coverage. Avoid claims of generalization before independent updates are tested.

## What's exploratory vs stable?

The formula, data alignment contract, negative-flip definition and fixed-ranking evaluation are the **core method**. Class-specific observations, proposed score improvements and the current baseline comparisons are **empirical hypotheses from one update**. Keep these clearly distinguished when sharing the repository.

## Documentation debt

Older single-stage documents (`EXPERIMENT_PLAN.md`, `TRAINING_README.md`) predate subsequent implementation stages and may contain stale future-tense language. This map and root README describe the current branch. A future refactor can relocate analysis scripts and unify settings, but should preserve existing script entry points until integration tests cover the whole pipeline.
