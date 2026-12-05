# Relative Centroid Margin (RCM)

**Research prototype:** predict which previously correct tests will regress after a class-incremental model update, using only the *frozen original model*.

**Setting:** CySecBERT classifies CVE descriptions into CWE classes. The original model (V0) knows 25 classes; the update adds 22 incoming classes (47 in total) with 5% replay of old training data. A *negative flip* is an old-class test that V0 got right and the updated model gets wrong.

```text
A(x)   = max cosine(V0_encoder(x), incoming-class training centroid)
B(x)   = cosine(V0_encoder(x), own old-class training centroid)
RCM(x) = A(x) - B(x)                 # larger = higher predicted regression risk
```

Centroids come from training data only. The updated model and the observed flips are never used to compute a risk score.

## One pipeline

Every experiment in the report is produced by one package, `rcm.pipeline`, from one config, [`configs/experiments.json`](configs/experiments.json):

```bash
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q

python -m rcm.pipeline plan     # the 14 update runs and which are finished
python -m rcm.pipeline all      # data -> V0 -> scores -> updates -> evaluate -> RQ1 -> RQ2 -> RQ3 -> report
```

`bash scripts/reproduce.sh` does the same. Every stage skips finished work, so it can be stopped and resumed. Results go to `results/pipeline/` (`SUMMARY.md` collects them). Step-by-step instructions, run times and the Mac notes are in [docs/reproduce.md](docs/reproduce.md).

| Stage | What it does |
|---|---|
| `data` | Downloads the NVD feeds once, prepares the frozen 25 + 22 class split and pins its SHA-256 checksums |
| `v0` | Trains the 25-class model (seed 42) |
| `scores` | Frozen pre-update scores for every method |
| `updates` | Trains every update run in the config |
| `evaluate` | Every method and metric on every finished run, on one shared test cohort (checked) |
| `rq1`, `rq2`, `rq3` | The analyses below (`rq3` includes robustness across all runs) |
| `cifar100` | Leo's image-domain experiment, part of RQ3 (run `rq3` again after it) |
| `report` | `results/pipeline/SUMMARY.md` and `environment.json` |

### Experiment design

All runs share one dataset split, one V0 and one old-class test set, and use one training recipe (fp32, batch 8 x gradient accumulation 2, learning rate 2e-5, max length 256, 3 epochs; fresh training 10). Each update run changes **one factor** from the base run (seed 42, 22 incoming classes, 5% replay, continuation from V0):

| Factor | Levels | Seeds |
|---|---|---|
| Update seed | 0, 21, 42 | 0, 21, 42 |
| Replay fraction | 1%, 2.5%, 5%, 10% | 42 |
| Incoming classes | 3, 5, 8, 10, 15, 18, 22 (one random subset per size, subset seed 42) | 42 |
| Training strategy | replay continuation, full-data continuation, fresh training from CySecBERT | 42 |

The base run is shared by every factor, so there are 14 distinct runs. See [docs/seeds_and_settings.md](docs/seeds_and_settings.md).

### Risk rankings (methods)

Every run is evaluated with the same rankings, defined once in [`rcm/pipeline/methods.py`](rcm/pipeline/methods.py). Ties are broken by ascending CVE ID. With C = cosine to the closest *other old* class centroid:

| Method | Definition |
|---|---|
| RCM | A - B |
| Extended RCM | max(A - B, C - B): also catches pulls toward another old class |
| Softmax margin | 1 - (p1 - p2) of V0's softmax |
| Hybrid: RCM + Softmax | Start with RCM's top test, then alternate unique picks from RCM and Softmax margin |
| Hybrid: Extended RCM + Softmax | The same alternation with Extended RCM |
| Incoming similarity | A alone |
| Random | Uniform random order (seed 3407) |

### Metrics

Defined once in [`rcm/pipeline/metrics.py`](rcm/pipeline/metrics.py), on tests V0 classified correctly: Recall at 1/5/10/20/50% of the test budget (k = ceil(n x budget)), APFD, AUROC, average precision, and the budget needed to find 80% of flips. Recall@5% is the headline measure.

### Research questions

| | Question | Output |
|---|---|---|
| RQ1 | Does RCM find negative flips earlier than the baselines? Seed-42 base run, every method and metric, discovery curves; repeated over seeds 0/21/42; budget, ablation, mechanism and diagnosis analyses | `results/pipeline/rq1/` |
| RQ2 | Can V0 tell where a flip will go and why? CWE-taxonomy relation of flips, predicted-culprit accuracy, dominant destinations against chance baselines, high-RCM triage, and the two-reviewer manual check | `results/pipeline/rq2/` ([details](docs/rq2_apfd_analysis.md)) |
| RQ3 | Are the findings robust and do they generalize? (a) How replay fraction, number of incoming classes and training strategy change flips and the rankings; (b) robustness: paired method differences over all 14 runs (mean, median, wins); (c) generalization: ResNet-18 on CIFAR-100, 90 -> 100 classes, seeds 0-2 | `results/pipeline/rq3/` (`robustness/`, `generalization_cifar100/`; [CIFAR details](cifar100_feasibility/README.md)) |

RQ2 needs the MITRE CWE catalog XML at `data/raw/cwec.xml` (see [docs/reproduce.md](docs/reproduce.md)).

## Project layout

```text
configs/experiments.json   # every experiment: data, recipe, factors, budgets
rcm/
  pipeline/                # the one entry point: python -m rcm.pipeline <stage>
    config.py              #   runs implied by the config
    train.py               #   data, V0, scores, updates
    methods.py, metrics.py #   rankings and metrics shared by every analysis
    evaluate.py            #   every method x metric for every run
    rq1.py rq2.py rq3.py (+ robustness.py, cifar100.py) report.py
  workflows/               # single training and scoring steps the pipeline calls
  scoring.py data.py nvd.py update_data.py evaluation.py analysis.py
cifar100_feasibility/      # Leo's CIFAR-100 code (run by the cifar100 stage)
results/ariful_seed42/     # Ariful's original seed-42 RQ1/RQ2 export and the manual review ratings
tests/
```

Generated `data/`, `outputs/` and model checkpoints stay outside Git.

**Limitations:** a random stratified (not temporal) CVE split with some repeated descriptions across splits; one subset per incoming-class size; the factor sweeps use one seed; training cost is not modeled.

## Contributors and the role of AI assistance

The research questions, the RCM method, the experiment design and each analysis were written by the team members, on their own branches:

| Contributor | Contribution | Now in |
|---|---|---|
| Haoyu Li | RCM method, data preparation, V0 and update training, scoring, RQ1 ranking and supplementary analyses | `rcm/`, `rcm/workflows/`, `rcm/pipeline/rq1.py` |
| Md Ariful Hossain | RQ1 APFD, RQ2 taxonomy, culprit, dominant-destination and chance analyses, manual diagnostic review | `rcm/pipeline/rq2.py`, APFD in `metrics.py`, `results/ariful_seed42/` |
| Felix | RQ3 seed, replay-fraction and incoming-class sweeps (seeds 0/21/42, subset sampling) | `rcm/pipeline/config.py`, `rq3.py` |
| Sami | Training-strategy comparison, 3-class point, Extended RCM, hybrid rankings, ranking robustness | `strategies` in the config, `methods.py`, `robustness.py`, `rcm/workflows/score_old_margin.py` |
| Leo | CIFAR-100 generalization experiment (added unchanged and committed under his name) | `cifar100_feasibility/`, `rcm/pipeline/cifar100.py` |

Each contributor first wrote their analysis as separate scripts, with their own seeds and settings. To present one consistent experiment, those analyses were rewritten into the single pipeline above, with one config, one training recipe, one set of method names and one metrics module. The original scripts are kept in git history, not in `main`: Felix's sweeps on branch `felix`, Ariful's analysis on `ariful-rq2-analysis`, and Sami's controlled experiment suite, Colab notebooks and diagnostics on `khalayli/final-ranking-robustness` (Sami's suite also ran seeds 43-45 in bf16 on Colab; those runs are a cross-check, described in [docs/seeds_and_settings.md](docs/seeds_and_settings.md)).

Claude (an AI assistant), directed by the project lead, acted only as the **integrator and organizer**. It merged the contributors' branches, resolved conflicts, ported their analyses into the shared pipeline without changing their definitions (and checked that the ported code reproduces their numbers), wrote the reproduction runbook and tests, and ran the reproduction. Commits it made carry a `Co-Authored-By: Claude` trailer, so its changes can be told apart from the team's in `git log`.
