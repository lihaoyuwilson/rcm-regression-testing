"""Collect the RQ reports into one summary and record the environment."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

GUIDE = """## How to read these results

### Setting

- **V0**: the original classifier (25 CWE classes). **Update**: V0 fine-tuned to 47 classes (22 new, "incoming").
- **Negative flip**: an old-class test that V0 classified correctly and the updated model gets wrong. Only tests V0 got right
  (**eligible tests**) can flip, so every ranking metric is computed on them.
- **Flip rate**: negative flips / eligible tests.
- Every method ranks the eligible tests *before* the update, from most to least likely to flip, using only V0 and the
  incoming classes' training data. A good ranking puts the tests that will flip near the top.

### Methods

A = cosine similarity of a test's V0 embedding to the closest incoming-class centroid, B = to its own class centroid,
C = to the closest other old-class centroid. Centroids come from training data.

| Method | Ranks tests by |
|---|---|
| RCM | A - B: pulled toward a new class more than held by its own class |
| Extended RCM | max(A - B, C - B): also counts a pull toward another old class |
| Softmax margin | 1 - (p1 - p2): V0 is unsure between its top two classes |
| Hybrid: RCM + Softmax | RCM's top test first, then alternating unique picks from RCM and Softmax margin |
| Hybrid: Extended RCM + Softmax | The same alternation with Extended RCM |
| Incoming similarity | A alone |
| Random | A random order (baseline) |

### Ranking metrics (higher is better unless noted)

| Metric | Meaning |
|---|---|
| Recall@k% | Share of all negative flips found if you run only the top k% of the ranked tests (k = 1, 5, 10, 20, 50; the number of tests is rounded up). **Recall@5% is the headline**: the realistic case of a small test budget. Random gives about k%. |
| APFD | Average Percentage of Faults Detected: the area under the curve of flips found vs tests run, for the whole ranking. 1 = all flips first, 0.5 = random, 0 = all flips last. Formula: 1 - (sum of flip positions) / (n x m) + 1 / (2n), for n tests and m flips. It rewards the whole order, not just the top. |
| AUROC | Probability that a randomly chosen flipped test is ranked above a randomly chosen non-flipped one. 0.5 = random, 1 = perfect. Like APFD, it measures the whole ranking. |
| Average precision (AP) | Mean precision at the position of each flip; emphasizes the top of the ranking more than AUROC. Random gives about the flip rate. |
| Budget for 80% recall (lower is better) | Share of tests you must run to find 80% of the flips. |

A method can win at Recall@5% and lose on APFD/AUROC: it is better at the very top but worse further down. That is the
pattern of RCM against Softmax margin, and the reason for the hybrids.

### Uncertainty and statistics

| Shown as | What it measures | What it does not cover |
|---|---|---|
| mean ± SD over seeds 0, 21, 42 | Spread across three separately trained updates (training randomness: replay sample, data order, new-class initialization) | With 3 seeds, only a rough indication; not a confidence interval |
| 95% bootstrap interval [low, high] | Resample the eligible tests of one run with replacement (1,000 times for RQ3, 500 for the RQ1 ablation), score both methods on each resample, and take the middle 95% of their differences. If it excludes 0, the difference is not an accident of which tests are in the test set | Training randomness: the model is fixed |
| Wins (robustness) | In how many of the runs the first method beats the second | Size of the difference |
| Permutation p (RQ2) | Shuffle destinations or culprits 10,000 times; p = share of shuffles that match at least as well as observed (smallest possible: 1/10,001 = 0.0001) | Assumes the shuffled units are exchangeable; not adjusted for multiple comparisons |
| Kendall tau-b (RQ3) | Rank correlation between a run's mean pre-update RCM and its flip rate (-1 to 1) | Causation; based on 7 runs |
| Mann-Whitney U, rank-biserial (RQ2) | Whether flips into new classes have higher RCM than old-to-old flips; rank-biserial is the effect size (-1 to 1) | |
| Cohen's kappa (RQ2 review) | Agreement between two reviewers beyond chance (1 = perfect, 0 = chance) | Accuracy of either reviewer |

### RQ2 terms

- **Predicted culprit**: the incoming class whose centroid is closest to the test in V0's embedding space (the class
  behind A). **Top-1 / Top-3**: the actual destination is the closest / among the three closest.
- **Taxonomy-related**: the two CWEs are parent, child or siblings in MITRE CWE View 1000.
- **Uniform / frequency-weighted chance**: guessing a destination uniformly / in proportion to incoming training counts.
- **Enrichment**: observed rate divided by the permutation (chance) rate.
- **Dominant destination**: for one old class, the most common destination of its flips, compared with V0's most common
  predicted culprit for that class.
"""


def run(cfg):
    out = Path(cfg["results"])
    out.mkdir(parents=True, exist_ok=True)
    parts = ["# Results", "", "Generated by `python -m rcm.pipeline all` from `configs/experiments.json`.", "",
             GUIDE]
    for section in ("rq1", "rq2", "rq3"):
        readme = out / section / "README.md"
        if readme.is_file():
            parts += [readme.read_text().replace("\n# ", "\n## ").replace("# ", "## ", 1), ""]
        elif (out / section).is_dir():
            parts += [f"## {section}", "", f"See `{section}/`.", ""]
    (out / "SUMMARY.md").write_text("\n".join(parts) + "\n")
    env = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        env["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        env["commit"] = None
    try:
        import torch
        import transformers
        env.update(torch=torch.__version__, transformers=transformers.__version__,
                   cuda=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                   mps=bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()))
    except ImportError:
        pass
    (out / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    print(f"Wrote {out / 'SUMMARY.md'}")
