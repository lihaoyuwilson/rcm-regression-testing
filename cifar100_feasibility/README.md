# Embedding-Guided Regression Prediction — Feasibility Test

Feasibility experiment for RQ1: when a ResNet-18 trained on 90 CIFAR-100
classes is extended to the full 100, does semantic proximity (in CLIP or the
old model's own feature space) to the newly added classes predict which old
test samples suffer a *negative flip* — beyond what the old model's softmax
margin already predicts?

See `/home/singouini/Downloads/plan.md` for the full experimental design and
go/no-go criteria this implements.

## Setup

```bash
cd regtest
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```

Requires a CUDA GPU for full-scale runs; `--quick` works on CPU.

CIFAR-100 (~170MB) downloads automatically into `./data/` on first run.

## Running

```bash
bash run_all.sh --quick   # smoke test: 1 seed, ~1 epoch each phase, small data subset, <5 min
bash run_all.sh           # full run: seeds 0, 1, 2; 50 base epochs; 20 update epochs
```

Or run a single phase/seed directly, e.g.:

```bash
venv/bin/python src/train_base.py --seed 0          # Phase 2
venv/bin/python src/update.py --seed 0 --track_epochs  # Phase 3 (+ RQ2 margin tracking)
venv/bin/python src/extract.py --seed 0             # Phase 4
venv/bin/python src/analyze.py --seed 0             # Phase 5
venv/bin/python src/analyze.py --aggregate --seeds 0,1,2  # Phase 6
```

Every script accepts `--quick`. All intermediate artifacts are cached under
`outputs/seed_{s}/`, so re-running a later phase never retrains earlier ones.

## Expected runtimes (RTX 4070 Super class GPU)

| Phase | Full run | `--quick` |
|---|---|---|
| 2: base training (50 epochs, 90 classes) | ~20-30 min | <1 min |
| 3: update training (20 epochs) | ~5-10 min | <1 min |
| 4: extraction (ResNet + CLIP embeddings) | ~2-3 min | <1 min |
| 5: analysis (bootstrap, CV, figures) | ~1-2 min | <1 min |
| Full `run_all.sh` (3 seeds) | ~1.5-2 hours | <5 min (1 seed) |

## Outputs

```
outputs/
  seed_{s}/
    split.json        # 90/10 class split, label remapping, replay indices
    base_model.pt      # Phase 2
    updated_model.pt    # Phase 3
    epoch_track.npz     # Phase 3, only with --track_epochs (RQ2)
    artifacts.npz       # Phase 4: predictions, margins, features, CLIP embeddings
    results.json        # Phase 5: all metrics for this seed
    figures/             # Phase 5: ROC, recall@k, class scatter, feat_sim histogram
  summary.md            # Phase 6: mean ± std across seeds + go/no-go verdicts
```

## Notes

- The 90/10 class split is deterministic (`heldout_strategy` in `config.yaml`);
  only the replay-buffer sample is seeded per run.
- If CLIP (`open_clip_torch`, laion2b_s34b_b79k) fails to download, it falls
  back to the `openai` pretrained weights. If both fail, see plan.md section 6
  (DINOv2 ViT-S/14 fallback) — not implemented here, left as a manual lever.
- Phase 7 (`corruptions.py`, domain-incremental check) is optional; run with
  `venv/bin/python src/corruptions.py --seed 0` after Phase 4 has produced
  `artifacts.npz`. Not wired into `run_all.sh`.
- `clip_sim_new` is computed in `analyze.py`'s `compute_predictors()` but excluded from every
  evaluation (AUROC/AP, incremental value, prioritization, figures, go/no-go) — the code is kept
  for provenance, just not reported. `clip_relmargin` is unaffected.
- `results.json` includes `prereg_feat_relmargin_recall10`: a pre-registered confirmatory check
  (feat_relmargin recall@10% > margin_risk recall@10%, CI excludes 0) — only a valid confirmatory
  test on seeds that didn't generate the hypothesis (3, 4, 5), since it was noticed post-hoc on
  seeds 0-2.
