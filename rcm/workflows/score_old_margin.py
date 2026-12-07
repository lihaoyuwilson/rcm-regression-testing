"""Score the old-margin term C for the expanded RCM (RCM3) with the frozen V0.

C is each old test's cosine similarity to the closest *other* old-class
centroid. It depends only on V0, the old training data and the old test set,
so one file serves every seed-42 update, including the incoming-class subsets.

RCM3 = max(A - B, C - B) = max(RCM, old_margin), as in Sami's ranking variants.

  python -m rcm.pipeline scores   (or python -m rcm.workflows.score_old_margin)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rcm.scoring import _normalize
from rcm.workflows.score_preupdate import class_centroids, extract, read_rows


def old_margin_components(test_embeddings, labels, old_centroids):
    """Return B (own-class similarity), C (closest other old class) and its label."""
    z = _normalize(np.asarray(test_embeddings, dtype=np.float64))
    centers = _normalize(np.asarray(old_centroids, dtype=np.float64))
    labels = np.asarray(labels, dtype=int)
    sims = z @ centers.T
    rows = np.arange(len(z))
    own = sims[rows, labels]
    sims[rows, labels] = -np.inf
    closest = sims.argmax(axis=1)  # ties resolved by the lowest label, as in ranking_variants
    return own, sims[rows, closest], closest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/processed/cve_25_22"))
    p.add_argument("--model-dir", type=Path, default=Path("outputs/old_cwe_seed42/best_model"))
    p.add_argument("--preupdate-dir", type=Path, default=Path("outputs/preupdate_seed42"))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--tolerance", type=float, default=1e-3,
                   help="Max allowed difference between recomputed and saved own-class similarity.")
    args = p.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    old_count = int(manifest["old_class_count"])
    train_old = read_rows(args.data_dir / "train.csv", "old")
    test_old = read_rows(args.data_dir / "test.csv", "old")
    device = torch.device("mps" if torch.backends.mps.is_available() else
                          "cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    if model.config.num_labels != old_count:
        raise ValueError(f"Checkpoint has {model.config.num_labels} classes; expected {old_count}")

    print("Old-class centroids from TRAINING data (frozen V0)", flush=True)
    z_old, _, _ = extract(model, tokenizer, train_old, device, args.batch_size, args.max_length)
    centroids, _ = class_centroids(z_old, np.array([r["label"] for r in train_old]), list(range(old_count)))
    del z_old
    print("Old test embeddings (frozen V0)", flush=True)
    z_test, _, _ = extract(model, tokenizer, test_old, device, args.batch_size, args.max_length)
    labels = np.array([r["label"] for r in test_old])
    own, closest_sim, closest = old_margin_components(z_test, labels, centroids)

    with (args.preupdate_dir / "preupdate_scores.csv").open(newline="", encoding="utf-8") as f:
        saved = {r["cve_id"]: r for r in csv.DictReader(f)}
    if set(saved) != {r["cve_id"] for r in test_old}:
        raise ValueError("Old test CVE IDs differ from the saved pre-update scores")
    diffs = np.array([abs(float(saved[r["cve_id"]]["own_similarity"]) - own[i]) for i, r in enumerate(test_old)])
    print(f"Own-class similarity vs saved pre-update scores: max abs diff {diffs.max():.2e}", flush=True)
    if diffs.max() > args.tolerance:
        raise ValueError(f"Recomputed own-class similarity differs from saved scores by {diffs.max():.2e}")

    out = args.preupdate_dir / "old_margin_scores.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["cve_id", "own_similarity", "closest_old_similarity",
                                               "closest_old_label", "old_margin"])
        writer.writeheader()
        for i, r in enumerate(test_old):
            b = float(saved[r["cve_id"]]["own_similarity"])  # keep B identical to the saved RCM
            writer.writerow({"cve_id": r["cve_id"], "own_similarity": b,
                             "closest_old_similarity": float(closest_sim[i]),
                             "closest_old_label": int(closest[i]),
                             "old_margin": float(closest_sim[i]) - b})
    (args.preupdate_dir / "old_margin_summary.json").write_text(json.dumps({
        "model_dir": str(args.model_dir), "data_dir": str(args.data_dir), "old_test_size": len(test_old),
        "max_abs_own_similarity_diff": float(diffs.max()),
        "definition": "old_margin = C - B; C = max cosine to another old-class centroid (frozen V0 CLS)",
    }, indent=2) + "\n")
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
