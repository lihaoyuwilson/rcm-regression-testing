"""Ablation: risk-guided replay selection. Instead of update.py's random
stratified replay buffer, pick the globally top-riskiest old-class train
images (no per-class stratification), by one of two scores:
  - margin_risk: 1 - old-model softmax margin (plain hard-example mining,
    no embedding/new-class information at all).
  - feat_relmargin: similarity to the nearest new-class centroid minus
    similarity to the sample's own class centroid, in the old model's
    feature space (the strongest individual flip predictor found in
    analysis). Needs no flip labels, so it can run before update.py.

Writes a new split.json (same class split, replaced replay_indices) and a
copy of base_model.pt into --outputs_dir, so update.py/extract.py/analyze.py
can run against it unmodified via their --outputs_dir override.
"""

from __future__ import annotations

import argparse
import shutil

import numpy as np
import torch

from analyze import class_centroids as class_centroids_list
from analyze import cosine_sim_to_centroids
from data import eval_indices, eval_transform, make_eval_loader
from extract import class_centroids as class_centroids_dense
from extract import extract_resnet, softmax_margin
from models import build_model
from utils import (REPO_ROOT, add_quick_arg, data_root, get_device, load_config,
                    load_json, log, save_json, seed_dir, set_seed)


def main():
    parser = argparse.ArgumentParser(description="Risk-guided replay selection ablation.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--method", required=True, choices=["feat_relmargin", "margin_risk"])
    parser.add_argument("--baseline_outputs_dir", default="outputs",
                         help="Where to read the baseline split.json / base_model.pt from.")
    parser.add_argument("--compare_with", default=None,
                         help="Path to another variant's split.json, to log replay-set Jaccard overlap.")
    parser.add_argument("--replay_ratio", type=float, default=None,
                         help="Override cfg['replay']['replay_ratio'] for this ablation's total "
                              "budget only (config.yaml and update_loaders() are untouched — "
                              "update.py just consumes whatever replay_indices this script writes).")
    parser.add_argument("--floor_ratio", type=float, default=0.0,
                         help="Per-class stratified-random floor (same ratio semantics as the "
                              "baseline replay sampler), guaranteeing every class gets some replay. "
                              "The rest of the fixed total budget is filled by global top-risk "
                              "selection among the remaining pool. 0.0 = pure global top-risk "
                              "(original behavior, some classes may get zero images).")
    add_quick_arg(parser)
    args = parser.parse_args()
    if not args.outputs_dir:
        parser.error("--outputs_dir is required (keeps this ablation out of outputs/).")

    cfg = load_config(args.config, quick=args.quick)
    seed = args.seed if args.seed is not None else cfg["seeds"][0]
    set_seed(seed)
    device = get_device()
    log(f"Device: {device} | seed: {seed} | method: {args.method} | quick: {args.quick}")

    root = data_root(cfg)
    baseline_dir = REPO_ROOT / args.baseline_outputs_dir / f"seed_{seed}"
    split = load_json(baseline_dir / "split.json")

    cfg["outputs_dir"] = args.outputs_dir
    out_dir = seed_dir(cfg, seed)

    model = build_model(num_classes=90)
    ckpt = torch.load(baseline_dir / "base_model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()

    label_map = {int(k): v for k, v in split["label_map"].items()}
    idx = eval_indices(cfg, root, split, seed)
    old_train_raw, old_train_idx = idx["old_train"]
    old_train_loader = make_eval_loader(cfg, old_train_raw, old_train_idx, label_map, eval_transform())
    log(f"Scoring {len(old_train_idx)} old-class train images...")
    feat_old_train, _, y_oldtrain = extract_resnet(model, old_train_loader, device)

    if args.method == "margin_risk":
        margins = softmax_margin(model, old_train_loader, device)
        score = 1.0 - margins
    else:
        new_train_raw, new_train_idx = idx["new_train"]
        new_train_loader = make_eval_loader(cfg, new_train_raw, new_train_idx, label_map, eval_transform())
        feat_new_train, _, y_newtrain = extract_resnet(model, new_train_loader, device)
        new_classes = sorted(np.unique(y_newtrain).tolist())
        new_centroids = class_centroids_list(feat_new_train, y_newtrain, new_classes)
        own_centroids = class_centroids_dense(feat_old_train, y_oldtrain, n_classes=90)

        feat_sim_new = cosine_sim_to_centroids(feat_old_train, new_centroids).max(axis=1)
        own_sim_matrix = cosine_sim_to_centroids(feat_old_train, own_centroids)
        own_feat_sim = own_sim_matrix[np.arange(len(y_oldtrain)), y_oldtrain]
        score = feat_sim_new - own_feat_sim

    replay_ratio = args.replay_ratio if args.replay_ratio is not None else cfg["replay"]["replay_ratio"]
    budget = round(replay_ratio * len(old_train_idx))

    if args.floor_ratio > 0:
        rng = np.random.RandomState(seed)
        floor_pos = []
        for c in np.unique(y_oldtrain):
            class_pos = np.where(y_oldtrain == c)[0]
            n_take = round(args.floor_ratio * len(class_pos))
            floor_pos.extend(rng.choice(class_pos, size=min(n_take, len(class_pos)), replace=False).tolist())
        floor_pos = np.array(sorted(set(floor_pos)), dtype=int)
        top_up_budget = max(0, budget - len(floor_pos))
        remaining_mask = np.ones(len(old_train_idx), dtype=bool)
        remaining_mask[floor_pos] = False
        remaining_pos = np.where(remaining_mask)[0]
        top_up_pos = remaining_pos[np.argsort(-score[remaining_pos])[:top_up_budget]]
        sel_pos = np.concatenate([floor_pos, top_up_pos])
        log(f"Stratified floor: {len(floor_pos)} images (ratio {args.floor_ratio}/class) + "
            f"risk top-up: {len(top_up_pos)} images = {len(sel_pos)} total.")
    else:
        sel_pos = np.argsort(-score)[:budget]

    replay_indices = sorted(int(old_train_idx[i]) for i in sel_pos)
    log(f"Selected {len(replay_indices)} / {len(old_train_idx)} images (budget ratio "
        f"{replay_ratio}).")

    old_names = split["old_names"]
    hist = np.bincount(y_oldtrain[sel_pos], minlength=90)
    top_classes = np.argsort(-hist)[:15]
    log("Top 15 classes by selected-replay count:")
    for c in top_classes:
        if hist[c] > 0:
            log(f"  {old_names[c]:<16} {int(hist[c])}")
    n_zero = int((hist == 0).sum())
    log(f"Classes with zero selected replay images: {n_zero} / 90")

    if args.compare_with:
        other_split = load_json(args.compare_with)
        a, b = set(replay_indices), set(other_split["replay_indices"])
        jaccard = len(a & b) / len(a | b) if (a | b) else 0.0
        log(f"Jaccard overlap with {args.compare_with}: {jaccard:.3f}")

    method_tag = args.method if args.floor_ratio == 0 else f"{args.method}_floor{args.floor_ratio}"
    new_split = {**split, "replay_indices": replay_indices, "replay_method": method_tag}
    save_json(new_split, out_dir / "split.json")
    shutil.copy(baseline_dir / "base_model.pt", out_dir / "base_model.pt")
    log(f"Saved {out_dir / 'split.json'} and copied base_model.pt")


if __name__ == "__main__":
    main()
