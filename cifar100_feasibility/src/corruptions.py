"""Phase 7 (optional): domain-incremental check. Instead of adding new classes,
corrupt 10 existing old classes (Gaussian blur + noise) and update-train the
base model (no head change) on corrupted images + replay of the other 80
classes. Repeats the Phase 5 AUROC comparison with "new-class centroids"
replaced by centroids of the corrupted-class data — answering: does
feat_sim_new beat clip_sim_new once the shift is low-level/pixel rather than
semantic? (CLIP is expected to be largely blind to it.)
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import transforms

from analyze import class_centroids, cosine_sim_to_centroids, metric_auroc_ap
from data import (CIFAR100_MEAN, CIFAR100_STD, IndexedCIFAR100, _class_indices, _restrict_per_class,
                  _sample_replay, build_or_load_split, eval_loaders, get_raw, train_transform)
from extract import extract_clip, extract_resnet, load_clip
from models import build_model
from update import train_one_epoch
from utils import add_quick_arg, data_root, evaluate_accuracy, get_device, load_config, log, save_json, seed_dir, set_seed

N_CORRUPT_CLASSES = 10


class AddGaussianNoise:
    def __init__(self, sigma: float):
        self.sigma = sigma

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x + torch.randn_like(x) * self.sigma, 0.0, 1.0)


def corrupt_train_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.GaussianBlur(kernel_size=5, sigma=1.5),
        transforms.ToTensor(),
        AddGaussianNoise(0.08),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])


def corrupt_eval_transform() -> transforms.Compose:
    """No crop/flip: a fixed (but still randomly-noised) corrupted view, for
    extracting corrupted-class centroids."""
    return transforms.Compose([
        transforms.GaussianBlur(kernel_size=5, sigma=1.5),
        transforms.ToTensor(),
        AddGaussianNoise(0.08),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])


def pick_corrupt_classes(split: dict) -> list[int]:
    """The 10 old classes with the lowest fine index (remapped labels 0-9)."""
    old_fine = split["old_fine"]
    chosen_fine = old_fine[:N_CORRUPT_CLASSES]
    log("Corrupting these 10 old classes:")
    for f in chosen_fine:
        log(f"  fine={f:3d} {split['fine_names'][f]}")
    return chosen_fine


def build_corrupt_update_loader(cfg: dict, root, split: dict, corrupt_fine: list[int], seed: int) -> DataLoader:
    label_map = {int(k): v for k, v in split["label_map"].items()}
    other_fine = [f for f in split["old_fine"] if f not in corrupt_fine]
    max_train = cfg["data"].get("max_train_per_class")
    bs = cfg["update_train"]["batch_size"]
    nw = cfg["data"]["num_workers"]

    train_raw = get_raw(root, train=True)

    corrupt_idx = [i for i, t in enumerate(train_raw.targets) if t in corrupt_fine]
    corrupt_idx = _restrict_per_class(train_raw.targets, corrupt_idx, max_train, seed)
    corrupt_ds = IndexedCIFAR100(train_raw, corrupt_idx, label_map, corrupt_train_transform())

    other_by_class = _class_indices(train_raw.targets, other_fine)
    replay_idx = _sample_replay(other_by_class, cfg["replay"]["replay_ratio"], seed)
    if max_train is not None:
        replay_idx = _restrict_per_class(train_raw.targets, replay_idx, max_train, seed)
    replay_ds = IndexedCIFAR100(train_raw, replay_idx, label_map, train_transform())

    log(f"Corrupt-class train: {len(corrupt_idx)} images | replay (other 80 classes): {len(replay_idx)} images")
    combined = ConcatDataset([corrupt_ds, replay_ds])
    return DataLoader(combined, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=True, drop_last=True)


def build_corrupt_centroid_loader(cfg: dict, root, split: dict, corrupt_fine: list[int], seed: int,
                                  transform) -> DataLoader:
    label_map = {int(k): v for k, v in split["label_map"].items()}
    max_train = cfg["data"].get("max_train_per_class")
    bs = cfg["base_train"]["batch_size"]
    nw = cfg["data"]["num_workers"]

    train_raw = get_raw(root, train=True)
    idx = [i for i, t in enumerate(train_raw.targets) if t in corrupt_fine]
    idx = _restrict_per_class(train_raw.targets, idx, max_train, seed)
    ds = IndexedCIFAR100(train_raw, idx, label_map, transform)
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)


def main():
    parser = argparse.ArgumentParser(description="Phase 7 (optional): domain-incremental corruption check.")
    parser.add_argument("--config", default=None)
    add_quick_arg(parser)
    args = parser.parse_args()

    cfg = load_config(args.config, quick=args.quick)
    seed = args.seed if args.seed is not None else cfg["seeds"][0]
    set_seed(seed)
    device = get_device()
    log(f"Device: {device} | seed: {seed} | quick: {args.quick}")

    root = data_root(cfg)
    out_dir = seed_dir(cfg, seed)
    split = build_or_load_split(cfg, root, seed, out_dir)

    base_ckpt_path = out_dir / "base_model.pt"
    if not base_ckpt_path.exists():
        raise FileNotFoundError(f"{base_ckpt_path} not found — run train_base.py first.")
    art_path = out_dir / "artifacts.npz"
    if not art_path.exists():
        raise FileNotFoundError(f"{art_path} not found — run extract.py first (Phase 7 reuses its old-model "
                                "extraction on the clean old-class test set).")

    art = dict(np.load(art_path))
    corrupt_fine = pick_corrupt_classes(split)

    base_ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(num_classes=90)
    model.load_state_dict(base_ckpt["model_state_dict"])
    model = model.to(device)

    train_loader = build_corrupt_update_loader(cfg, root, split, corrupt_fine, seed)
    tcfg = cfg["update_train"]
    optimizer = torch.optim.SGD(model.parameters(), lr=tcfg["lr"], momentum=tcfg["momentum"],
                                weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"])

    old_test_loader = eval_loaders(cfg, root, split, seed)["old_test"]
    for epoch in range(1, tcfg["epochs"] + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        acc = evaluate_accuracy(model, old_test_loader, device)
        scheduler.step()
        log(f"epoch {epoch}/{tcfg['epochs']} | train_loss {train_loss:.4f} | old_test_acc {acc:.4f}")

    torch.save({"model_state_dict": model.state_dict(), "num_classes": 90, "seed": seed},
              out_dir / "corrupted_model.pt")
    log(f"Saved {out_dir / 'corrupted_model.pt'}")

    model.eval()
    _, pred_new_corrupt, _ = extract_resnet(model, old_test_loader, device)

    clip_model, clip_preprocess = load_clip(cfg, device)
    old_model = build_model(num_classes=90)
    old_model.load_state_dict(base_ckpt["model_state_dict"])
    old_model = old_model.to(device).eval()

    corrupt_resnet_loader = build_corrupt_centroid_loader(cfg, root, split, corrupt_fine, seed, corrupt_eval_transform())
    corrupt_clip_loader = build_corrupt_centroid_loader(cfg, root, split, corrupt_fine, seed, clip_preprocess)
    feat_corrupt, _, y_corrupt = extract_resnet(old_model, corrupt_resnet_loader, device)
    clip_emb_corrupt = extract_clip(clip_model, corrupt_clip_loader, device)

    corrupt_classes = sorted(np.unique(y_corrupt).tolist())
    corrupt_feat_centroids = class_centroids(feat_corrupt, y_corrupt, corrupt_classes)
    corrupt_clip_centroids = class_centroids(clip_emb_corrupt, y_corrupt, corrupt_classes)

    y_true, pred_old = art["y_true"], art["pred_old"]
    correct_old = pred_old == y_true
    neg_flip_corrupt = correct_old & (pred_new_corrupt != y_true)
    nfr = float(neg_flip_corrupt.sum() / len(y_true))
    log(f"Domain-incremental NFR: {nfr:.4f} ({int(neg_flip_corrupt.sum())}/{len(y_true)})")

    feat_sim = cosine_sim_to_centroids(art["feat_old"], corrupt_feat_centroids).max(axis=1)
    clip_sim = cosine_sim_to_centroids(art["clip_emb"], corrupt_clip_centroids).max(axis=1)
    predictors = {
        "margin_risk": 1.0 - art["softmax_margin_old"],
        "clip_sim_corrupt": clip_sim,
        "feat_sim_corrupt": feat_sim,
    }
    predictors_pop = {k: v[correct_old] for k, v in predictors.items()}
    neg_flip_pop = neg_flip_corrupt[correct_old]
    log(f"Flip-prediction population: {int(correct_old.sum())} samples, {int(neg_flip_pop.sum())} flip")

    auroc_ap = metric_auroc_ap(predictors_pop, neg_flip_pop, cfg["analysis"]["n_bootstrap"], seed)
    for name, m in auroc_ap.items():
        log(f"  {name}: AUROC={m['auroc']} (95% CI {m['auroc_ci95']})")

    feat_auroc = auroc_ap["feat_sim_corrupt"]["auroc"]
    clip_auroc = auroc_ap["clip_sim_corrupt"]["auroc"]
    if feat_auroc is not None and clip_auroc is not None:
        log(f"feat_sim beats clip_sim under pixel-level corruption: {feat_auroc > clip_auroc} "
            f"(feat={feat_auroc:.3f} vs clip={clip_auroc:.3f})")

    results = {
        "seed": seed,
        "corrupt_fine_classes": corrupt_fine,
        "negative_flip_rate": nfr,
        "flip_population_size": int(correct_old.sum()),
        "auroc_ap": auroc_ap,
        "feat_beats_clip": (None if feat_auroc is None or clip_auroc is None else bool(feat_auroc > clip_auroc)),
    }
    save_json(results, out_dir / "corruption_results.json")
    log(f"Saved {out_dir / 'corruption_results.json'}")


if __name__ == "__main__":
    main()
