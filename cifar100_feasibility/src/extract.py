"""Phase 4: extract predictions, margins, old-model features, and CLIP
embeddings into artifacts.npz.

Centroids are computed here for the 90 old classes (from the full old-class
train set, stored as centroids only — per plan.md). New-class (10) centroids
are left for analyze.py to derive from the per-sample new-train arrays this
script stores (y_newtrain groups clip_emb_newtrain / feat_old_newtrain).
"""

from __future__ import annotations

import argparse

import numpy as np
import open_clip
import torch
import torch.nn.functional as F

from data import build_or_load_split, eval_indices, eval_transform, make_eval_loader
from models import build_model, expand_head
from utils import add_quick_arg, data_root, get_device, load_config, log, seed_dir, set_seed


def load_clip(cfg: dict, device):
    name = cfg["clip"]["model_name"]
    for pretrained in (cfg["clip"]["pretrained"], cfg["clip"]["fallback_pretrained"]):
        try:
            model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pretrained)
            log(f"Loaded CLIP {name} ({pretrained})")
            return model.to(device).eval(), preprocess
        except Exception as e:
            log(f"CLIP {name} ({pretrained}) failed: {e}")
    raise RuntimeError(
        "Both CLIP pretrained weights failed to download. See plan.md section 6: "
        "fall back to DINOv2 ViT-S/14 via torch.hub (resize images to 224)."
    )


@torch.no_grad()
def extract_clip(clip_model, loader, device) -> np.ndarray:
    feats = []
    for images, _ in loader:
        images = images.to(device)
        emb = clip_model.encode_image(images)
        emb = F.normalize(emb.float(), dim=-1)
        feats.append(emb.cpu().numpy())
    return np.concatenate(feats)


@torch.no_grad()
def extract_resnet(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (penultimate_features, preds, labels)."""
    feats, preds, labels_out = [], [], []
    for images, labels in loader:
        images = images.to(device)
        f = model.features(images)
        logits = model.fc(f)
        feats.append(f.cpu().numpy())
        preds.append(logits.argmax(dim=1).cpu().numpy())
        labels_out.append(labels.numpy())
    return np.concatenate(feats), np.concatenate(preds), np.concatenate(labels_out)


@torch.no_grad()
def softmax_margin(model, loader, device) -> np.ndarray:
    margins = []
    for images, _ in loader:
        images = images.to(device)
        probs = F.softmax(model(images), dim=1)
        top2 = probs.topk(2, dim=1).values
        margins.append((top2[:, 0] - top2[:, 1]).cpu().numpy())
    return np.concatenate(margins)


@torch.no_grad()
def updated_model_preds(model, loader, device) -> np.ndarray:
    preds = []
    for images, _ in loader:
        images = images.to(device)
        preds.append(model(images).argmax(dim=1).cpu().numpy())
    return np.concatenate(preds)


def class_centroids(embeddings: np.ndarray, labels: np.ndarray, n_classes: int) -> np.ndarray:
    dim = embeddings.shape[1]
    centroids = np.zeros((n_classes, dim), dtype=np.float32)
    for c in range(n_classes):
        mask = labels == c
        if mask.any():
            centroids[c] = embeddings[mask].mean(axis=0)
    return centroids


def main():
    parser = argparse.ArgumentParser(description="Phase 4: extract artifacts.npz.")
    parser.add_argument("--config", default=None)
    add_quick_arg(parser)
    args = parser.parse_args()

    cfg = load_config(args.config, quick=args.quick)
    if args.outputs_dir:
        cfg["outputs_dir"] = args.outputs_dir
    seed = args.seed if args.seed is not None else cfg["seeds"][0]
    set_seed(seed)
    device = get_device()
    log(f"Device: {device} | seed: {seed} | quick: {args.quick}")

    root = data_root(cfg)
    out_dir = seed_dir(cfg, seed)
    split = build_or_load_split(cfg, root, seed, out_dir)
    label_map = {int(k): v for k, v in split["label_map"].items()}

    old_model = build_model(num_classes=90)
    old_ckpt = torch.load(out_dir / "base_model.pt", map_location="cpu", weights_only=False)
    old_model.load_state_dict(old_ckpt["model_state_dict"])
    old_model = old_model.to(device).eval()

    new_model = build_model(num_classes=90)
    new_model.load_state_dict(old_ckpt["model_state_dict"])
    new_model = expand_head(new_model, old_classes=90, new_total=100)
    new_ckpt = torch.load(out_dir / "updated_model.pt", map_location="cpu", weights_only=False)
    new_model.load_state_dict(new_ckpt["model_state_dict"])
    new_model = new_model.to(device).eval()

    clip_model, clip_preprocess = load_clip(cfg, device)

    idx = eval_indices(cfg, root, split, seed)

    def resnet_loader(group):
        raw, indices = idx[group]
        return make_eval_loader(cfg, raw, indices, label_map, eval_transform())

    def clip_loader(group):
        raw, indices = idx[group]
        return make_eval_loader(cfg, raw, indices, label_map, clip_preprocess)

    # ── Old-class test samples ──────────────────────────────────────────
    log("Old-class test: ResNet features + predictions...")
    feat_old, pred_old, y_true = extract_resnet(old_model, resnet_loader("old_test"), device)
    margin_old = softmax_margin(old_model, resnet_loader("old_test"), device)
    pred_new = updated_model_preds(new_model, resnet_loader("old_test"), device)
    log("Old-class test: CLIP embeddings...")
    clip_emb = extract_clip(clip_model, clip_loader("old_test"), device)

    # ── New-class train images ──────────────────────────────────────────
    log("New-class train: ResNet features (old model) + CLIP embeddings...")
    feat_old_newtrain, _, y_newtrain = extract_resnet(old_model, resnet_loader("new_train"), device)
    clip_emb_newtrain = extract_clip(clip_model, clip_loader("new_train"), device)

    # ── Old-class train images → centroids only ─────────────────────────
    log("Old-class train: computing class centroids (CLIP + old-feature space)...")
    feat_old_train, _, y_oldtrain = extract_resnet(old_model, resnet_loader("old_train"), device)
    clip_emb_oldtrain = extract_clip(clip_model, clip_loader("old_train"), device)
    old_centroids_feat = class_centroids(feat_old_train, y_oldtrain, n_classes=90)
    old_centroids_clip = class_centroids(clip_emb_oldtrain, y_oldtrain, n_classes=90)

    # ── Sanity checks (Phase 4 acceptance criteria) ──────────────────────
    assert not np.isnan(feat_old).any() and not np.isnan(clip_emb).any()
    assert not np.isnan(feat_old_newtrain).any() and not np.isnan(clip_emb_newtrain).any()
    clip_norms = np.linalg.norm(clip_emb, axis=1)
    assert np.allclose(clip_norms, 1.0, atol=1e-3), f"CLIP embeddings not unit-norm: {clip_norms[:5]}"
    log(f"Shapes: feat_old {feat_old.shape}, clip_emb {clip_emb.shape}, "
        f"feat_old_newtrain {feat_old_newtrain.shape}, clip_emb_newtrain {clip_emb_newtrain.shape}, "
        f"old_centroids_feat {old_centroids_feat.shape}, old_centroids_clip {old_centroids_clip.shape}")

    out_path = out_dir / "artifacts.npz"
    np.savez(
        out_path,
        y_true=y_true, pred_old=pred_old, pred_new=pred_new,
        softmax_margin_old=margin_old, feat_old=feat_old, clip_emb=clip_emb,
        clip_emb_newtrain=clip_emb_newtrain, feat_old_newtrain=feat_old_newtrain,
        y_newtrain=y_newtrain,
        old_class_centroids_feat=old_centroids_feat, old_class_centroids_clip=old_centroids_clip,
    )
    log(f"Saved {out_path}")


if __name__ == "__main__":
    main()
