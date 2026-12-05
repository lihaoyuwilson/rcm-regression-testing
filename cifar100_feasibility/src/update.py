"""Phase 3: expand the head to 100 classes and update-train on new classes +
replay. Saves updated_model.pt. Optional --track_epochs for RQ2 (Phase 5.5):
per-epoch logit margins on old-class test samples."""

from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn

from data import build_or_load_split, eval_loaders, full_test_loader, update_loaders
from models import build_model, expand_head
from utils import (add_quick_arg, data_root, evaluate_grouped_accuracy, get_device,
                    load_config, log, save_json, seed_dir, set_seed)


def train_one_epoch(model, loader, optimizer, device) -> float:
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss, n = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        n += labels.size(0)
    return total_loss / n if n else 0.0


@torch.no_grad()
def logit_margins(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every sample: logit[true] - max(logit[other]), the predicted label,
    and the true label. Order follows the loader (shuffle=False)."""
    model.eval()
    margins, preds, labels_out = [], [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        true_logit = logits.gather(1, labels.unsqueeze(1)).squeeze(1)
        masked = logits.clone()
        masked.scatter_(1, labels.unsqueeze(1), float("-inf"))
        other_max = masked.max(dim=1).values
        margins.append((true_logit - other_max).cpu().numpy())
        preds.append(logits.argmax(dim=1).cpu().numpy())
        labels_out.append(labels.cpu().numpy())
    return np.concatenate(margins), np.concatenate(preds), np.concatenate(labels_out)


def main():
    parser = argparse.ArgumentParser(description="Phase 3: update training on new classes + replay.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--track_epochs", action="store_true",
                         help="RQ2: save per-epoch logit margins on old-class test samples.")
    add_quick_arg(parser)
    args = parser.parse_args()

    cfg = load_config(args.config, quick=args.quick)
    if args.outputs_dir:
        cfg["outputs_dir"] = args.outputs_dir
    seed = args.seed if args.seed is not None else cfg["seeds"][0]
    set_seed(seed)
    device = get_device()
    log(f"Device: {device} | seed: {seed} | quick: {args.quick} | track_epochs: {args.track_epochs}")

    root = data_root(cfg)
    out_dir = seed_dir(cfg, seed)
    split = build_or_load_split(cfg, root, seed, out_dir)

    base_ckpt_path = out_dir / "base_model.pt"
    if not base_ckpt_path.exists():
        raise FileNotFoundError(f"{base_ckpt_path} not found — run train_base.py first.")
    base_ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)

    model = build_model(num_classes=90)
    model.load_state_dict(base_ckpt["model_state_dict"])
    model = expand_head(model, old_classes=90, new_total=100).to(device)

    update_train_loader = update_loaders(cfg, root, split, seed)
    test_loader = full_test_loader(cfg, root, split, seed)
    log(f"Update train: {len(update_train_loader.dataset)} images "
        f"(new classes + replay) | Full test: {len(test_loader.dataset)} images")

    tcfg = cfg["update_train"]
    optimizer = torch.optim.SGD(model.parameters(), lr=tcfg["lr"], momentum=tcfg["momentum"],
                                weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"])

    track_margins, track_preds = [], []
    old_test_loader = eval_loaders(cfg, root, split, seed)["old_test"] if args.track_epochs else None
    old_test_labels_ref = None

    if args.track_epochs:
        # Row 0 = pre-update baseline (expanded head, before any update-training
        # step) so analyze.py can measure margin erosion relative to this.
        margins0, preds0, old_test_labels_ref = logit_margins(model, old_test_loader, device)
        track_margins.append(margins0)
        track_preds.append(preds0)

    for epoch in range(1, tcfg["epochs"] + 1):
        train_loss = train_one_epoch(model, update_train_loader, optimizer, device)
        acc = evaluate_grouped_accuracy(model, test_loader, device, boundary=90)
        scheduler.step()
        log(f"epoch {epoch}/{tcfg['epochs']} | train_loss {train_loss:.4f} | "
            f"old_acc {acc['old_acc']:.4f} | new_acc {acc['new_acc']:.4f}")

        if args.track_epochs:
            margins, preds, labels = logit_margins(model, old_test_loader, device)
            if old_test_labels_ref is None:
                old_test_labels_ref = labels
            track_margins.append(margins)
            track_preds.append(preds)

    ckpt_path = out_dir / "updated_model.pt"
    torch.save({"model_state_dict": model.state_dict(), "num_classes": 100, "seed": seed}, ckpt_path)
    log(f"Saved {ckpt_path}")
    log(f"Final: old_acc {acc['old_acc']:.4f} | new_acc {acc['new_acc']:.4f}")

    # artifacts.npz (Phase 4) only covers old-class test samples, so it can
    # never carry a new-class accuracy — persist it here for analyze.py.
    save_json({"old_acc": acc["old_acc"], "new_acc": acc["new_acc"], "overall_acc": acc["overall_acc"]},
             out_dir / "update_metrics.json")

    if args.track_epochs:
        # margins/preds row 0 = pre-update baseline, rows 1..epochs = after each
        # update epoch. Shape [epochs+1, n_samples].
        np.savez(out_dir / "epoch_track.npz",
                 margins=np.stack(track_margins),
                 preds=np.stack(track_preds),
                 labels=old_test_labels_ref)
        log(f"Saved {out_dir / 'epoch_track.npz'}")


if __name__ == "__main__":
    main()
