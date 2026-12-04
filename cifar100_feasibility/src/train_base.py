"""Phase 2: train ResNet-18 on the 90 old CIFAR-100 classes. Saves base_model.pt."""

from __future__ import annotations

import argparse

import torch
import torch.nn as nn

from data import base_loaders, build_or_load_split
from models import build_model
from utils import (add_quick_arg, data_root, evaluate_accuracy, get_device,
                    load_config, log, seed_dir, set_seed)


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


def main():
    parser = argparse.ArgumentParser(description="Phase 2: base training on 90 old classes.")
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

    train_loader, test_loader = base_loaders(cfg, root, split, seed)
    log(f"Base train: {len(train_loader.dataset)} images | Base test: {len(test_loader.dataset)} images")

    model = build_model(num_classes=90).to(device)
    tcfg = cfg["base_train"]
    optimizer = torch.optim.SGD(model.parameters(), lr=tcfg["lr"], momentum=tcfg["momentum"],
                                weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"])

    for epoch in range(1, tcfg["epochs"] + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        test_acc = evaluate_accuracy(model, test_loader, device)
        scheduler.step()
        log(f"epoch {epoch}/{tcfg['epochs']} | train_loss {train_loss:.4f} | test_acc {test_acc:.4f}")

    ckpt_path = out_dir / "base_model.pt"
    torch.save({"model_state_dict": model.state_dict(), "num_classes": 90, "seed": seed}, ckpt_path)
    log(f"Saved {ckpt_path}")
    log(f"Final base test accuracy (90 old classes): {test_acc:.4f}")


if __name__ == "__main__":
    main()
