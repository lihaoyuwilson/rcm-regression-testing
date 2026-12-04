"""Seeding, config loading, paths, and logging shared by every phase script."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Added during integration so the experiment can use Apple-silicon GPUs.
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_config(path: str | Path = None, quick: bool = False) -> dict:
    """Load config.yaml. When quick=True, fold the `quick:` block's overrides
    into base_train/update_train/analysis/data so every script only has to
    read the normal keys."""
    path = Path(path) if path else REPO_ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)

    cfg["quick_mode"] = quick
    if quick:
        q = cfg["quick"]
        cfg["base_train"]["epochs"] = q["base_epochs"]
        cfg["update_train"]["epochs"] = q["update_epochs"]
        cfg["analysis"]["n_bootstrap"] = q["n_bootstrap"]
        cfg["analysis"]["n_random_rankings"] = q["n_random_rankings"]
        cfg["data"]["max_train_per_class"] = q["max_train_per_class"]
        cfg["data"]["max_test_per_class"] = q["max_test_per_class"]
    else:
        cfg["data"]["max_train_per_class"] = None
        cfg["data"]["max_test_per_class"] = None

    return cfg


def data_root(cfg: dict) -> Path:
    root = Path(cfg["data"]["root"])
    if not root.is_absolute():
        root = REPO_ROOT / root
    root.mkdir(parents=True, exist_ok=True)
    return root


def seed_dir(cfg: dict, seed: int) -> Path:
    out = REPO_ROOT / cfg["outputs_dir"] / f"seed_{seed}"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    return out


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)


@torch.no_grad()
def evaluate_accuracy(model, loader, device) -> float:
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total if total else 0.0


@torch.no_grad()
def evaluate_grouped_accuracy(model, loader, device, boundary: int = 90) -> dict:
    """Accuracy overall, and split old-class (label < boundary) vs new-class (>= boundary)."""
    model.eval()
    correct_old = total_old = correct_new = total_new = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        is_old = labels < boundary
        correct_old += (preds[is_old] == labels[is_old]).sum().item()
        total_old += is_old.sum().item()
        correct_new += (preds[~is_old] == labels[~is_old]).sum().item()
        total_new += (~is_old).sum().item()
    total = total_old + total_new
    return {
        "old_acc": correct_old / total_old if total_old else None,
        "new_acc": correct_new / total_new if total_new else None,
        "overall_acc": (correct_old + correct_new) / total if total else None,
    }


def add_quick_arg(parser) -> None:
    parser.add_argument("--quick", action="store_true",
                         help="Few epochs, a data subset, finishes in under 5 minutes.")
    parser.add_argument("--seed", type=int, default=None,
                         help="Override the seed (default: first entry of cfg['seeds']).")
    parser.add_argument("--outputs_dir", default=None,
                         help="Override cfg['outputs_dir'] (keeps ablation runs out of outputs/).")
