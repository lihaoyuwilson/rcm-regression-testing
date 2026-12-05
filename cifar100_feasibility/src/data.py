"""CIFAR-100 loading, coarse labels, class split, replay sampling, loaders.

Phase 1 of plan.md. The 90/10 old/new split is deterministic (depends only on
`heldout_strategy`, not on seed); the replay buffer sample is seeded per run.
Both are cached in outputs/seed_{s}/split.json so later phases never redo this.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR100

from utils import log, save_json, load_json

CIFAR100_MEAN = (0.5071, 0.4865, 0.4409)
CIFAR100_STD = (0.2673, 0.2564, 0.2762)


# ── Raw CIFAR-100 access (for coarse labels torchvision doesn't expose) ──────

def _raw_pickle(root: Path, train: bool) -> dict:
    name = "train" if train else "test"
    with open(root / "cifar-100-python" / name, "rb") as f:
        return pickle.load(f, encoding="latin1")


def _meta(root: Path) -> dict:
    with open(root / "cifar-100-python" / "meta", "rb") as f:
        return pickle.load(f, encoding="latin1")


def get_raw(root: Path, train: bool) -> CIFAR100:
    """torchvision CIFAR100 with no transform; downloads on first call."""
    return CIFAR100(root=str(root), train=train, download=True, transform=None)


def fine_to_coarse_map(root: Path) -> dict:
    raw = _raw_pickle(root, train=True)
    mapping = {}
    for f, c in zip(raw["fine_labels"], raw["coarse_labels"]):
        mapping.setdefault(int(f), int(c))
    assert len(mapping) == 100
    return mapping


# ── Class split (Phase 1) ────────────────────────────────────────────────────

def _build_class_split(cfg: dict, root: Path) -> dict:
    meta = _meta(root)
    fine_names = meta["fine_label_names"]
    coarse_names = meta["coarse_label_names"]
    fine2coarse = fine_to_coarse_map(root)

    coarse2fines: dict[int, list[int]] = {}
    for f, c in fine2coarse.items():
        coarse2fines.setdefault(c, []).append(f)
    for c in coarse2fines:
        coarse2fines[c].sort()

    strategy = cfg["split"]["heldout_strategy"]
    heldout_superclasses = cfg["split"]["heldout_superclasses"]
    if strategy != "lowest_fine_per_superclass":
        raise ValueError(f"Unknown heldout_strategy: {strategy!r}")

    new_fine = sorted(min(coarse2fines[c]) for c in heldout_superclasses)
    old_fine = sorted(set(range(100)) - set(new_fine))
    assert len(new_fine) == 10 and len(old_fine) == 90
    for c in heldout_superclasses:
        remaining = [f for f in coarse2fines[c] if f not in new_fine]
        assert len(remaining) == 4, f"superclass {c} should keep 4 old classes, got {len(remaining)}"

    old_to_label = {f: i for i, f in enumerate(old_fine)}
    new_to_label = {f: 90 + i for i, f in enumerate(new_fine)}
    label_map = {**old_to_label, **new_to_label}

    log("Held-out (new) classes:")
    for f in new_fine:
        log(f"  fine={f:3d} coarse={fine2coarse[f]:2d} ({coarse_names[fine2coarse[f]]:<14s}) {fine_names[f]}")

    return {
        "old_fine": old_fine,
        "new_fine": new_fine,
        "old_names": [fine_names[f] for f in old_fine],
        "new_names": [fine_names[f] for f in new_fine],
        "fine_to_coarse": {str(f): c for f, c in fine2coarse.items()},
        "coarse_names": coarse_names,
        "fine_names": fine_names,
        "label_map": {str(f): label_map[f] for f in range(100)},
        "heldout_superclasses": heldout_superclasses,
    }


def _class_indices(targets: list[int], classes: list[int]) -> dict:
    class_set = set(classes)
    by_class: dict[int, list[int]] = {c: [] for c in classes}
    for idx, t in enumerate(targets):
        if t in class_set:
            by_class[t].append(idx)
    return by_class


def _sample_replay(old_train_by_class: dict, replay_ratio: float, seed: int) -> list[int]:
    rng = np.random.RandomState(seed)
    replay = []
    for c in sorted(old_train_by_class):
        pool = old_train_by_class[c]
        n_take = round(replay_ratio * len(pool))
        chosen = rng.choice(pool, size=n_take, replace=False)
        replay.extend(int(i) for i in chosen)
    return sorted(replay)


def build_or_load_split(cfg: dict, root: Path, seed: int, seed_out_dir: Path) -> dict:
    split_path = seed_out_dir / "split.json"
    if split_path.exists():
        log(f"Loading cached split from {split_path}")
        return load_json(split_path)

    log("Building class split and replay buffer...")
    train_raw = get_raw(root, train=True)  # triggers download/extract on first call
    get_raw(root, train=False)
    class_split = _build_class_split(cfg, root)

    old_train_by_class = _class_indices(train_raw.targets, class_split["old_fine"])
    replay_ratio = cfg["replay"]["replay_ratio"]
    replay_indices = _sample_replay(old_train_by_class, replay_ratio, seed)
    log(f"Replay buffer: {len(replay_indices)} images "
        f"(ratio={replay_ratio}, over {len(old_train_by_class)} old classes)")

    split = {**class_split, "replay_indices": replay_indices, "seed": seed}
    save_json(split, split_path)
    return split


# ── Indexed dataset with label remapping ─────────────────────────────────────

class IndexedCIFAR100(Dataset):
    """Wraps a raw (transform=None) CIFAR100 dataset: a fixed index subset,
    remapped labels, and its own transform."""

    def __init__(self, base: CIFAR100, indices: list[int], label_map: dict, transform):
        self.base = base
        self.indices = indices
        self.label_map = label_map
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        img = Image.fromarray(self.base.data[idx])
        fine_label = self.base.targets[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, self.label_map[fine_label]


def _restrict_per_class(targets: list[int], indices: list[int], max_per_class: int | None, seed: int) -> list[int]:
    if max_per_class is None:
        return indices
    rng = np.random.RandomState(seed)
    by_class: dict[int, list[int]] = {}
    for i in indices:
        by_class.setdefault(targets[i], []).append(i)
    kept = []
    for c, idxs in by_class.items():
        idxs = list(idxs)
        rng.shuffle(idxs)
        kept.extend(idxs[:max_per_class])
    return sorted(kept)


# ── Transforms ────────────────────────────────────────────────────────────

def train_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])


def eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])


# ── High-level loader builders ───────────────────────────────────────────────

def _label_map_int(split: dict) -> dict:
    return {int(k): v for k, v in split["label_map"].items()}


def base_loaders(cfg: dict, root: Path, split: dict, seed: int) -> tuple[DataLoader, DataLoader]:
    """Base train (old classes only, augmented) and base test (old classes only, no aug)."""
    label_map = _label_map_int(split)
    old_fine = split["old_fine"]
    bs = cfg["base_train"]["batch_size"]
    nw = cfg["data"]["num_workers"]
    max_train = cfg["data"].get("max_train_per_class")
    max_test = cfg["data"].get("max_test_per_class")

    train_raw = get_raw(root, train=True)
    test_raw = get_raw(root, train=False)

    train_idx = [i for i, t in enumerate(train_raw.targets) if t in old_fine]
    test_idx = [i for i, t in enumerate(test_raw.targets) if t in old_fine]
    train_idx = _restrict_per_class(train_raw.targets, train_idx, max_train, seed)
    test_idx = _restrict_per_class(test_raw.targets, test_idx, max_test, seed)

    train_ds = IndexedCIFAR100(train_raw, train_idx, label_map, train_transform())
    test_ds = IndexedCIFAR100(test_raw, test_idx, label_map, eval_transform())

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw,
                              pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw,
                             pin_memory=True)
    return train_loader, test_loader


def update_loaders(cfg: dict, root: Path, split: dict, seed: int) -> DataLoader:
    """New-class train images + replay buffer of old-class train images, combined, augmented."""
    label_map = _label_map_int(split)
    new_fine = split["new_fine"]
    bs = cfg["update_train"]["batch_size"]
    nw = cfg["data"]["num_workers"]
    max_train = cfg["data"].get("max_train_per_class")

    train_raw = get_raw(root, train=True)

    new_idx = [i for i, t in enumerate(train_raw.targets) if t in new_fine]
    new_idx = _restrict_per_class(train_raw.targets, new_idx, max_train, seed)

    replay_idx = split["replay_indices"]
    if max_train is not None:
        # keep --quick fast: cap replay per class too, same seeded subsampling
        replay_idx = _restrict_per_class(train_raw.targets, replay_idx, max_train, seed)

    combined_idx = sorted(set(new_idx) | set(replay_idx))
    ds = IndexedCIFAR100(train_raw, combined_idx, label_map, train_transform())
    return DataLoader(ds, batch_size=bs, shuffle=True, num_workers=nw,
                      pin_memory=True, drop_last=True)


def full_test_loader(cfg: dict, root: Path, split: dict, seed: int) -> DataLoader:
    """All 100 classes, remapped labels, no augmentation."""
    label_map = _label_map_int(split)
    bs = cfg["base_train"]["batch_size"]
    nw = cfg["data"]["num_workers"]
    max_test = cfg["data"].get("max_test_per_class")

    test_raw = get_raw(root, train=False)
    idx = list(range(len(test_raw.targets)))
    idx = _restrict_per_class(test_raw.targets, idx, max_test, seed)

    ds = IndexedCIFAR100(test_raw, idx, label_map, eval_transform())
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)


def eval_indices(cfg: dict, root: Path, split: dict, seed: int) -> dict:
    """Index lists (+ raw datasets) for Phase 4 extraction, no transform applied:
    - old_test: old-class test images (9,000 at full scale)
    - old_train: full old-class train images (for class centroids)
    - new_train: new-class train images (5,000 at full scale)

    Returned alongside the raw datasets so callers can build loaders with any
    transform (ResNet eval_transform, CLIP preprocess, ...) over the exact same
    sample order — needed to align feat_old/clip_emb arrays sample-for-sample.
    """
    old_fine, new_fine = split["old_fine"], split["new_fine"]
    max_train = cfg["data"].get("max_train_per_class")
    max_test = cfg["data"].get("max_test_per_class")

    train_raw = get_raw(root, train=True)
    test_raw = get_raw(root, train=False)

    old_test_idx = [i for i, t in enumerate(test_raw.targets) if t in old_fine]
    old_test_idx = _restrict_per_class(test_raw.targets, old_test_idx, max_test, seed)

    old_train_idx = [i for i, t in enumerate(train_raw.targets) if t in old_fine]
    old_train_idx = _restrict_per_class(train_raw.targets, old_train_idx, max_train, seed)

    new_train_idx = [i for i, t in enumerate(train_raw.targets) if t in new_fine]
    new_train_idx = _restrict_per_class(train_raw.targets, new_train_idx, max_train, seed)

    return {
        "old_test": (test_raw, old_test_idx),
        "old_train": (train_raw, old_train_idx),
        "new_train": (train_raw, new_train_idx),
    }


def make_eval_loader(cfg: dict, raw, indices: list[int], label_map: dict, transform) -> DataLoader:
    bs = cfg["base_train"]["batch_size"]
    nw = cfg["data"]["num_workers"]
    ds = IndexedCIFAR100(raw, indices, label_map, transform)
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)


def eval_loaders(cfg: dict, root: Path, split: dict, seed: int) -> dict:
    """Convenience wrapper: eval_indices() loaders with the ResNet eval_transform."""
    label_map = _label_map_int(split)
    idx = eval_indices(cfg, root, split, seed)
    return {name: make_eval_loader(cfg, raw, indices, label_map, eval_transform())
            for name, (raw, indices) in idx.items()}
