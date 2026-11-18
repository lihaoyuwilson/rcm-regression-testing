"""Derive active-class cohorts without re-splitting any prepared records."""
from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

from rcm.update_data import read_phase, select_old_replay
from .artifacts import digest, file_hash, read_json, write_json


def load_prepared(directory):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    old = manifest["old_cwes"]
    new = manifest["incoming_cwes"]
    if len(old) != manifest["old_class_count"] or len(new) != manifest["incoming_class_count"]:
        raise ValueError("Manifest class counts do not match CWE lists")
    if len(set(old + new)) != len(old + new):
        raise ValueError("Duplicate CWEs in manifest")
    all_ids = [int(manifest["label_to_id"][c]) for c in old + new]
    if len(set(all_ids)) != len(all_ids) or any(i < len(old) for i in all_ids[len(old):]):
        raise ValueError("Incoming original IDs must be unique and outside the old range")
    if [int(manifest["label_to_id"][c]) for c in old] != list(range(len(old))):
        raise ValueError("Old IDs must be contiguous and agree with manifest order")
    splits = {s: {phase: read_phase(directory / f"{s}.csv", phase) for phase in ("old", "new")}
              for s in ("train", "val", "test")}
    seen = set()
    expected = {"old": set(old), "new": set(new)}
    for split, phases in splits.items():
        for phase, rows in phases.items():
            if {r["cwe_id"] for r in rows} != expected[phase]:
                raise ValueError(f"Missing or unexpected classes in {split}/{phase}")
            for row in rows:
                if row["cve_id"] in seen:
                    raise ValueError("Duplicate sample ID or train/validation/test overlap")
                seen.add(row["cve_id"])
                if row["label"] != int(manifest["label_to_id"][row["cwe_id"]]):
                    raise ValueError("Prepared row label differs from manifest")
    fingerprints = {name: file_hash(directory / name) for name in
                    ("manifest.json", "train.csv", "val.csv", "test.csv")}
    return manifest, splits, fingerprints


def incoming_order(manifest, subset_seed=None):
    order = list(manifest["incoming_cwes"])
    if subset_seed is not None:
        random.Random(subset_seed).shuffle(order)
    return order


def active_subset(manifest, splits, count, *, subset_seed=None, train_budget=None, sample_seed=42):
    order = incoming_order(manifest, subset_seed)
    if not 1 <= count <= len(order):
        raise ValueError("Incoming count exceeds available pool")
    active = manifest["old_cwes"] + order[:count]
    mapping = {c: i for i, c in enumerate(active)}
    forward = {str(manifest["label_to_id"][c]): i for c, i in mapping.items()}
    backward = {str(i): int(manifest["label_to_id"][c]) for c, i in mapping.items()}
    derived = {}
    for split, phases in splits.items():
        derived[split] = {}
        for phase, rows in phases.items():
            derived[split][phase] = [dict(r, original_label=r["label"], label=mapping[r["cwe_id"]])
                                     for r in rows if r["cwe_id"] in mapping]
    if train_budget is not None:
        if train_budget < count:
            raise ValueError("Incoming budget must include at least one training sample per active class")
        rng = random.Random(sample_seed)
        chosen = set()
        for i, cwe in enumerate(order[:count]):
            rows = sorted((r for r in derived["train"]["new"] if r["cwe_id"] == cwe), key=lambda r: r["cve_id"])
            n = train_budget // count + int(i < train_budget % count)
            if n > len(rows):
                raise ValueError(f"Fixed budget needs {n} training samples for {cwe}; only {len(rows)} available")
            chosen.update(r["cve_id"] for r in rng.sample(rows, n))
        derived["train"]["new"] = [r for r in derived["train"]["new"] if r["cve_id"] in chosen]
    metadata = dict(incoming_cwes=order[:count], old_cwes=manifest["old_cwes"],
                    cwe_to_active_id=mapping, active_id_to_cwe={str(i): c for c, i in mapping.items()},
                    original_to_active=forward, active_to_original=backward,
                    incoming_train_ids=[r["cve_id"] for r in derived["train"]["new"]],
                    split_counts={s: {p: len(rs) for p, rs in phases.items()} for s, phases in derived.items()},
                    class_frequencies={s: dict(Counter(r["cwe_id"] for rows in phases.values() for r in rows))
                                       for s, phases in derived.items()},
                    control="fixed_incoming_budget" if train_budget else "natural_distribution")
    return derived, metadata


def fixed_replay(old_train, path, *, fraction, seed):
    """Persist one global random replay buffer, independent of update/subset seeds."""
    path = Path(path)
    identity = digest({"rows": old_train, "fraction": fraction, "seed": seed, "selection": "global_random"})
    if path.exists():
        saved = read_json(path)
        if saved["identity"] != identity:
            raise ValueError("Incompatible replay buffer")
        by_id = {r["cve_id"]: r for r in old_train}
        rows = [by_id[i] for i in saved["sample_ids"]]
        expected = select_old_replay(old_train, fraction, seed)
        if rows != expected:
            raise ValueError("Replay sample IDs are corrupt")
        return rows
    rows = select_old_replay(old_train, fraction, seed)
    labels = sorted({r["cwe_id"] for r in old_train})
    counts = Counter(r["cwe_id"] for r in rows)
    write_json(path, dict(identity=identity, seed=seed, fraction=fraction, selection="global_random",
                         sample_ids=[r["cve_id"] for r in rows],
                         class_coverage={c: counts[c] for c in labels},
                         old_class_frequencies=dict(Counter(r["cwe_id"] for r in old_train))))
    return rows
