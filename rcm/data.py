"""Deterministic, auditable preparation of a single-label CVE-to-CWE dataset.

Input CSV columns: cve_id, description, cwe_id. The caller is responsible
for obtaining and licensing the source data. No live data is downloaded here.
"""
from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

REQUIRED = ("cve_id", "description", "cwe_id")


def prepare_cve_splits(source: str | Path, output_dir: str | Path, *,
                       old_count: int = 25, new_count: int = 22,
                       train_fraction: float = 0.7, val_fraction: float = 0.15,
                       seed: int = 42, min_per_class: int = 3) -> dict:
    """Filter single-label records, choose frequent classes and split per class.

    This is a *random stratified* split, not a temporal generalization test.
    Do not use it for historical/deployment-time claims. No model is trained.
    All operations are deterministic for identical input and parameters.
    """
    source = Path(source)
    output_dir = Path(output_dir)
    if old_count < 1 or new_count < 1 or min_per_class < 3:
        raise ValueError("Require >=1 old/new classes and >=3 samples per class")
    if not (0 < train_fraction < 1 and 0 < val_fraction < 1 and train_fraction + val_fraction < 1):
        raise ValueError("Invalid train/validation fractions")
    with source.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not set(REQUIRED).issubset(reader.fieldnames or []):
            raise ValueError(f"Input CSV requires columns: {REQUIRED}")
        raw = list(reader)
    clean = {}
    exclusions = Counter()
    for row in raw:
        cve = (row["cve_id"] or "").strip().upper()
        desc = (row["description"] or "").strip()
        label = (row["cwe_id"] or "").strip().upper()
        if not cve or not desc or not label:
            exclusions["missing_fields"] += 1
            continue
        if not label.startswith("CWE-") or not label[4:].isdigit():
            exclusions["not_single_numeric_cwe"] += 1
            continue
        if cve in clean:
            # Conservatively discard conflicting or duplicated CVE records.
            clean[cve] = None
            exclusions["duplicate_cve"] += 1
        else:
            clean[cve] = {"cve_id": cve, "description": desc, "cwe_id": label}
    records = [r for r in clean.values() if r is not None]
    counts = Counter(r["cwe_id"] for r in records)
    eligible = [c for c, count in counts.items() if count >= min_per_class]
    eligible.sort(key=lambda c: (-counts[c], int(c[4:])))
    chosen = eligible[:old_count + new_count]
    if len(chosen) < old_count + new_count:
        raise ValueError(f"Only {len(chosen)} eligible CWEs, need {old_count+new_count}")
    label_map = {c: i for i, c in enumerate(chosen)}
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in records:
        if row["cwe_id"] in label_map:
            groups[row["cwe_id"]].append(row)
    split_rows = {"train": [], "val": [], "test": []}
    for cwe in chosen:
        rows = sorted(groups[cwe], key=lambda r: r["cve_id"])
        rng.shuffle(rows)
        n = len(rows)
        n_val = max(1, round(n * val_fraction))
        n_test = max(1, round(n * (1 - train_fraction - val_fraction)))
        if n_val + n_test >= n:
            n_val, n_test = 1, 1
        n_train = n - n_val - n_test
        for split, segment in (
            ("train", rows[:n_train]),
            ("val", rows[n_train:n_train+n_val]),
            ("test", rows[n_train+n_val:]),
        ):
            split_rows[split].extend({**r, "label": label_map[cwe],
                                      "phase": "old" if label_map[cwe] < old_count else "new"}
                                     for r in segment)
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = ["cve_id", "description", "cwe_id", "label", "phase"]
    for name, rows in split_rows.items():
        rows.sort(key=lambda row: row["cve_id"])
        with (output_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    metadata = {
        "source_file": str(source), "seed": seed,
        "old_class_count": old_count, "incoming_class_count": new_count,
        "old_cwes": chosen[:old_count], "incoming_cwes": chosen[old_count:],
        "label_to_id": label_map,
        "split_counts": {name: len(rows) for name, rows in split_rows.items()},
        "excluded_rows": dict(exclusions), "split_method": "random_stratified_per_class",
        "warning": "Random splits may overestimate real-world temporal performance. Audit CVE descriptions for duplicates or leakage before training.",
    }
    (output_dir / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata
