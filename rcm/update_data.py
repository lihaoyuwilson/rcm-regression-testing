"""Pure-data helpers for a fixed class-incremental CWE update."""
from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path


def read_phase(path: str | Path, phase: str) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = {"cve_id", "description", "label", "phase", "cwe_id"}
        if not fields.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing fields in {path}: {fields}")
        rows = []
        for r in reader:
            if r["phase"] == phase:
                if not r["description"].strip():
                    raise ValueError("Empty description in prepared dataset")
                rows.append({**r, "label": int(r["label"])})
    if not rows:
        raise ValueError(f"No {phase} samples in {path}")
    return rows


def select_old_replay(rows: list[dict], fraction: float, seed: int) -> list[dict]:
    """Uniform random sample of old training examples (not test examples).

    This matches the proposal's default random replay. Only chosen class
    examples are kept; the new-class training set remains complete.
    """
    if not 0 < fraction <= 1:
        raise ValueError("Replay fraction must lie in (0, 1]")
    if not rows:
        raise ValueError("Cannot replay an empty old training set")
    count = max(1, round(fraction * len(rows)))
    return random.Random(seed).sample(rows, count)


def validate_label_ranges(old_rows, new_rows, old_count: int, total_count: int):
    if old_count <= 0 or total_count <= old_count:
        raise ValueError("Expected positive old and incoming class counts")
    if any(not 0 <= r["label"] < old_count for r in old_rows):
        raise ValueError("Old data labels outside original label range")
    if any(not old_count <= r["label"] < total_count for r in new_rows):
        raise ValueError("Incoming data labels outside incoming label range")


def per_class_recall(y_true, y_pred, class_ids):
    """Return class recall; None for class IDs absent in this test subset."""
    from collections import Counter
    totals = Counter(int(y) for y in y_true)
    correct = Counter(int(y) for y, p in zip(y_true, y_pred) if int(y) == int(p))
    return {str(i): (correct[i] / totals[i] if totals[i] else None) for i in class_ids}
