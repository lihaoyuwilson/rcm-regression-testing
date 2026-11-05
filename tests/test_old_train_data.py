import csv

import pytest

from scripts.train_old_cwe import read_old_samples, take_stratified_subset


def test_train_filters_incoming(tmp_path):
    p = tmp_path / "train.csv"
    with p.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["cve_id", "description", "phase", "label"])
        writer.writeheader()
        for i in range(8):
            writer.writerow({"cve_id": f"CVE-2024-{i}", "description": "test", "phase": "old" if i < 6 else "new", "label": i % 2 if i < 6 else 2})
    rows = read_old_samples(p, 2)
    assert len(rows) == 6
    subset = take_stratified_subset(rows, 2, 42)
    assert set(r["labels"] for r in subset) == {0, 1}


def test_subsample_requires_one_per_class():
    rows = [{"labels": i, "text": str(i), "id": str(i)} for i in range(3)]
    with pytest.raises(ValueError, match="smaller"):
        take_stratified_subset(rows, 2, 42)
