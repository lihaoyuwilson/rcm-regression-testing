import csv
import json
from pathlib import Path

import pytest

from rcm.data import prepare_cve_splits


def write_source(path: Path, classes=4, n=12):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cve_id", "description", "cwe_id"])
        for c in range(classes):
            for i in range(n):
                w.writerow([f"CVE-2024-{c:02d}{i:03d}", f"Description class {c} sample {i}", f"CWE-{c + 10}"])


def test_deterministic_and_disjoint(tmp_path):
    source = tmp_path / "source.csv"
    write_source(source)
    a = prepare_cve_splits(source, tmp_path / "a", old_count=2, new_count=2, seed=7)
    b = prepare_cve_splits(source, tmp_path / "b", old_count=2, new_count=2, seed=7)
    assert a["split_counts"] == b["split_counts"]
    ids = []
    for split in ("train", "val", "test"):
        content_a = (tmp_path / "a" / f"{split}.csv").read_text()
        content_b = (tmp_path / "b" / f"{split}.csv").read_text()
        assert content_a == content_b
        ids.extend(row["cve_id"] for row in csv.DictReader(content_a.splitlines()))
    assert len(ids) == len(set(ids)) == 48
    assert json.loads((tmp_path / "a" / "manifest.json").read_text())["old_class_count"] == 2


def test_insufficient_classes(tmp_path):
    source = tmp_path / "source.csv"
    write_source(source, classes=2)
    with pytest.raises(ValueError, match="eligible CWEs"):
        prepare_cve_splits(source, tmp_path / "out", old_count=2, new_count=1)


def test_invalid_source(tmp_path):
    src = tmp_path / "bad.csv"
    src.write_text("description,cwe_id\nx,CWE-79\n")
    with pytest.raises(ValueError, match="requires columns"):
        prepare_cve_splits(src, tmp_path / "out", old_count=1, new_count=1)
