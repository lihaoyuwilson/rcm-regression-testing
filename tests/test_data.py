"""Consolidated tests grouped by functionality; original assertions retained."""

# ===== Original test_data.py =====
import csv
import json
from pathlib import Path

import pytest

from rcm.data import prepare_cve_splits


def helper_data_write_source(path: Path, classes=4, n=12):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cve_id", "description", "cwe_id"])
        for c in range(classes):
            for i in range(n):
                w.writerow([f"CVE-2024-{c:02d}{i:03d}", f"Description class {c} sample {i}", f"CWE-{c + 10}"])


def test_test_data_deterministic_and_disjoint(tmp_path):
    source = tmp_path / "source.csv"
    helper_data_write_source(source)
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


def test_test_data_insufficient_classes(tmp_path):
    source = tmp_path / "source.csv"
    helper_data_write_source(source, classes=2)
    with pytest.raises(ValueError, match="eligible CWEs"):
        prepare_cve_splits(source, tmp_path / "out", old_count=2, new_count=1)


def test_test_data_invalid_source(tmp_path):
    src = tmp_path / "bad.csv"
    src.write_text("description,cwe_id\nx,CWE-79\n")
    with pytest.raises(ValueError, match="requires columns"):
        prepare_cve_splits(src, tmp_path / "out", old_count=1, new_count=1)


# ===== Original test_nvd.py =====
import csv
import gzip
import json

from rcm.nvd import convert_feeds, extract_single_cwe


def helper_nvd_case(weaknesses=None, lang="en"):
    return {"cve": {
        "id": "CVE-2024-12345", "vulnStatus": "Analyzed",
        "descriptions": [{"lang": lang, "value": "Example vulnerability"}],
        "weaknesses": weaknesses if weaknesses is not None else [
            {"source": "nvd@nist.gov", "description": [{"lang": "en", "value": "CWE-79"}]}
        ],
    }}


def test_test_nvd_extract_single_cwe():
    assert extract_single_cwe(helper_nvd_case())["cwe_id"] == "CWE-79"
    assert extract_single_cwe(helper_nvd_case(lang="fr")) is None


def test_test_nvd_multiple_distinct_cwes_rejected():
    w = [{"description": [{"lang": "en", "value": "CWE-79"}, {"lang": "en", "value": "CWE-89"}]}]
    assert extract_single_cwe(helper_nvd_case(w)) is None


def test_test_nvd_unknown_weakness_rejected():
    assert extract_single_cwe(helper_nvd_case([{"description": [{"lang": "en", "value": "NVD-CWE-noinfo"}]}])) is None


def test_test_nvd_feed_conversion(tmp_path):
    feed = tmp_path / "nvd.json.gz"
    with gzip.open(feed, "wt", encoding="utf8") as f:
        json.dump({"vulnerabilities": [helper_nvd_case(), helper_nvd_case()]}, f)
    output = tmp_path / "cve.csv"
    report = convert_feeds([feed], output)
    assert report["accepted"] == 1
    assert report["duplicate_id"] == 1
    rows = list(csv.DictReader(output.open(newline="")))
    assert len(rows) == 1
    assert rows[0]["description"] == "Example vulnerability"


# ===== Original test_old_train_data.py =====
import csv

import pytest

from rcm.workflows.train_old_cwe import read_old_samples, take_stratified_subset


def test_test_old_train_data_train_filters_incoming(tmp_path):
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


def test_test_old_train_data_subsample_requires_one_per_class():
    rows = [{"labels": i, "text": str(i), "id": str(i)} for i in range(3)]
    with pytest.raises(ValueError, match="smaller"):
        take_stratified_subset(rows, 2, 42)


# ===== Original test_update_data.py =====
import pytest

from rcm.update_data import select_old_replay, validate_label_ranges, per_class_recall


def test_test_update_data_replay_exact_and_deterministic():
    rows = [{"cve_id": str(i), "label": i % 5} for i in range(100)]
    a = select_old_replay(rows, 0.05, 42)
    b = select_old_replay(rows, 0.05, 42)
    assert len(a) == 5
    assert [r["cve_id"] for r in a] == [r["cve_id"] for r in b]
    assert len(set(r["cve_id"] for r in a)) == 5


def test_test_update_data_label_ranges():
    validate_label_ranges([{"label": 0}, {"label": 1}], [{"label": 2}], 2, 3)
    with pytest.raises(ValueError, match="Old data"):
        validate_label_ranges([{"label": 2}], [{"label": 2}], 2, 3)
    with pytest.raises(ValueError, match="Incoming data"):
        validate_label_ranges([{"label": 1}], [{"label": 1}], 2, 3)


def test_test_update_data_class_recall_empty_class():
    result = per_class_recall([0, 0, 1], [0, 1, 1], [0, 1, 2])
    assert result == {"0": 0.5, "1": 1.0, "2": None}
