import pytest

from rcm.update_data import select_old_replay, validate_label_ranges, per_class_recall


def test_replay_exact_and_deterministic():
    rows = [{"cve_id": str(i), "label": i % 5} for i in range(100)]
    a = select_old_replay(rows, 0.05, 42)
    b = select_old_replay(rows, 0.05, 42)
    assert len(a) == 5
    assert [r["cve_id"] for r in a] == [r["cve_id"] for r in b]
    assert len(set(r["cve_id"] for r in a)) == 5


def test_label_ranges():
    validate_label_ranges([{"label": 0}, {"label": 1}], [{"label": 2}], 2, 3)
    with pytest.raises(ValueError, match="Old data"):
        validate_label_ranges([{"label": 2}], [{"label": 2}], 2, 3)
    with pytest.raises(ValueError, match="Incoming data"):
        validate_label_ranges([{"label": 1}], [{"label": 1}], 2, 3)


def test_class_recall_empty_class():
    result = per_class_recall([0, 0, 1], [0, 1, 1], [0, 1, 2])
    assert result == {"0": 0.5, "1": 1.0, "2": None}
