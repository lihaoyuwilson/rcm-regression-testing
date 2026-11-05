"""Prepare local CSV into deterministic CVE-to-CWE training/validation/test data."""
import argparse
import json
from rcm.data import prepare_cve_splits


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="CSV with cve_id,description,cwe_id")
    p.add_argument("--output", default="data/processed/cve_25_22")
    p.add_argument("--old-classes", type=int, default=25)
    p.add_argument("--new-classes", type=int, default=22)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-per-class", type=int, default=3)
    a = p.parse_args()
    meta = prepare_cve_splits(a.input, a.output, old_count=a.old_classes,
                              new_count=a.new_classes, seed=a.seed,
                              min_per_class=a.min_per_class)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
