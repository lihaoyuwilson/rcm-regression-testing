"""Download public NVD feeds or prepare deterministic train/val/test CVE splits.

Examples:
  python -m scripts.prepare_data --stage download --years 2022 2023 2024 2025
  python -m scripts.prepare_data --stage prepare --input data/raw/cve.csv
"""
from __future__ import annotations
import argparse
import sys

STAGES = {
    "download": "rcm.workflows.download_nvd",
    "prepare": "rcm.workflows.prepare_cve",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", required=True, choices=STAGES)
    args, remaining = p.parse_known_args()
    from importlib import import_module
    previous = sys.argv
    try:
        sys.argv = [previous[0], *remaining]
        import_module(STAGES[args.stage]).main()
    finally:
        sys.argv = previous


if __name__ == "__main__":
    main()
