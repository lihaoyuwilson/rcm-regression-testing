"""Train the old classifier or perform a class-incremental update.

Examples:
  python -m scripts.train --stage old --seed 42
  python -m scripts.train --stage update --seed 42 --replay-fraction 0.05
"""
from __future__ import annotations
import argparse
import sys

STAGES = {
    "old": "rcm.workflows.train_old_cwe",
    "update": "rcm.workflows.update_cwe",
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
