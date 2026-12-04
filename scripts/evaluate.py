"""Compute frozen pre-update risk scores or compare rankings after update.

Examples:
  python -m scripts.evaluate --stage preupdate
  python -m scripts.evaluate --stage ranking
  python -m scripts.evaluate --stage old-margin
"""
from __future__ import annotations
import argparse
import sys

STAGES = {
    "preupdate": "rcm.workflows.score_preupdate",
    "ranking": "rcm.workflows.evaluate_rq1",
    "old-margin": "rcm.workflows.score_old_margin",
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
