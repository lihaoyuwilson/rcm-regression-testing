"""Run optional, independent analyses of saved regression outcomes.

Examples:
  python -m scripts.analyze --experiment budget
  python -m scripts.analyze --experiment ablation
  python -m scripts.analyze --experiment diagnosis
  python -m scripts.analyze --experiment mechanism
  python -m scripts.analyze --experiment seeds
  python -m scripts.analyze --experiment replay
  python -m scripts.analyze --experiment incoming
  python -m scripts.analyze --experiment strategy
  python -m scripts.analyze --experiment hybrids
"""
from __future__ import annotations
import argparse
import sys

EXPERIMENTS = {
    "budget": "rcm.workflows.analyze_regressions",
    "ablation": "rcm.workflows.experiment2_ablation",
    "diagnosis": "rcm.workflows.experiment3_diagnosis",
    "mechanism": "rcm.workflows.experiment4_mechanism",
    "seeds": "rcm.workflows.compare_update_seeds",
    "replay": "rcm.workflows.compare_replay",
    "incoming": "rcm.workflows.compare_incoming",
    "strategy": "rcm.workflows.compare_strategy",
    "hybrids": "rcm.workflows.compare_hybrids",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    args, remaining = p.parse_known_args()
    from importlib import import_module
    previous = sys.argv
    try:
        sys.argv = [previous[0], *remaining]
        import_module(EXPERIMENTS[args.experiment]).main()
    finally:
        sys.argv = previous


if __name__ == "__main__":
    main()
