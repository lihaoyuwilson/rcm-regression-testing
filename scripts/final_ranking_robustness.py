"""Evaluate the fixed 18-run ranking design from saved artifacts."""
from __future__ import annotations

import argparse
import json
import sys

from rcm.diagnostics.final_ranking import DEFAULT_ROOT, FinalRankingConfig, analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--experiment-root", help=f"Saved experiment root (default: {DEFAULT_ROOT})")
    source.add_argument("--settings", help="JSON settings filename, or - for stdin")
    parser.add_argument("--allow-synthetic-fixture", action="store_true", help="Use only with the synthetic demonstration")
    args = parser.parse_args()
    try:
        if args.settings == "-":
            settings = json.load(sys.stdin)
        elif args.settings:
            with open(args.settings, encoding="utf-8") as stream:
                settings = json.load(stream)
        else:
            settings = {"experiment_root": args.experiment_root or DEFAULT_ROOT}
        if args.allow_synthetic_fixture:
            settings["allow_synthetic_fixture"] = True
        analyze(FinalRankingConfig(**settings))
    except (KeyError, OSError, TypeError, ValueError) as exc:
        print(f"Analysis incomplete ({getattr(exc, 'kind', 'validation')}): {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
