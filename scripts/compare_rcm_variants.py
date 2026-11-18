"""Compare eight frozen rankings using saved experiment artifacts only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from rcm.diagnostics.variant_pipeline import DEFAULT_BUDGETS, VariantConfig, analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", required=True)
    parser.add_argument("--incoming-count", type=int, default=22)
    parser.add_argument("--update-seeds", nargs="+", type=int, default=[43, 44, 45])
    parser.add_argument("--report-budgets-pct", nargs="+", type=int, default=DEFAULT_BUDGETS)
    parser.add_argument("--run-overrides", type=Path, help='JSON mapping "strategy:seed" to exact run directory basename')
    parser.add_argument("--allow-synthetic-fixture", action="store_true", help="Accept only the repository's synthetic fixture")
    args = parser.parse_args()
    try:
        overrides = json.loads(args.run_overrides.read_text(encoding="utf-8")) if args.run_overrides else {}
        analyze(VariantConfig(args.experiment_root, incoming_count=args.incoming_count, update_seeds=args.update_seeds,
                              report_budgets_pct=args.report_budgets_pct, run_overrides=overrides,
                              allow_synthetic_fixture=args.allow_synthetic_fixture))
    except (ValueError, OSError, KeyError) as exc:
        print(f"Analysis incomplete: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
