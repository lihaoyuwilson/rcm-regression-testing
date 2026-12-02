"""Read saved artifacts only: python -m scripts.visualize_regressions --help."""
from __future__ import annotations

import argparse
import json
from rcm.diagnostics.pipeline import AnalysisConfig, analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", default="/content/drive/MyDrive/rcm-experiments/rcm-all-bf16-b32-v1")
    parser.add_argument("--incoming-count", type=int, default=22)
    parser.add_argument("--update-seeds", nargs="+", type=int, default=[43, 44, 45])
    parser.add_argument("--display-seed", type=int, default=43)
    parser.add_argument("--budget-pct", type=float, default=5)
    parser.add_argument("--projection-seed", type=int, default=42)
    parser.add_argument("--class-focus", help="Optional true CWE to highlight; does not refit or change denominators")
    parser.add_argument("--run-overrides", help='JSON file mapping "strategy:seed" to run directory basename')
    parser.add_argument("--allow-integration", action="store_true", help="Explicitly permit synthetic saved-artifact demos only")
    parser.add_argument("--allow-inference-fallback", action="store_true", help="Record fallback intent only; this artifact-only release never initializes a model")
    args = parser.parse_args()
    overrides = json.loads(open(args.run_overrides, encoding="utf-8").read()) if args.run_overrides else {}
    config = AnalysisConfig(args.experiment_root, args.incoming_count, args.update_seeds, args.display_seed,
                            args.budget_pct, args.projection_seed, overrides, args.class_focus,
                            args.allow_integration, args.allow_inference_fallback)
    result = analyze(config)
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
