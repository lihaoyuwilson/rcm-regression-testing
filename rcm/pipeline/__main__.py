"""Run the project's experiments from one config.

  python -m rcm.pipeline plan          # list every run and whether it is finished
  python -m rcm.pipeline data          # download NVD once, freeze the split
  python -m rcm.pipeline v0            # original 25-class model
  python -m rcm.pipeline scores        # frozen pre-update scores (RCM, Extended RCM, Softmax margin)
  python -m rcm.pipeline updates       # every update run in configs/experiments.json
  python -m rcm.pipeline evaluate      # every method x metric for every finished run
  python -m rcm.pipeline rq1|rq2|rq3|robustness
  python -m rcm.pipeline cifar100      # generalization experiment (separate model and data)
  python -m rcm.pipeline report        # results/pipeline/SUMMARY.md
  python -m rcm.pipeline all           # data .. report (without cifar100)

Every stage skips finished work. --config selects another config file.
"""
from __future__ import annotations

import argparse

from . import config, evaluate, robustness, rq1, rq2, rq3, report, train

ANALYSES = {"rq1", "rq2", "rq3", "robustness"}
ALL = ["data", "v0", "scores", "updates", "evaluate", "rq1", "rq2", "rq3", "robustness", "report"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="+", choices=["plan", *ALL, "cifar100", "all"])
    parser.add_argument("--config", default=str(config.DEFAULT_CONFIG))
    parser.add_argument("--no-supplementary", action="store_true",
                        help="rq1: skip the budget, ablation, mechanism and diagnosis analyses")
    args = parser.parse_args(argv)
    cfg = config.load(args.config)
    stages = [s for stage in args.stages for s in (ALL if stage == "all" else [stage])]
    results = None
    for stage in stages:
        print(f"\n=== {stage}", flush=True)
        if stage == "plan":
            train.updates(cfg, dry_run=True)
        elif stage == "data":
            train.data(cfg)
        elif stage == "v0":
            train.v0(cfg)
        elif stage == "scores":
            train.scores(cfg)
        elif stage == "updates":
            train.updates(cfg)
        elif stage == "evaluate" or stage in ANALYSES:
            if results is None:
                results = evaluate.evaluate_all(cfg)
            if stage == "rq1":
                rq1.run(cfg, results, supplementary=not args.no_supplementary)
            elif stage == "rq2":
                rq2.run(cfg, results)
            elif stage == "rq3":
                rq3.run(cfg, results)
            elif stage == "robustness":
                robustness.run(cfg, results)
        elif stage == "cifar100":
            from . import cifar100
            cifar100.run(cfg)
        elif stage == "report":
            report.run(cfg)


if __name__ == "__main__":
    main()
