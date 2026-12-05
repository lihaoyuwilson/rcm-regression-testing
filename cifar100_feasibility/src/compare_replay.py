"""Ablation: compare the random-replay baseline against risk-guided replay
variants for a single seed. Reads each variant's results.json, writes
ablation_replay_summary.md at the repo root."""

from __future__ import annotations

import argparse

from utils import REPO_ROOT, load_json, log

VARIANTS = [
    ("random (baseline)", "outputs"),
    ("feat_relmargin", "outputs_replay_featrelmargin"),
    ("margin_risk", "outputs_replay_marginrisk"),
    ("feat_relmargin + floor0.025", "outputs_replay_featrelmargin_floor"),
    ("feat_relmargin + floor0.04", "outputs_replay_featrelmargin_floor04"),
    ("random 10%", "outputs_replay_random10pct"),
    ("5% random + 5% feat_relmargin top-up", "outputs_replay_halfhalf10pct"),
]


def main():
    parser = argparse.ArgumentParser(description="Compare replay-selection variants.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = []
    for label, outputs_dir in VARIANTS:
        path = REPO_ROOT / outputs_dir / f"seed_{args.seed}" / "results.json"
        if not path.exists():
            log(f"Skipping {label!r}: {path} not found.")
            continue
        r = load_json(path)
        rows.append((label, r))

    lines = [
        "# Replay-selection ablation (seed {})\n".format(args.seed),
        "| Variant | NFR | old_acc_after | new_acc | AUROC[margin_risk] | AUROC[feat_relmargin] | random_auroc_ok | nfr_ok |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, r in rows:
        auroc = r["auroc_ap"]
        acc = r["phase5_acceptance"]
        lines.append(
            f"| {label} | {r['negative_flip_rate']:.3f} | {r['old_acc_after']:.3f} | "
            f"{r['new_acc']:.3f} | {auroc['margin_risk']['auroc']:.3f} | "
            f"{auroc['feat_relmargin']['auroc']:.3f} | {acc['random_auroc_ok']} | {acc['nfr_ok']} |"
        )

    out_path = REPO_ROOT / "ablation_replay_summary.md"
    out_path.write_text("\n".join(lines) + "\n")
    log(f"Saved {out_path}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
