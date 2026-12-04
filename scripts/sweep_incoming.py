"""Score and train updates with randomly sampled incoming CWEs."""

import argparse
import csv
import json
import random
import subprocess
import sys
from collections import Counter
from math import comb
from pathlib import Path

from rcm.workflows.rq3_runs import INCOMING_SIZES, SUBSET_SEED, SWEEP_SEEDS, incoming_update_dir

ROOT = Path(__file__).resolve().parents[1]


def prepare_subset(source, target, old, incoming):
    target.mkdir(parents=True, exist_ok=True)
    labels = {cwe: i for i, cwe in enumerate(old + incoming)}
    for split in ("train", "val", "test"):
        filename = f"{split}.csv"
        with (source / filename).open(newline="", encoding="utf-8") as src, \
                (target / filename).open("w", newline="", encoding="utf-8") as dst:
            reader = csv.DictReader(src)
            writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                if row["cwe_id"] in labels:
                    writer.writerow({**row, "label": labels[row["cwe_id"]]})
    manifest = {
        "old_cwes": old, "incoming_cwes": incoming, "label_to_id": labels,
        "old_class_count": len(old), "incoming_class_count": len(incoming),
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=list(INCOMING_SIZES),
                        help="One candidate per size supplied. Repeat sizes for more candidates.")
    parser.add_argument("--subset-seed", type=int, default=SUBSET_SEED,
                        help="Chooses which CWEs form each subset; the same subsets are used for every update seed.")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SWEEP_SEEDS), help="Update seeds.")
    parser.add_argument("--plan", action="store_true", help="Print selected CWEs and exit.")
    args = parser.parse_args()

    source = ROOT / "data/processed/cve_25_22"
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    old, incoming = manifest["old_cwes"], manifest["incoming_cwes"]
    for size, count in Counter(args.sizes).items():
        if not 1 <= size < len(incoming) or count > comb(len(incoming), size):
            parser.error(f"Cannot generate {count} distinct proper subset(s) of size {size}.")

    for size, count in sorted(Counter(args.sizes).items()):
        rng = random.Random(f"{args.subset_seed}:{size}")
        seen = set()
        for number in range(1, count + 1):
            sampled = frozenset(rng.sample(incoming, size))
            while sampled in seen:
                sampled = frozenset(rng.sample(incoming, size))
            seen.add(sampled)
            selected = [cwe for cwe in incoming if cwe in sampled]
            name = f"incoming_{size}_subsetseed{args.subset_seed}_{number}"
            print(f"{name}: {', '.join(selected)}", flush=True)

            output = ROOT / "outputs" / name
            data = output / "data"
            scores = output / "preupdate"
            for seed in args.seeds:
                update = incoming_update_dir(output, seed)
                if (update / "summary.json").is_file():
                    print(f"  seed {seed}: done", flush=True)
                    continue
                if args.plan:
                    print(f"  seed {seed}: to run", flush=True)
                    continue
                if not (scores / "summary.json").is_file():
                    # Pre-update scores depend only on V0 and the subset, not on the update seed.
                    prepare_subset(source, data, old, selected)
                    subprocess.run(
                        [sys.executable, "-m", "scripts.evaluate", "--stage", "preupdate",
                         "--data-dir", str(data), "--output-dir", str(scores)], cwd=ROOT, check=True,
                    )
                subprocess.run(
                    [sys.executable, "-m", "scripts.train", "--stage", "update",
                     "--seed", str(seed), "--replay-fraction", "0.05", "--data-dir", str(data),
                     "--preupdate-csv", str(scores / "preupdate_scores.csv"),
                     "--output-dir", str(update)], cwd=ROOT, check=True,
                )


if __name__ == "__main__":
    main()
