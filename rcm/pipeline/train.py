"""Training stages: data, V0, pre-update scores and every update run.

Each step skips work that has already finished, so stages can be rerun safely.
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from .config import incoming_subset, plan


def _python(module, *args):
    command = [sys.executable, "-m", module, *map(str, args)]
    print("$", " ".join(command[2:]), flush=True)
    subprocess.run(command, check=True)


def _checksums(cfg):
    d = cfg["data"]
    prepared = Path(d["prepared_dir"])
    files = [Path(d["raw_csv"]), *sorted(prepared.glob("*.csv")), prepared / "manifest.json"]
    return "".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f}\n" for f in files if f.is_file())


def data(cfg):
    """Download NVD once, prepare the one frozen split used everywhere, and pin its checksums.

    The live NVD feeds change, so a second download would give a different test
    set: once the split exists it is never rebuilt, only checked.
    """
    d = cfg["data"]
    prepared = Path(d["prepared_dir"])
    if (prepared / "manifest.json").is_file():
        print(f"Frozen dataset present in {prepared}; not downloading again.")
    else:
        if not Path(d["raw_csv"]).is_file():
            _python("rcm.workflows.download_nvd", "--years", *d["years"], "--output", d["raw_csv"])
        _python("rcm.workflows.prepare_cve", "--input", d["raw_csv"], "--output", prepared,
                "--old-classes", d["old_classes"], "--new-classes", d["incoming_classes"], "--seed", d["split_seed"])
    record = Path(cfg["results"]) / "data_checksums.txt"
    sums = _checksums(cfg)
    if record.is_file():
        if record.read_text() != sums:
            raise SystemExit(f"Dataset differs from {record}. Restore the frozen copy before continuing.")
        print(f"Dataset matches {record}.")
    else:
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(sums)
        print(sums, end="")


def v0_dir(cfg):
    return Path(cfg["outputs"]) / f"old_cwe_seed{cfg['v0']['seed']}"


def v0(cfg):
    out = v0_dir(cfg)
    if (out / "best_model" / "config.json").is_file():
        print(f"V0 present in {out}.")
        return
    t = cfg["training"]
    _python("rcm.workflows.train_old_cwe", "--data-dir", cfg["data"]["prepared_dir"], "--output-dir", out,
            "--seed", cfg["v0"]["seed"], "--epochs", cfg["v0"]["epochs"], "--batch-size", t["batch_size"],
            "--grad-accum", t["grad_accum"], "--max-length", t["max_length"], "--learning-rate", t["learning_rate"])


def _score(cfg, data_dir, out):
    if (out / "summary.json").is_file():
        return
    _python("rcm.workflows.score_preupdate", "--data-dir", data_dir, "--model-dir", v0_dir(cfg) / "best_model",
            "--output-dir", out, "--max-length", cfg["training"]["max_length"])


def _has_old_margin(preupdate_dir):
    with (preupdate_dir / "preupdate_scores.csv").open(newline="", encoding="utf-8") as f:
        return "old_margin" in (csv.DictReader(f).fieldnames or [])


def scores(cfg):
    """Frozen V0 scores for the base cell (all 22 classes)."""
    out = Path(cfg["outputs"]) / f"preupdate_seed{cfg['v0']['seed']}"
    _score(cfg, cfg["data"]["prepared_dir"], out)
    # Score files from before Extended RCM lack C; add it from the same frozen V0.
    if not _has_old_margin(out) and not (out / "old_margin_scores.csv").is_file():
        _python("rcm.workflows.score_old_margin", "--data-dir", cfg["data"]["prepared_dir"],
                "--model-dir", v0_dir(cfg) / "best_model", "--preupdate-dir", out)


def prepare_subset(source, target, old, incoming):
    """Filter the frozen split to the old classes plus a subset of incoming classes."""
    target.mkdir(parents=True, exist_ok=True)
    labels = {cwe: i for i, cwe in enumerate(old + incoming)}
    for split in ("train", "val", "test"):
        with (source / f"{split}.csv").open(newline="", encoding="utf-8") as src, \
                (target / f"{split}.csv").open("w", newline="", encoding="utf-8") as dst:
            reader = csv.DictReader(src)
            writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                if row["cwe_id"] in labels:
                    writer.writerow({**row, "label": labels[row["cwe_id"]]})
    (target / "manifest.json").write_text(json.dumps({
        "old_cwes": old, "incoming_cwes": incoming, "label_to_id": labels,
        "old_class_count": len(old), "incoming_class_count": len(incoming),
    }, indent=2) + "\n", encoding="utf-8")


def updates(cfg, only=None, dry_run=False):
    """Train every planned update that isn't finished. only: optional set of factor names."""
    source = Path(cfg["data"]["prepared_dir"])
    t = cfg["training"]
    for run in plan(cfg):
        if only and not set(run.factors) & set(only):
            continue
        label = f"seed {run.seed}, {run.incoming} classes, {run.replay_fraction:g} replay, {run.strategy}"
        if run.done:
            print(f"done     {run.directory}  ({label})")
            continue
        print(f"to run   {run.directory}  ({label})")
        if dry_run:
            continue
        if run.incoming != cfg["data"]["incoming_classes"]:
            if not (run.data_dir / "manifest.json").is_file():
                manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
                prepare_subset(source, run.data_dir, manifest["old_cwes"],
                               incoming_subset(manifest, run.incoming, cfg["subset_seed"]))
            _score(cfg, run.data_dir, run.preupdate_dir)
        strategy = cfg["strategies"][run.strategy]
        args = ["--data-dir", run.data_dir, "--old-model-dir", v0_dir(cfg) / "best_model",
                "--preupdate-csv", run.preupdate_dir / "preupdate_scores.csv", "--output-dir", run.directory,
                "--seed", run.seed, "--replay-fraction", run.replay_fraction, "--epochs", strategy["epochs"],
                "--init", strategy["init"], "--batch-size", t["batch_size"], "--grad-accum", t["grad_accum"],
                "--max-length", t["max_length"], "--learning-rate", t["learning_rate"]]
        if any((run.directory / "trainer").glob("checkpoint-*")):
            args.append("--resume")
        _python("rcm.workflows.update_cwe", *args)
