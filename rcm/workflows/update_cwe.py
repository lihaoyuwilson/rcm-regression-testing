"""Expand a trained old-CWE CySecBERT model to 47 classes with random replay.

Runs a *standard fixed model update*. RCM is not used to select replay data,
so observed negative flips are independent of the proposed risk ranking.

Smoke:
 python -m rcm.workflows.update_cwe --max-new-samples 200 --max-replay-samples 100 --max-steps 10 --output-dir outputs/update_smoke

Full:
 caffeinate -i python -m rcm.workflows.update_cwe --output-dir outputs/update_seed42
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from rcm.update_data import read_phase, select_old_replay, validate_label_ranges, per_class_recall
from rcm.workflows.train_old_cwe import CVEDataset, take_stratified_subset


def evaluate_predictions(trainer, rows, tokenizer, batch_size, max_length):
    from transformers import DataCollatorWithPadding
    data = CVEDataset([{"text": r["description"], "labels": int(r["label"]), "id": r["cve_id"]} for r in rows], tokenizer, max_length)
    result = trainer.predict(data)
    predictions = np.argmax(result.predictions, axis=-1).astype(int)
    labels = np.asarray([r["label"] for r in rows], dtype=int)
    if not np.array_equal(labels, result.label_ids):
        raise RuntimeError("Prediction rows and labels were misaligned")
    return predictions, labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data/processed/cve_25_22"))
    p.add_argument("--old-model-dir", type=Path, default=Path("outputs/old_cwe_seed42/best_model"))
    p.add_argument("--preupdate-csv", type=Path, default=Path("outputs/preupdate_seed42/preupdate_scores.csv"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/update_seed42"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--replay-fraction", type=float, default=0.05)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--max-new-samples", type=int)
    p.add_argument("--max-replay-samples", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init", choices=("v0", "pretrained"), default="v0",
                   help="v0: continue from the frozen old model (default). pretrained: fresh "
                        "training from the original pretrained encoder with a new head.")
    p.add_argument("--pretrained-model", default="markusbayer/CySecBERT",
                   help="Encoder used when --init pretrained.")
    args = p.parse_args()
    if args.batch_size < 1 or args.grad_accum < 1:
        raise ValueError("Batch size/accumulation must be positive")

    import torch
    from transformers import (
        AutoModelForSequenceClassification, AutoTokenizer,
        DataCollatorWithPadding, Trainer, TrainingArguments, set_seed,
    )

    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    old_count = int(manifest["old_class_count"])
    incoming_count = int(manifest["incoming_class_count"])
    total_count = old_count + incoming_count
    old_train = read_phase(args.data_dir / "train.csv", "old")
    new_train = read_phase(args.data_dir / "train.csv", "new")
    old_val = read_phase(args.data_dir / "val.csv", "old")
    new_val = read_phase(args.data_dir / "val.csv", "new")
    old_test = read_phase(args.data_dir / "test.csv", "old")
    new_test = read_phase(args.data_dir / "test.csv", "new")
    validate_label_ranges(old_train, new_train, old_count, total_count)
    validate_label_ranges(old_val, new_val, old_count, total_count)
    validate_label_ranges(old_test, new_test, old_count, total_count)

    # Replay is randomly selected from the entire old TRAINING pool.
    replay = select_old_replay(old_train, args.replay_fraction, args.seed)
    if args.max_replay_samples is not None:
        replay = take_stratified_subset(
            [{"text": r["description"], "labels": r["label"], "id": r["cve_id"], **r}
             for r in replay], args.max_replay_samples, args.seed)
    if args.max_new_samples is not None:
        new_train = take_stratified_subset(
            [{"text": r["description"], "labels": r["label"], "id": r["cve_id"], **r}
             for r in new_train], args.max_new_samples, args.seed)
    # CVEDataset expects a normalized text/labels schema for all runs.
    def to_dataset_row(r):
        return {"text": r["description"], "labels": int(r["label"]), "id": r["cve_id"]}
    train_rows = [to_dataset_row(r) for r in replay + new_train]
    val_rows = [to_dataset_row(r) for r in old_val + new_val]
    seed = args.seed
    set_seed(seed)
    device_name = ("mps" if torch.backends.mps.is_available()
                   else "cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Device: {device_name}; old: {old_count}; incoming: {incoming_count}; "
        f"new training: {len(new_train)}; old replay: {len(replay)} "
        f"({len(replay)/len(old_train):.2%}); validation: {len(val_rows)}",
        flush=True,
    )
    if args.max_steps > 0 or args.max_new_samples is not None or args.max_replay_samples is not None:
        print("SMOKE MODE: metrics from this run must not be reported as research findings.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.old_model_dir)
    id2label = {int(i): label for label, i in manifest["label_to_id"].items()}
    label2id = {label: i for i, label in id2label.items()}
    old_model = AutoModelForSequenceClassification.from_pretrained(args.old_model_dir)
    if old_model.config.num_labels != old_count:
        raise ValueError("Old checkpoint class count differs from prepared dataset")
    if args.init == "pretrained":
        # Fresh training: original pretrained encoder, new randomly initialised
        # head over all classes; nothing is carried over from V0.
        model = AutoModelForSequenceClassification.from_pretrained(
            args.pretrained_model, num_labels=total_count,
            id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True,
        )
    else:
        # Loading with mismatched head creates a 47-way classifier while retaining
        # the learned BERT encoder and pooler weights. Copy original 25 logit rows.
        model = AutoModelForSequenceClassification.from_pretrained(
            args.old_model_dir, num_labels=total_count,
            id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True,
        )
        if not hasattr(model, "classifier") or not hasattr(old_model, "classifier"):
            raise TypeError("This update script expects a BertForSequenceClassification head")
        with torch.no_grad():
            model.classifier.weight[:old_count].copy_(old_model.classifier.weight)
            model.classifier.bias[:old_count].copy_(old_model.classifier.bias)
    del old_model

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "run_config.json").write_text(json.dumps({
        **vars(args),
        "data_dir": str(args.data_dir), "old_model_dir": str(args.old_model_dir),
        "preupdate_csv": str(args.preupdate_csv), "output_dir": str(args.output_dir),
        "device": device_name, "old_class_count": old_count, "incoming_class_count": incoming_count,
        "old_train_count": len(old_train), "replay_count": len(replay),
        "new_train_count": len(new_train),
        "replayed_cve_ids": [r["cve_id"] for r in replay],
    }, indent=2, default=str) + "\n")

    train_data = CVEDataset(train_rows, tokenizer, args.max_length)
    val_data = CVEDataset(val_rows, tokenizer, args.max_length)
    def metrics(pred):
        logits, labels = pred
        predicted = np.argmax(logits, axis=-1)
        old_mask = labels < old_count
        new_mask = ~old_mask
        # predict() is also called on old-only and new-only test sets.
        # Return absent group metrics as None rather than NaN warnings.
        old_acc = float(np.mean(predicted[old_mask] == labels[old_mask])) if np.any(old_mask) else None
        new_acc = float(np.mean(predicted[new_mask] == labels[new_mask])) if np.any(new_mask) else None
        result = {"accuracy": float(np.mean(predicted == labels))}
        if old_acc is not None:
            result["old_accuracy"] = old_acc
        if new_acc is not None:
            result["new_accuracy"] = new_acc
        if old_acc is not None and new_acc is not None:
            # Equal weight for old/new groups despite class imbalance.
            result["balanced_accuracy"] = (old_acc + new_acc) / 2
        return result

    train_args = TrainingArguments(
        output_dir=str(args.output_dir / "trainer"),
        num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate, weight_decay=0.01,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=3,
        load_best_model_at_end=True, metric_for_best_model="eval_balanced_accuracy",
        greater_is_better=True, logging_steps=20, report_to="none",
        use_cpu=(device_name == "cpu"), fp16=False, bf16=False,
        dataloader_num_workers=0, seed=seed, data_seed=seed,
    )
    trainer = Trainer(
        model=model, args=train_args, train_dataset=train_data, eval_dataset=val_data,
        data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=metrics,
        processing_class=tokenizer,
    )
    if args.resume:
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    val_metrics = trainer.evaluate()
    trainer.save_model(str(args.output_dir / "best_model"))
    tokenizer.save_pretrained(str(args.output_dir / "best_model"))
    (args.output_dir / "validation_metrics.json").write_text(
        json.dumps(val_metrics, indent=2) + "\n")

    print("Evaluating OLD-class test samples", flush=True)
    updated_old_preds, old_labels = evaluate_predictions(
        trainer, old_test, tokenizer, args.batch_size, args.max_length)
    print("Evaluating NEW-class test samples", flush=True)
    updated_new_preds, new_labels = evaluate_predictions(
        trainer, new_test, tokenizer, args.batch_size, args.max_length)

    # Every pre-update test prediction must match exactly one held-out sample.
    with args.preupdate_csv.open(newline="", encoding="utf-8") as f:
        pre_rows = list(csv.DictReader(f))
    pre_map = {r["cve_id"]: r for r in pre_rows}
    if len(pre_map) != len(pre_rows) or len(pre_rows) != len(old_test):
        raise ValueError("Pre-update rows are duplicated or do not match old test count")
    if set(pre_map) != {r["cve_id"] for r in old_test}:
        raise ValueError("Pre-update CVE IDs do not match held-out old test set")

    output_csv = args.output_dir / "old_test_regressions.csv"
    fieldnames = list(pre_rows[0]) + ["updated_prediction", "negative_flip"]
    flip_counts = 0
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row, updated in zip(old_test, updated_old_preds):
            previous = pre_map[row["cve_id"]]
            if int(previous["true_label"]) != row["label"]:
                raise ValueError(f"Ground-truth class mismatch for {row['cve_id']}")
            flip = int(previous["old_correct"]) == 1 and int(updated) != row["label"]
            flip_counts += int(flip)
            writer.writerow({**previous, "updated_prediction": int(updated),
                             "negative_flip": int(flip)})
    originally_correct = sum(int(r["old_correct"]) for r in pre_rows)
    summary = {
        "old_test_size": len(old_test),
        "originally_correct_old_test": originally_correct,
        "negative_flips": flip_counts,
        "negative_flip_rate_all_old": flip_counts / len(old_test),
        "negative_flip_rate_previously_correct": flip_counts / originally_correct,
        "updated_old_accuracy": float(np.mean(updated_old_preds == old_labels)),
        "updated_new_accuracy": float(np.mean(updated_new_preds == new_labels)),
        "old_class_recall": per_class_recall(old_labels, updated_old_preds, range(old_count)),
        "new_class_recall": per_class_recall(new_labels, updated_new_preds,
                                           range(old_count, total_count)),
        "replay_count": len(replay),
        "replay_fraction_of_old_training": len(replay) / len(old_train),
        "training_new_count": len(new_train),
        "ground_truth_negative_flips_available": True,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items()
                      if not k.endswith("_recall")}, indent=2), flush=True)
    print(f"Saved aligned regression labels: {output_csv}", flush=True)


if __name__ == "__main__":
    main()
