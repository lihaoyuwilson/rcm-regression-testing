"""Fine-tune a 25-class CySecBERT baseline on prepared CVE records.

Smoke example:
  python -m rcm.workflows.train_old_cwe --max-train-samples 200 --max-val-samples 100 --max-steps 10 --output-dir outputs/old_smoke

Full run:
  python -m rcm.workflows.train_old_cwe --output-dir outputs/old_cwe_seed42
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np

MODEL_ID = "markusbayer/CySecBERT"


def read_old_samples(path: Path, old_count: int) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"description", "label", "phase", "cve_id"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns in {path}: {required}")
        rows = []
        for r in reader:
            if r["phase"] != "old":
                continue
            label = int(r["label"])
            if not 0 <= label < old_count:
                raise ValueError(f"Old label outside 0..{old_count - 1}: {label}")
            if not r["description"].strip():
                continue
            rows.append({"text": r["description"], "labels": label, "id": r["cve_id"]})
    if not rows:
        raise ValueError(f"No old-class samples in {path}")
    return rows


def take_stratified_subset(rows: list[dict], limit: int | None, seed: int) -> list[dict]:
    if limit is None or limit >= len(rows):
        return rows
    if limit < 1:
        raise ValueError("Sample limit must be positive")
    rng = random.Random(seed)
    by_label = {}
    for r in rows:
        by_label.setdefault(r["labels"], []).append(r)
    if limit < len(by_label):
        raise ValueError(f"Smoke sample count {limit} is smaller than number of old classes {len(by_label)}")
    selected = []
    for label in sorted(by_label):
        selected.append(rng.choice(by_label[label]))
    remaining = [r for r in rows if r not in selected]
    rng.shuffle(remaining)
    selected.extend(remaining[: limit - len(selected)])
    rng.shuffle(selected)
    return selected


class CVEDataset:
    def __init__(self, rows, tokenizer, max_length: int):
        self.labels = [r["labels"] for r in rows]
        self.encodings = tokenizer(
            [r["text"] for r in rows], truncation=True, max_length=max_length,
            padding=False,
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {**{k: v[index] for k, v in self.encodings.items()}, "labels": self.labels[index]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed/cve_25_22"))
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/old_cwe_seed42"))
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--learning-rate", type=float, default=2e-5)
    ap.add_argument("--max-train-samples", type=int)
    ap.add_argument("--max-val-samples", type=int)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    import torch
    from transformers import (
        AutoModelForSequenceClassification, AutoTokenizer,
        DataCollatorWithPadding, Trainer, TrainingArguments, set_seed,
    )
    if args.batch_size < 1 or args.grad_accum < 1:
        raise ValueError("Batch size and accumulation must be positive")
    metadata = json.loads((args.data_dir / "manifest.json").read_text())
    num_old = metadata["old_class_count"]
    if num_old != 25:
        print(f"Note: manifest has {num_old} old classes, not the default 25")
    label2id = {label: int(idx) for label, idx in metadata["label_to_id"].items() if int(idx) < num_old}
    id2label = {idx: label for label, idx in label2id.items()}
    train_rows = take_stratified_subset(read_old_samples(args.data_dir / "train.csv", num_old), args.max_train_samples, args.seed)
    val_rows = take_stratified_subset(read_old_samples(args.data_dir / "val.csv", num_old), args.max_val_samples, args.seed)
    set_seed(args.seed)
    device_name = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device_name}; old classes: {num_old}; train: {len(train_rows)}; validation: {len(val_rows)}", flush=True)
    print("WARNING: smoke subsets are for integration testing only; do not report them as scientific results.", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_data = CVEDataset(train_rows, tokenizer, args.max_length)
    val_data = CVEDataset(val_rows, tokenizer, args.max_length)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=num_old, label2id=label2id, id2label=id2label,
        ignore_mismatched_sizes=True,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "run_config.json").write_text(json.dumps({
        **vars(args), "data_dir": str(args.data_dir), "output_dir": str(args.output_dir),
        "device": device_name, "train_count": len(train_rows), "val_count": len(val_rows),
        "old_cwes": metadata["old_cwes"],
    }, indent=2, default=str) + "\n")

    def metrics(pred):
        logits, labels = pred
        predicted = np.argmax(logits, axis=-1)
        return {"accuracy": float(np.mean(predicted == labels))}

    train_args = TrainingArguments(
        output_dir=str(args.output_dir / "trainer"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_accuracy",
        greater_is_better=True,
        logging_steps=10,
        report_to="none",
        use_cpu=(device_name == "cpu"),
        fp16=False,
        bf16=False,
        dataloader_num_workers=0,
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = Trainer(
        model=model, args=train_args, train_dataset=train_data, eval_dataset=val_data,
        data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=metrics,
        processing_class=tokenizer,
    )
    # This starter is intended for new runs; --resume can recover from an
    # existing HF Trainer checkpoint inside this output directory.
    if args.resume:
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    eval_metrics = trainer.evaluate()
    final_dir = args.output_dir / "best_model"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    (args.output_dir / "validation_metrics.json").write_text(json.dumps(eval_metrics, indent=2) + "\n")
    print(f"Saved best old model to {final_dir}; validation: {eval_metrics}", flush=True)


if __name__ == "__main__":
    main()
