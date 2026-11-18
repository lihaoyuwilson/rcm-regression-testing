"""Independent model initialization and resumable, validation-only selection."""
from __future__ import annotations

import time
import gc
import shutil
from pathlib import Path

import numpy as np

from rcm.workflows.train_old_cwe import CVEDataset
from .artifacts import claim, is_complete, mark_complete, read_json, write_json


def initialize_model(strategy, v0_path, pretrained_path, label_to_id):
    """BERT task head expansion preserves every learned V0 parameter exactly."""
    import torch
    from transformers import AutoModelForSequenceClassification

    total = len(label_to_id)
    if strategy in ("fresh_training", "v0"):
        model = AutoModelForSequenceClassification.from_pretrained(
            pretrained_path, num_labels=total, ignore_mismatched_sizes=True)
        if not isinstance(model.classifier, torch.nn.Linear):
            raise TypeError("Expected BERT linear classifier")
        # Even if the source has a same-size task head, do not inherit it.
        model._init_weights(model.classifier)
    elif strategy in ("replay_continuation", "full_data_continuation"):
        model = AutoModelForSequenceClassification.from_pretrained(v0_path)
        head = model.classifier
        if not isinstance(head, torch.nn.Linear) or total <= head.out_features:
            raise ValueError("Continuation requires a BERT linear head and additional active classes")
        old_count = head.out_features
        # Allocate without constructing/reinitializing any existing model weights.
        expanded = torch.nn.Linear(head.in_features, total, bias=head.bias is not None,
                                   device=head.weight.device, dtype=head.weight.dtype)
        with torch.no_grad():
            expanded.weight[:old_count].copy_(head.weight)
            expanded.weight[old_count:].normal_(mean=0, std=model.config.initializer_range)
            if head.bias is not None:
                expanded.bias[:old_count].copy_(head.bias)
                expanded.bias[old_count:].zero_()
        model.classifier = expanded
    else:
        raise ValueError(f"Unknown strategy {strategy}")
    model.num_labels = total
    model.config.num_labels = total
    model.config.label2id = dict(label_to_id)
    model.config.id2label = {i: c for c, i in label_to_id.items()}
    return model


def select_device(requested="auto"):
    import torch
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def train_model(directory, *, strategy, v0_path, pretrained_path, tokenizer_path,
                label_to_id, old_count, train_rows, val_rows, settings, seed,
                identity_context, resume=False, device="auto", tokenizer_settings=None):
    """New Trainer/optimizer per run; HF resume restores this run's own state only.

    Save optimizer/scheduler/RNG/data position at save_steps and epoch boundaries.
    Validation selection is old accuracy for V0, old/new group mean for every V1.
    """
    import torch
    from transformers import (AutoTokenizer, DataCollatorWithPadding, Trainer,
                              TrainerCallback, TrainingArguments, set_seed)

    directory = Path(directory)
    config = dict(strategy=strategy, settings=settings, seed=seed, context=identity_context,
                  train_ids=[r["cve_id"] for r in train_rows],
                  validation_ids=[r["cve_id"] for r in val_rows],
                  label_to_id=label_to_id, device=select_device(device),
                  initialization_source=str(pretrained_path if strategy in ("fresh_training", "v0") else v0_path),
                  selection="old_validation_accuracy" if strategy == "v0" else "old_new_validation_group_mean_accuracy")
    identity = claim(directory, config, resume)
    if is_complete(directory, identity):
        print(f"Training completion verified: {directory}", flush=True)
        return directory / "best_model", read_json(directory / "training_summary.json")
    if (directory / "complete.json").exists():
        raise ValueError(f"Damaged completed training artifacts in {directory}; restore or use another directory")
    set_seed(seed)
    resolved_device = config["device"]
    if settings["precision"] != "fp32" and resolved_device != "cuda":
        raise ValueError("Mixed precision requires CUDA in this suite; use fp32 on CPU/MPS")
    print(f"Initialize {strategy} from {config['initialization_source']}; seed {seed}; "
          f"train {len(train_rows)}, validation {len(val_rows)}, active outputs {len(label_to_id)}", flush=True)
    model = initialize_model(strategy, v0_path, pretrained_path, label_to_id)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, **(tokenizer_settings or {}))

    def dataset(rows):
        return CVEDataset([{"text": r["description"], "labels": r["label"], "id": r["cve_id"]}
                           for r in rows], tokenizer, settings["max_length"])

    def metrics(pred):
        logits, labels = pred
        predicted = np.argmax(logits, axis=-1)
        old = labels < old_count
        old_acc = float(np.mean(predicted[old] == labels[old])) if old.any() else None
        new_acc = float(np.mean(predicted[~old] == labels[~old])) if (~old).any() else None
        result = {"accuracy": float(np.mean(predicted == labels))}
        if old_acc is not None:
            result["old_accuracy"] = old_acc
        if new_acc is not None:
            result["new_accuracy"] = new_acc
        if old_acc is not None and new_acc is not None:
            result["group_mean_accuracy"] = (old_acc + new_acc) / 2
        return result

    trainer_dir = directory / "trainer"
    candidates = sorted((p for p in trainer_dir.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()),
                        key=lambda p: int(p.name.split("-")[-1]), reverse=True)
    last = next((str(p) for p in candidates if is_complete(p, identity)), None)
    if candidates and last != str(candidates[0]):
        print("Ignore incomplete/corrupt newest checkpoint; use the latest verified durable state", flush=True)
    progress = {"examples_processed": 0, "runtime_seconds": 0.0}
    if last:
        if not resume:
            raise ValueError("Training state exists; use --resume")
        progress = read_json(Path(last) / "experiment_progress.json")
        print(f"Resuming {strategy} from its own checkpoint: {last}", flush=True)
    elif (directory / "progress.json").exists():
        print("No durable Trainer checkpoint yet; restarting this condition from its initialization", flush=True)
    start = time.monotonic()
    prior_runtime = progress["runtime_seconds"]

    class CountingTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            if model.training:
                progress["examples_processed"] += int(inputs["labels"].shape[0])
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)

    class Persist(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            progress.update(global_step=state.global_step, epoch=state.epoch,
                            runtime_seconds=prior_runtime + time.monotonic() - start)
            write_json(directory / "progress.json", progress)
            # Trainer otherwise saves on_step_end just BEFORE epoch evaluation.
            # Resuming that state skips the evaluation (and its RNG consumption).
            if state.epoch is not None and abs(state.epoch - round(state.epoch)) < 1e-9:
                control.should_save = False
            return control

        def on_epoch_end(self, args, state, control, **kwargs):
            control.should_save = True
            return control

        def on_log(self, args, state, control, **kwargs):
            write_json(directory / "history.json", state.log_history)

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            key = "eval_old_accuracy" if strategy == "v0" else "eval_group_mean_accuracy"
            value = metrics[key]
            best_path = directory / "selection.json"
            best = read_json(best_path) if best_path.exists() else None
            if best is None or value > best["value"]:
                trainer.save_model(str(directory / "best_model"))
                tokenizer.save_pretrained(directory / "best_model")
                write_json(best_path, dict(criterion=key, value=value, epoch=state.epoch,
                                           global_step=state.global_step, validation=metrics))
                print(f"Selected checkpoint at epoch {state.epoch:.3f}: {key}={value:.5f}", flush=True)
            write_json(directory / "history.json", state.log_history)

        def on_save(self, args, state, control, **kwargs):
            progress["runtime_seconds"] = prior_runtime + time.monotonic() - start
            checkpoint_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            write_json(checkpoint_dir / "experiment_progress.json", progress)
            if (directory / "selection.json").exists():
                # Keep the validation winner consistent with each durable state.
                # An evaluation after the last durable step may later be lost.
                shutil.copy2(directory / "selection.json", checkpoint_dir / "selection.json")
                shutil.copytree(directory / "best_model", checkpoint_dir / "selected_model", dirs_exist_ok=True)
            mark_complete(checkpoint_dir, identity, [p.name for p in checkpoint_dir.iterdir() if p.name != "complete.json"])

    # Restore the validation winner belonging to the resumed V1 trajectory.
    selection_path = directory / "selection.json"
    if last and (Path(last) / "selection.json").exists():
        shutil.copy2(Path(last) / "selection.json", selection_path)
        shutil.copytree(Path(last) / "selected_model", directory / "best_model", dirs_exist_ok=True)
    elif selection_path.exists():
        selection_path.unlink()
    args = TrainingArguments(
        output_dir=str(trainer_dir), num_train_epochs=settings["epochs"], max_steps=settings["max_steps"],
        per_device_train_batch_size=settings["batch_size"], per_device_eval_batch_size=settings["batch_size"],
        gradient_accumulation_steps=settings["grad_accum"], learning_rate=settings["learning_rate"],
        weight_decay=settings["weight_decay"], warmup_ratio=settings["warmup_ratio"],
        eval_strategy="epoch", save_strategy="steps", save_steps=settings["save_steps"],
        save_total_limit=settings["save_total_limit"], logging_steps=settings["logging_steps"],
        report_to="none", use_cpu=(resolved_device == "cpu"),
        fp16=settings["precision"] == "fp16", bf16=settings["precision"] == "bf16",
        gradient_checkpointing=settings["gradient_checkpointing"], dataloader_num_workers=0,
        seed=seed, data_seed=seed, disable_tqdm=True)
    trainer = CountingTrainer(model=model, args=args, train_dataset=dataset(train_rows),
                              eval_dataset=dataset(val_rows), data_collator=DataCollatorWithPadding(tokenizer),
                              processing_class=tokenizer, compute_metrics=metrics, callbacks=[Persist()])
    write_json(directory / "resolved_training.json", {**config, "training_arguments": args.to_dict()})
    trainer.train(resume_from_checkpoint=last if resume and last else None)
    trainer.evaluate()  # Covers max_steps stopping within the first epoch, too.
    selection = read_json(selection_path)
    summary = dict(actual_training_steps=trainer.state.global_step,
                   examples_processed=progress["examples_processed"],
                   selected_epoch=selection["epoch"], selected_step=selection["global_step"],
                   selection=selection, runtime_seconds=prior_runtime + time.monotonic() - start,
                   training_count=len(train_rows), validation_count=len(val_rows),
                   resumed_from=last, settings=settings, device=resolved_device,
                   note="Runtime/examples count durable work; discarded work since a crash may be repeated.")
    write_json(directory / "history.json", trainer.state.log_history)
    write_json(directory / "training_summary.json", summary)
    mark_complete(directory, identity, ["best_model", "history.json", "selection.json",
                                        "training_summary.json", "resolved_training.json"])
    print(f"Training done: {summary['actual_training_steps']} steps, {summary['examples_processed']} examples; {directory}", flush=True)
    del trainer, model
    # Trainer callbacks retain the trainer through closures; collect that cycle
    # before the next independent condition allocates another CUDA model.
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return directory / "best_model", summary
