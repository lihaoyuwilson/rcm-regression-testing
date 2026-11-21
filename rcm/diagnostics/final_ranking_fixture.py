"""Build a synthetic 18-run saved-artifact fixture without any model or network."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rcm.experiments.artifacts import SCHEMA, claim, digest, file_hash, mark_complete, write_csv, write_json
from rcm.experiments.cache import SCORING, array_cache, subset_scores
from rcm.experiments.data import active_subset, load_prepared
from rcm.update_data import select_old_replay

from .final_ranking_inputs import plan_conditions


def create_fixture(root, *, outcomes="mixed"):
    root = Path(root).resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"Fixture target must be empty: {root}")
    snapshot = root / "building_snapshot"
    old = [f"CWE-{i}" for i in (79, 89, 125, 190)]
    incoming = [f"CWE-{200+i}" for i in range(22)]
    # Incoming original labels are intentionally reordered and non-contiguous.
    original = {**dict(zip(old, range(len(old)))), **{cwe: 999 - 3*i for i, cwe in enumerate(incoming)}}
    write_json(snapshot / "manifest.json", dict(old_cwes=old, incoming_cwes=incoming, old_class_count=len(old),
                                                incoming_class_count=len(incoming), label_to_id=original, seed=42))
    for split in ("train", "val", "test"):
        rows = []
        for cwe in old + incoming:
            count = (16 if split == "test" else 5 if split == "train" else 2) if cwe in old else (3 if split == "train" else 1)
            for i in range(count):
                rows.append(dict(cve_id=f"{split}-{cwe}-{i:03}", description="Synthetic fixture row",
                                 label=original[cwe], phase="old" if cwe in old else "new", cwe_id=cwe))
        write_csv(snapshot / f"{split}.csv", rows)
    manifest, splits, fingerprints = load_prepared(snapshot)
    directory = root / "data_manifests" / digest(fingerprints)
    directory.parent.mkdir(parents=True, exist_ok=True)
    snapshot.rename(directory)
    write_json(directory / "fingerprints.json", fingerprints)
    files = {"fixture-only": digest("no model files")}
    checkpoint = dict(sha256=digest(files), files=files)
    tokenizer_settings = {"use_fast": True}
    context = dict(checkpoint=checkpoint, tokenizer=digest("fixture tokenizer"), max_length=256,
                   tokenizer_settings=tokenizer_settings, scoring=SCORING)
    rng = np.random.default_rng(1942)
    frozen, keys = {}, {}
    for kind, rows in (("old_train", splits["train"]["old"]), ("incoming_train", splits["train"]["new"]),
                        ("old_test", splits["test"]["old"])):
        y = np.array([row["label"] for row in rows])
        predictions = y.copy() if kind != "incoming_train" else np.zeros(len(y), dtype=int)
        if kind == "old_test":
            wrong = np.ones(len(y), dtype=bool) if outcomes == "empty" else np.arange(len(y)) % 11 == 0
            predictions[wrong] = (predictions[wrong] + 1) % len(old)
        arrays = dict(ids=np.array([row["cve_id"] for row in rows]), labels=y, predictions=predictions,
                      embeddings=rng.normal(size=(len(y), 12)).astype(np.float32), softmax=rng.random(len(y)).astype(np.float32))
        frozen[kind], keys[kind] = array_cache(root / "cache", dict(kind=kind, context=context, rows=rows), lambda: arrays)
    train = splits["train"]["old"]
    replay = dict(fraction=0.05, seed=42, selection="global_random")
    replay_ids = [row["cve_id"] for row in select_old_replay(train, replay["fraction"], replay["seed"])]
    write_json(root / "replay.json", dict(**replay, identity=digest(dict(rows=train, **replay)), sample_ids=replay_ids))
    common = dict(v0=checkpoint, data=fingerprints, pretrained={"sha256": digest("fixture pretrained")},
                  code=digest("fixture code"), dependencies={}, scoring_max_length=256, tokenizer_settings=tokenizer_settings,
                  replay_ids=replay_ids)
    dirs = []
    test = frozen["old_test"]
    y, old_prediction = test["labels"], test["predictions"]
    eligible = y == old_prediction
    for condition in plan_conditions():
        count, strategy, seed = condition.incoming_count, condition.strategy, condition.seed
        subset, active = active_subset(manifest, splits, count)
        scores, score_id = subset_scores(root / "cache", frozen, keys, subset, active, len(old))
        inverse = active["active_id_to_cwe"]
        updated = y.copy()
        if outcomes == "mixed":
            for i in range(len(y)):
                if (i + seed + count) % 7 == 0:
                    updated[i] = (y[i] + 1) % len(old)
                elif (i * 3 + seed + len(strategy)) % 11 < 2:
                    updated[i] = len(old) + i % count
        elif outcomes == "positive":
            updated = (y + 1) % len(old)
        flips = eligible & (y != updated)
        frame = pd.DataFrame(dict(cve_id=test["ids"], cwe_id=[old[i] for i in y], true_label=y, original_label=y,
                                  old_prediction=old_prediction, old_prediction_cwe=[old[i] for i in old_prediction],
                                  updated_prediction=updated, updated_prediction_cwe=[inverse[str(i)] for i in updated],
                                  old_correct=eligible.astype(int), eligible=eligible.astype(int), negative_flip=flips.astype(int),
                                  predicted_culprit_cwe=[inverse[str(i)] for i in scores["predicted_culprit"]],
                                  **{key: scores[key] for key in ("rcm", "softmax_margin_risk", "incoming_similarity", "own_similarity")}))
        config = dict(incoming_count=count, strategy=strategy, update_seed=seed, training={"batch_size": 32, "epochs": 3},
                      context=dict(**common, active_mapping=active, score_identity=score_id),
                      device="cpu", integration_check_only=True)
        directory = root / "runs" / f"{condition.prefix}{digest(config)[:12]}"
        identity = claim(directory, config, False)
        write_json(directory / "active_manifest.json", active)
        frame.sample(frac=1, random_state=seed + count + len(strategy)).to_csv(directory / "old_test_regressions.csv", index=False)
        write_json(directory / "metrics.json", dict(score_identity=score_id, integration_check_only=True,
                   behavior=dict(eligible_old_tests=int(eligible.sum()), negative_flips=int(flips.sum()),
                                 old_to_old_flips=int((flips & (updated < len(old))).sum()),
                                 old_to_incoming_flips=int((flips & (updated >= len(old))).sum()))))
        mark_complete(directory, identity, ["active_manifest.json", "old_test_regressions.csv", "metrics.json"])
        dirs.append(str(directory))
    write_json(root / "resolved_config.json", dict(smoke=True, integration_check_only=True, output_dir=str(root)))
    write_json(root / "resolved_paths.json", dict(output_dir=str(root), v0_checkpoint="synthetic fixture"))
    write_json(root / "v0_identity.json", dict(identity=checkpoint, old_mapping={cwe: original[cwe] for cwe in old}))
    write_json(root / "suite_status.json", dict(profile="synthetic_artifacts", planned=len(dirs), completed=len(dirs),
                                               complete=True, run_directories=dirs, schema=SCHEMA))
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(create_fixture(args.output))


if __name__ == "__main__":
    main()
