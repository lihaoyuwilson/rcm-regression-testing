"""Synthetic SAVED artifacts, without datasets, model objects, or training.

python -m rcm.diagnostics.fixture --output work/rcm-artifact-demo
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from rcm.experiments.artifacts import digest, file_hash, write_json
from rcm.experiments.cache import SCORING
from rcm.scoring import score_rcm
from rcm.workflows.score_preupdate import class_centroids
from .artifacts import STRATEGIES
from .analysis import rank_cohort


def create_saved_fixture(root, incoming_count=22, seeds=(43, 44, 45)):
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"Fixture target must be empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(17)
    old = [f"CWE-{100+i}" for i in range(3)]
    incoming = [f"CWE-{200+i}" for i in range(incoming_count)]
    mapping = {c: i for i, c in enumerate(old + incoming)}
    # Deliberately nontrivial incoming ORIGINAL labels, and extra pool rows.
    original = {c: i if i < 3 else 1000 + 3 * i for c, i in mapping.items()}
    backward = {str(mapping[c]): original[c] for c in mapping}
    labels = {"old_train": np.repeat(np.arange(3), 5),
              "incoming_train": np.repeat([original[c] for c in incoming] + [9999], 3),
              "old_test": np.arange(41) % 3}
    checkpoint_files = {"fixture-only.txt": digest("no model")}
    v0_id = dict(sha256=digest(checkpoint_files), files=checkpoint_files)
    context = dict(checkpoint=v0_id, tokenizer=digest("synthetic tokenizer"), tokenizer_settings={"use_fast": True}, max_length=256, scoring=SCORING)
    frozen, identities = {}, {}
    def cache(key, arrays):
        identity = digest(key)
        directory = root / "cache" / identity
        directory.mkdir(parents=True)
        np.savez_compressed(directory / "arrays.npz", **arrays)
        write_json(directory / "metadata.json", dict(identity=identity, key=key, array_sha256=file_hash(directory / "arrays.npz")))
        return identity
    for name, y in labels.items():
        ids = np.array([f"{name}-CVE-{i:04d}" for i in range(len(y))])
        pred = y.copy() if name != "incoming_train" else np.zeros(len(y), dtype=int)
        if name == "old_test":
            pred[-1] = (pred[-1] + 1) % 3
        emb = rng.normal(size=(len(y), 8)).astype(np.float32)
        risk = rng.random(len(y)).astype(np.float32)
        arrays = dict(ids=ids, labels=y, embeddings=emb, predictions=pred, softmax=risk)
        inverse = {v: k for k, v in original.items()}
        rows = [dict(cve_id=str(c), label=int(l), cwe_id=inverse.get(int(l), "CWE-extra-pool"),
                     description="Synthetic saved artifact", phase="new" if name == "incoming_train" else "old") for c, l in zip(ids, y)]
        identities[name] = cache(dict(kind=name, context=context, rows=rows), arrays)
        frozen[name] = arrays
    selected_ids = frozen["incoming_train"]["ids"][:-3].tolist()
    # Select two of three rows per incoming class; leave unused rows in the cache.
    selected_ids = [s for i, s in enumerate(selected_ids) if i % 3 != 2]
    selected = [i for i, s in enumerate(frozen["incoming_train"]["ids"]) if s in selected_ids]
    manifest = dict(old_cwes=old, incoming_cwes=incoming, cwe_to_active_id=mapping,
                    active_id_to_cwe={str(v): c for c, v in mapping.items()}, active_to_original=backward,
                    original_to_active={str(v): int(k) for k, v in backward.items()}, incoming_train_ids=selected_ids,
                    control="natural_distribution")
    old_c, _ = class_centroids(frozen["old_train"]["embeddings"], labels["old_train"], list(range(3)))
    new_c, _ = class_centroids(frozen["incoming_train"]["embeddings"][selected], labels["incoming_train"][selected], [original[c] for c in incoming])
    test = frozen["old_test"]
    scores = dict(**score_rcm(test["embeddings"], test["labels"], old_c, np.arange(3), new_c, np.arange(3, len(mapping))),
                  ids=test["ids"], labels=test["labels"], old_predictions=test["predictions"], softmax_margin_risk=test["softmax"])
    score_id = cache(dict(kind="subset_scores", frozen=identities, scoring=SCORING, mapping=mapping, incoming_train_ids=selected_ids), scores)
    run_context = dict(v0=v0_id, data={"train.csv": digest("synthetic train"), "test.csv": digest("synthetic test")},
                       pretrained={"sha256": digest("synthetic pretrained")}, code=digest("fixture source"), dependencies={},
                       scoring_max_length=256, tokenizer_settings=context["tokenizer_settings"], replay_ids=["old_train-CVE-0000"],
                       score_identity=score_id, active_mapping=manifest)
    base = pd.DataFrame(dict(cve_id=test["ids"], cwe_id=[old[i] for i in test["labels"]], true_label=test["labels"],
                             original_label=test["labels"], old_prediction=test["predictions"], old_prediction_cwe=[old[i] for i in test["predictions"]],
                             eligible=(test["predictions"] == test["labels"]).astype(int), rcm=scores["rcm"], softmax_margin_risk=scores["softmax_margin_risk"]))
    base["old_correct"] = base.eligible
    for name in ("own_similarity", "incoming_similarity"):
        base[name] = scores[name]
    base["predicted_culprit_cwe"] = [manifest["active_id_to_cwe"][str(int(c))] for c in scores["predicted_culprit"]]
    base = base.set_index("cve_id", drop=False)
    ranks, _ = rank_cohort(base)
    r_order = ranks.sort_values("rcm_rank").cve_id.tolist()
    s_order = ranks.sort_values("softmax_rank").cve_id.tolist()
    directories, summaries = [], []
    for strategy_index, strategy in enumerate(STRATEGIES):
        for seed in seeds:
            df = base.copy()
            df["updated_prediction"] = df.true_label
            # Examples prioritized by RCM regress in replay and become correct in
            # the full-data/fresh conditions; other regressions remain.
            chosen_new = r_order[:6] if strategy_index == 0 else s_order[:2 + (seed % 2)]
            chosen_old = s_order[5:8] if strategy_index == 0 else s_order[2:8]
            df.loc[chosen_new, "updated_prediction"] = 3
            df.loc[chosen_old, "updated_prediction"] = (df.loc[chosen_old, "true_label"] + 1) % 3
            df["updated_prediction_cwe"] = df.updated_prediction.astype(str).map(manifest["active_id_to_cwe"])
            df["negative_flip"] = ((df.eligible == 1) & (df.updated_prediction != df.true_label)).astype(int)
            df["category"] = np.where(df.negative_flip == 0, "still_correct", np.where(df.updated_prediction < 3, "old_to_old", "old_to_incoming"))
            ranked, k = rank_cohort(df)
            p = int(ranked.negative_flip.sum())
            ranking = {}
            for method in ("rcm", "softmax"):
                found = int(ranked.loc[ranked[method + "_selected"], "negative_flip"].sum())
                ranking[method] = dict(eligible_tests=len(ranked), negative_flips=p, recall_at_5pct=found / p,
                    budgets=[dict(budget_pct=5, tests_selected=k, regressions_found=found, recall=found / p)])
            config = dict(strategy=strategy, update_seed=int(seed), incoming_count=incoming_count, context=run_context, integration_check_only=True)
            run_id = digest(dict(schema=1, config=config))
            directory = root / "runs" / f"c{incoming_count}-{strategy}-seed{seed}-{digest(config)[:12]}"
            directory.mkdir(parents=True)
            directories.append(str(directory.resolve()))
            write_json(directory / "identity.json", dict(schema=1, config=config, identity=run_id))
            write_json(directory / "active_manifest.json", manifest)
            metrics = dict(score_identity=score_id, integration_check_only=True, ranking=ranking,
                           behavior=dict(eligible_old_tests=len(ranked), negative_flips=p,
                                         old_to_old_flips=int((ranked.category == "old_to_old").sum()),
                                         old_to_incoming_flips=int((ranked.category == "old_to_incoming").sum())))
            write_json(directory / "metrics.json", metrics)
            df.drop(columns="category").sample(frac=1, random_state=seed + strategy_index).to_csv(directory / "old_test_regressions.csv", index=False)
            write_json(directory / "complete.json", dict(identity=run_id, artifacts={name: file_hash(directory / name) for name in ("metrics.json", "active_manifest.json", "old_test_regressions.csv")}))
            summaries.append(dict(strategy=strategy, update_seed=seed, incoming_count=incoming_count, negative_flips=p,
                                  rcm_recall_at_5pct=ranking["rcm"]["recall_at_5pct"], softmax_recall_at_5pct=ranking["softmax"]["recall_at_5pct"]))
    write_json(root / "resolved_config.json", dict(smoke=True, integration_check_only=True, output_dir=str(root.resolve())))
    write_json(root / "resolved_paths.json", dict(output_dir=str(root.resolve()), v0_checkpoint="synthetic fixture; no checkpoint"))
    write_json(root / "v0_identity.json", dict(identity=v0_id, old_mapping={c: mapping[c] for c in old}))
    write_json(root / "suite_status.json", dict(profile="synthetic_artifacts", complete=True, run_directories=directories))
    write_json(root / "summary/individual.json", summaries)
    write_json(root / "summary/aggregate.json", dict(note="Synthetic saved-artifact demonstration; no training"))
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(create_saved_fixture(args.output))


if __name__ == "__main__":
    main()
