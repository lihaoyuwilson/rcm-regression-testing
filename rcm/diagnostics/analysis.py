"""Model-independent ranks, paired subtype decomposition, and shared PCA."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from rcm.scoring import _normalize, score_rcm
from rcm.workflows.score_preupdate import class_centroids
from .artifacts import require, STRATEGIES

TYPES = ("old_to_old", "old_to_incoming")
METHODS = {"rcm": "rcm", "softmax": "softmax_margin_risk"}


def budget_size(n, budget_pct):
    require(np.isfinite(budget_pct) and 0 < budget_pct <= 100, "Budget must be in (0, 100]")
    return math.ceil(n * budget_pct / 100)


def rank_cohort(frame, budget_pct=5):
    """Rank once on ALL eligible tests; ordinal ranks break ties by CVE ID."""
    df = frame.loc[frame.eligible == 1].copy().rename_axis(None)
    n = len(df)
    k = budget_size(n, budget_pct)
    for method, column in METHODS.items():
        order = df.sort_values([column, "cve_id"], ascending=[False, True])
        ranks = pd.Series(np.arange(1, n + 1), index=order.index)
        df[f"{method}_rank"] = ranks.reindex(df.index).astype(int)
        df[f"{method}_percentile"] = 100 * df[f"{method}_rank"] / n if n else np.nan
        df[f"{method}_selected"] = df[f"{method}_rank"] <= k
    return df, k


def detection_tables(runs, budget_pct=5):
    """Return per-run records; never pool CVEs repeated across update seeds."""
    subtype, overall, decomposition, ranked = [], [], [], {}
    for run in runs:
        df, k = rank_cohort(run.frame, budget_pct)
        ranked[(run.strategy, run.seed)] = df
        p = int(df.negative_flip.sum())
        row = dict(strategy=run.strategy, seed=run.seed, eligible_tests=len(df), tests_selected=k,
                   negative_flips=p, budget_pct=budget_pct)
        selections = {m: df[f"{m}_selected"] for m in METHODS}
        flips = df.negative_flip == 1
        for m, mask in selections.items():
            found = int((mask & flips).sum())
            row[f"{m}_found"] = found
            row[f"{m}_recall"] = found / p if p else None
        row["overlap_found"] = int((selections["rcm"] & selections["softmax"] & flips).sum())
        for m, other in (("rcm", "softmax"), ("softmax", "rcm")):
            row[f"{m}_exclusive_found"] = int((selections[m] & ~selections[other] & flips).sum())
        row["recall_difference_pp"] = 100 * (row["rcm_recall"] - row["softmax_recall"]) if p else None
        row["undefined_reason"] = None if p else "No observed regressions; recall and mixture undefined"
        contributions = []
        for category in TYPES:
            mask = df.category == category
            total = int(mask.sum())
            found = {m: int((mask & s).sum()) for m, s in selections.items()}
            share = total / p if p else None
            for m in METHODS:
                subtype.append(dict(strategy=run.strategy, seed=run.seed, method=m, subtype=category,
                                    total_regressions=total, regressions_found=found[m], tests_selected=k,
                                    subtype_recall=found[m] / total if total else None,
                                    subtype_share=share, overall_recall_contribution=found[m] / p if p else None,
                                    undefined_reason="No regressions of this subtype; subtype recall undefined" if not total else None))
            delta = 100 * (found["rcm"] - found["softmax"]) / total if total else None
            # Structural zero when share is zero; do not impute subtype recall.
            product = 100 * (found["rcm"] - found["softmax"]) / p if p else None
            decomposition.append(dict(strategy=run.strategy, seed=run.seed, subtype=category,
                                      subtype_share=share, subtype_recall_difference_pp=delta,
                                      weighted_difference_pp=product,
                                      undefined_reason="Zero share contributes zero; subtype recall difference undefined" if p and not total else row["undefined_reason"]))
            contributions.append(product)
        if p:
            require(np.isclose(row["recall_difference_pp"], sum(contributions), rtol=0, atol=1e-10), "Recall decomposition identity failed")
        row["decomposition_residual_pp"] = row["recall_difference_pp"] - sum(contributions) if p else None
        overall.append(row)
        print(f"{run.strategy} seed {run.seed}: eligible={len(df)}, k={k}, regressions={p}, RCM={row['rcm_found']}, Softmax={row['softmax_found']}", flush=True)
    return ranked, pd.DataFrame(overall), pd.DataFrame(subtype), pd.DataFrame(decomposition)


def seed_summary(table, groups, values):
    records = []
    for keys, df in table.groupby(groups, dropna=False, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(groups, keys))
        row["runs"] = len(df)
        for name in values:
            x = df[name].dropna()
            row[name + "_n"] = len(x)
            row[name + "_mean"] = float(x.mean()) if len(x) else None
            row[name + "_std"] = float(x.std(ddof=1)) if len(x) > 1 else None
        records.append(row)
    return pd.DataFrame(records)


def replay_transitions(ranked):
    records = []
    for (strategy, seed), replay in ranked.items():
        if strategy != "replay_continuation":
            continue
        selected = replay.loc[replay.rcm_selected & (replay.negative_flip == 1)]
        for _, example in selected.iterrows():
            row = dict(seed=seed, cve_id=example.cve_id, true_cwe=example.cwe_id,
                       replay_category=example.category, replay_prediction_cwe=example.updated_prediction_cwe,
                       rcm_rank=int(example.rcm_rank), softmax_rank=int(example.softmax_rank))
            for target in STRATEGIES[1:]:
                df = ranked.get((target, seed))
                if df is None:
                    row[target + "_transition"] = "unavailable"
                    continue
                outcome = df.loc[example.cve_id]
                row[target + "_category"] = outcome.category
                row[target + "_prediction_cwe"] = outcome.updated_prediction_cwe
                row[target + "_transition"] = ("become_correct" if outcome.category == "still_correct" else
                    "same_regression_type" if outcome.category == example.category else "change_regression_type")
            records.append(row)
    columns = ["seed", "cve_id", "true_cwe", "replay_category", "replay_prediction_cwe", "rcm_rank", "softmax_rank"]
    columns += [s + suffix for s in STRATEGIES[1:] for suffix in ("_category", "_prediction_cwe", "_transition")]
    return pd.DataFrame(records, columns=columns)


def shared_projection(frozen, manifest, eligible_ids, seed=42, expected_frame=None):
    """Fit once on normalized training vectors; mean RAW vectors for centroids."""
    old, incoming, test = (frozen[n] for n in ("old_train", "selected_incoming", "old_test"))
    old_ids = [manifest["cwe_to_active_id"][c] for c in manifest["old_cwes"]]
    active_new = [manifest["cwe_to_active_id"][c] for c in manifest["incoming_cwes"]]
    original_new = [manifest["active_to_original"][str(i)] for i in active_new]
    old_c, _ = class_centroids(old["embeddings"], old["labels"], old_ids)
    new_c, _ = class_centroids(incoming["embeddings"], incoming["labels"], original_new)
    if expected_frame is not None:
        recomputed = score_rcm(test["embeddings"], test["labels"], old_c, np.array(old_ids), new_c, np.array(active_new))
        for name in ("rcm", "incoming_similarity", "own_similarity"):
            require(np.allclose(recomputed[name], expected_frame[name], atol=2e-6, rtol=2e-6), f"Training-centroid score reproduction failed: {name}")
        inverse = manifest["active_id_to_cwe"]
        require([inverse[str(int(c))] for c in recomputed["predicted_culprit"]] == expected_frame.predicted_culprit_cwe.tolist(), "Recomputed culprit mismatch")
    train = _normalize(np.concatenate([old["embeddings"], incoming["embeddings"]]))
    require(min(train.shape) >= 2, "PCA requires at least two training rows/dimensions")
    print(f"Fit shared PCA once: {train.shape[0]} training rows, {train.shape[1]} dimensions, seed={seed}", flush=True)
    pca = PCA(n_components=2, svd_solver="full", random_state=seed).fit(train)
    require(np.isfinite(pca.explained_variance_ratio_).all(), "Degenerate training PCA")
    test_index = {str(c): i for i, c in enumerate(test["ids"])}
    ids = sorted(eligible_ids)
    coords = pca.transform(_normalize(test["embeddings"][[test_index[c] for c in ids]]))
    tests = pd.DataFrame(dict(cve_id=ids, x=coords[:, 0], y=coords[:, 1]))
    centers = pca.transform(_normalize(np.concatenate([old_c, new_c])))
    centroids = pd.DataFrame(dict(cwe_id=manifest["old_cwes"] + manifest["incoming_cwes"],
                                 group=["old"] * len(old_c) + ["incoming"] * len(new_c),
                                 x=centers[:, 0], y=centers[:, 1]))
    settings = dict(method="PCA", svd_solver="full", projection_seed=seed,
                    input="frozen_v0_final_hidden_state_cls", fit="L2-normalized old and selected incoming TRAINING embeddings only",
                    centroid_rule="mean original training embeddings, then L2 normalize, then transform",
                    explained_variance_ratio=pca.explained_variance_ratio_.tolist(),
                    components=pca.components_.tolist(), mean=pca.mean_.tolist(),
                    training_ids=old["ids"].tolist() + incoming["ids"].tolist(),
                    note="Projected pre-update geometry; 2D distances approximate original geometry. No V0-to-V1 movement. All similarities use original dimensions; overlap is not causal evidence.")
    return tests, centroids, settings


def strategy_change_table(decomposition):
    """Symmetric, exact between-strategy decomposition, paired within seed.

    D_t-D_r = sum((w_t-w_r)*(d_t+d_r)/2 + (d_t-d_r)*(w_t+w_r)/2).
    Zero subtype denominators leave this attribution undefined (not imputed).
    """
    rows = []
    for target in STRATEGIES[1:]:
        for seed in sorted(decomposition.seed.unique()):
            a = decomposition.loc[(decomposition.strategy == STRATEGIES[0]) & (decomposition.seed == seed)].set_index("subtype")
            b = decomposition.loc[(decomposition.strategy == target) & (decomposition.seed == seed)].set_index("subtype")
            if set(a.index) != set(TYPES) or set(b.index) != set(TYPES):
                continue
            defined = a.subtype_recall_difference_pp.notna().all() and b.subtype_recall_difference_pp.notna().all()
            mixture = within = None
            if defined:
                mixture = float(((b.subtype_share - a.subtype_share) * (b.subtype_recall_difference_pp + a.subtype_recall_difference_pp) / 2).sum())
                within = float(((b.subtype_recall_difference_pp - a.subtype_recall_difference_pp) * (b.subtype_share + a.subtype_share) / 2).sum())
            change = (float(b.weighted_difference_pp.sum() - a.weighted_difference_pp.sum())
                      if a.weighted_difference_pp.notna().all() and b.weighted_difference_pp.notna().all() else None)
            if defined:
                require(np.isclose(change, mixture + within, atol=1e-10, rtol=0), "Between-strategy decomposition failed")
            rows.append(dict(strategy=target, seed=int(seed), advantage_change_pp=change,
                             mixture_effect_pp=mixture, within_type_effect_pp=within,
                             undefined_reason=None if defined else "Absent subtype/run regressions: symmetric attribution undefined; total change retained"))
    return pd.DataFrame(rows, columns=["strategy", "seed", "advantage_change_pp", "mixture_effect_pp", "within_type_effect_pp", "undefined_reason"])
