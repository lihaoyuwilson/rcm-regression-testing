"""Phase 5: flips, predictors, metrics, plots. Phase 6: --aggregate across seeds."""

from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from utils import REPO_ROOT, add_quick_arg, load_config, load_json, log, save_json, seed_dir, set_seed

PREDICTOR_NAMES = ["margin_risk", "feat_sim_new", "clip_relmargin", "feat_relmargin", "random"]
# clip_sim_new is computed in compute_predictors() (code kept for provenance) but excluded from
# every evaluation (AUROC/AP, incremental value, prioritization, figures, go/no-go) per request.
EXCLUDED_FROM_EVAL = {"clip_sim_new"}


# ── Small helpers ────────────────────────────────────────────────────────────

def l2norm_rows(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return x / norm


def cosine_sim_to_centroids(x: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    return l2norm_rows(x) @ l2norm_rows(centroids).T


def class_centroids(embeddings: np.ndarray, labels: np.ndarray, classes: list[int]) -> np.ndarray:
    out = np.zeros((len(classes), embeddings.shape[1]), dtype=np.float32)
    for i, c in enumerate(classes):
        out[i] = embeddings[labels == c].mean(axis=0)
    return out


def bootstrap_ci(values: np.ndarray, n_boot: int, rng: np.random.RandomState, metric_fn) -> tuple:
    """metric_fn(indices) -> float; returns (point, (lo, hi)) over n_boot resamples of `values`-length indices."""
    n = len(values)
    raw_point = metric_fn(np.arange(n))
    point = None if raw_point is None else float(raw_point)
    boots = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        v = metric_fn(idx)
        if v is not None:
            boots.append(v)
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (float("nan"), float("nan")))
    return point, (float(lo), float(hi))


# ── Predictors ────────────────────────────────────────────────────────────

def compute_predictors(art: dict, seed: int) -> dict:
    new_classes = sorted(np.unique(art["y_newtrain"]).tolist())
    new_clip_centroids = class_centroids(art["clip_emb_newtrain"], art["y_newtrain"], new_classes)
    new_feat_centroids = class_centroids(art["feat_old_newtrain"], art["y_newtrain"], new_classes)

    clip_sim_matrix = cosine_sim_to_centroids(art["clip_emb"], new_clip_centroids)      # (N, 10)
    feat_sim_matrix = cosine_sim_to_centroids(art["feat_old"], new_feat_centroids)       # (N, 10)
    clip_sim_new = clip_sim_matrix.max(axis=1)
    feat_sim_new = feat_sim_matrix.max(axis=1)

    own_clip_sim_matrix = cosine_sim_to_centroids(art["clip_emb"], art["old_class_centroids_clip"])
    own_feat_sim_matrix = cosine_sim_to_centroids(art["feat_old"], art["old_class_centroids_feat"])
    n = len(art["y_true"])
    own_clip_sim = own_clip_sim_matrix[np.arange(n), art["y_true"]]
    own_feat_sim = own_feat_sim_matrix[np.arange(n), art["y_true"]]

    rng = np.random.RandomState(seed)
    predictors = {
        "margin_risk": 1.0 - art["softmax_margin_old"],
        "clip_sim_new": clip_sim_new,
        "feat_sim_new": feat_sim_new,
        "clip_relmargin": clip_sim_new - own_clip_sim,
        "feat_relmargin": feat_sim_new - own_feat_sim,
        "random": rng.uniform(size=n),
    }
    extra = {"new_clip_centroids": new_clip_centroids, "new_feat_centroids": new_feat_centroids,
             "new_classes": new_classes}
    return predictors, extra


# ── Metric 1: AUROC / AP per predictor, bootstrap CI ─────────────────────────

def metric_auroc_ap(predictors: dict, neg_flip_pop: np.ndarray, n_boot: int, seed: int) -> dict:
    rng = np.random.RandomState(seed)
    out = {}
    for name, scores in predictors.items():
        def auroc_fn(idx, y=neg_flip_pop, s=scores):
            yb = y[idx]
            return roc_auc_score(yb, s[idx]) if len(np.unique(yb)) > 1 else None
        def ap_fn(idx, y=neg_flip_pop, s=scores):
            yb = y[idx]
            return average_precision_score(yb, s[idx]) if len(np.unique(yb)) > 1 else None
        auroc_point, auroc_ci = bootstrap_ci(scores, n_boot, rng, auroc_fn)
        ap_point, ap_ci = bootstrap_ci(scores, n_boot, rng, ap_fn)
        out[name] = {"auroc": auroc_point, "auroc_ci95": list(auroc_ci),
                     "ap": ap_point, "ap_ci95": list(ap_ci)}
    return out


# ── Metric 2: incremental value over margin_risk ─────────────────────────────

def metric_incremental_value(predictors: dict, neg_flip_pop: np.ndarray, cv_folds: int,
                             n_boot: int, seed: int) -> dict:
    y = neg_flip_pop
    minority_count = int(np.bincount(y.astype(int)).min()) if len(np.unique(y)) > 1 else 0
    if minority_count < 2:
        log("  (incremental value: fewer than 2 samples in the minority class — skipping CV, reporting None)")
        return {"cv_folds": None, "model_a_auroc": None, "model_b_auroc": None,
                "diff": None, "diff_ci95": [None, None]}
    X_A = predictors["margin_risk"].reshape(-1, 1)
    X_B = np.stack([predictors["margin_risk"], predictors["feat_sim_new"]], axis=1)

    n_splits = max(2, min(cv_folds, minority_count))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    oof_A = cross_val_predict(LogisticRegression(max_iter=1000), X_A, y, cv=skf, method="predict_proba")[:, 1]
    oof_B = cross_val_predict(LogisticRegression(max_iter=1000), X_B, y, cv=skf, method="predict_proba")[:, 1]

    auroc_A = roc_auc_score(y, oof_A)
    auroc_B = roc_auc_score(y, oof_B)

    rng = np.random.RandomState(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(roc_auc_score(yb, oof_B[idx]) - roc_auc_score(yb, oof_A[idx]))
    lo, hi = (np.percentile(diffs, [2.5, 97.5]) if diffs else (float("nan"), float("nan")))

    return {
        "cv_folds": n_splits,
        "model_a_auroc": float(auroc_A),
        "model_b_auroc": float(auroc_B),
        "diff": float(auroc_B - auroc_A),
        "diff_ci95": [float(lo), float(hi)],
    }


# ── Metric 3: class-level ─────────────────────────────────────────────────

def metric_class_level(art: dict, split: dict, extra: dict) -> dict:
    y_true, pred_old, pred_new = art["y_true"], art["pred_old"], art["pred_new"]
    old_fine = split["old_fine"]
    fine_to_coarse = {int(k): v for k, v in split["fine_to_coarse"].items()}
    heldout = set(split["heldout_superclasses"])

    n_old = 90
    acc_before = np.zeros(n_old)
    acc_after = np.zeros(n_old)
    for c in range(n_old):
        mask = y_true == c
        acc_before[c] = (pred_old[mask] == c).mean() if mask.any() else np.nan
        acc_after[c] = (pred_new[mask] == c).mean() if mask.any() else np.nan
    drop = acc_before - acc_after

    old_centroids_norm = l2norm_rows(art["old_class_centroids_clip"])
    new_centroids_norm = l2norm_rows(extra["new_clip_centroids"])
    class_sim_matrix = old_centroids_norm @ new_centroids_norm.T
    max_sim = class_sim_matrix.max(axis=1)

    same_superclass = np.array([fine_to_coarse[old_fine[c]] in heldout for c in range(n_old)])

    valid = ~np.isnan(drop)
    rho, pval = stats.spearmanr(max_sim[valid], drop[valid])

    same_drop = drop[valid & same_superclass]
    other_drop = drop[valid & ~same_superclass]
    if len(same_drop) > 0 and len(other_drop) > 0:
        u_stat, u_pval = stats.mannwhitneyu(same_drop, other_drop, alternative="two-sided")
    else:
        u_stat, u_pval = float("nan"), float("nan")

    return {
        "spearman_rho": float(rho), "spearman_pvalue": float(pval),
        "same_superclass_mean_drop": float(same_drop.mean()) if len(same_drop) else None,
        "other_mean_drop": float(other_drop.mean()) if len(other_drop) else None,
        "mannwhitney_u": float(u_stat), "mannwhitney_pvalue": float(u_pval),
        "_per_class": {"drop": drop.tolist(), "max_sim": max_sim.tolist(), "same_superclass": same_superclass.tolist()},
    }


# ── Metric 4: prioritization / recall@k ──────────────────────────────────────

def recall_at_k_curve(scores: np.ndarray, neg_flip_pop: np.ndarray, percents: list[int]) -> dict:
    n = len(scores)
    order = np.argsort(-scores)
    sorted_flip = neg_flip_pop[order]
    cum_flips = np.cumsum(sorted_flip)
    total_flips = neg_flip_pop.sum()

    def recall_at(k_count):
        return float(cum_flips[k_count - 1] / total_flips) if total_flips > 0 and k_count > 0 else 0.0

    recall_by_pct = {k: recall_at(max(1, round(k / 100 * n))) for k in percents}

    grid = np.arange(0, 101)
    recall_grid = [0.0] + [recall_at(round(k / 100 * n)) for k in grid[1:]]
    area = float(np.trapezoid(recall_grid, grid / 100.0))
    return {"recall_at_pct": recall_by_pct, "apfd_area": area, "_curve": recall_grid}


def metric_prioritization(predictors: dict, neg_flip_pop: np.ndarray, percents: list[int],
                          n_random: int, seed: int) -> dict:
    out = {name: recall_at_k_curve(scores, neg_flip_pop, percents) for name, scores in predictors.items()}

    rng = np.random.RandomState(seed + 999)
    n = len(neg_flip_pop)
    curves = []
    for _ in range(n_random):
        rand_scores = rng.uniform(size=n)
        curves.append(recall_at_k_curve(rand_scores, neg_flip_pop, percents)["_curve"])
    mean_curve = np.mean(curves, axis=0)
    grid = np.arange(0, 101) / 100.0
    out["random_baseline"] = {
        "recall_at_pct": {k: float(mean_curve[k]) for k in percents},
        "apfd_area": float(np.trapezoid(mean_curve, grid)),
        "_curve": mean_curve.tolist(),
    }
    return out


# ── Metric 4b: pre-registered confirmatory check ──────────────────────────────
# feat_relmargin recall@10% > margin_risk recall@10%, CI of the difference excludes 0.
# Pre-registered after feat_relmargin's recall@k advantage was noticed post-hoc on seeds
# 0-2; this must be evaluated on seeds not used to discover the pattern (3, 4, 5) to count
# as a confirmatory test rather than another post-hoc observation.

def metric_prereg_feat_relmargin_recall10(predictors: dict, neg_flip_pop: np.ndarray,
                                          n_boot: int, seed: int) -> dict:
    def recall10(scores, y):
        n = len(y)
        k = max(1, round(0.10 * n))
        top = np.argsort(-scores)[:k]
        total = y.sum()
        return float(y[top].sum() / total) if total > 0 else None

    margin_scores, feat_scores = predictors["margin_risk"], predictors["feat_relmargin"]
    point_margin = recall10(margin_scores, neg_flip_pop)
    point_feat = recall10(feat_scores, neg_flip_pop)
    diff_point = (point_feat - point_margin) if (point_margin is not None and point_feat is not None) else None

    rng = np.random.RandomState(seed)
    n = len(neg_flip_pop)
    diffs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yb = neg_flip_pop[idx]
        rm = recall10(margin_scores[idx], yb)
        rf = recall10(feat_scores[idx], yb)
        if rm is not None and rf is not None:
            diffs.append(rf - rm)
    lo, hi = (np.percentile(diffs, [2.5, 97.5]) if diffs else (float("nan"), float("nan")))

    return {
        "margin_risk_recall10": point_margin,
        "feat_relmargin_recall10": point_feat,
        "diff": diff_point,
        "diff_ci95": [float(lo), float(hi)],
    }


# ── Metric 5 (optional, RQ2): epoch-margin erosion lead time ─────────────────

def metric_rq2(out_dir, y_true: np.ndarray, correct_old: np.ndarray) -> dict | None:
    track_path = out_dir / "epoch_track.npz"
    if not track_path.exists():
        return None
    d = np.load(track_path)
    margins, preds, labels = d["margins"], d["preds"], d["labels"]  # [epochs+1, N], [epochs+1, N], [N]
    n_epochs = margins.shape[0] - 1

    baseline_correct = preds[0] == labels
    final_wrong = preds[-1] != labels
    eligible = baseline_correct & final_wrong  # eventually flips

    lead_times = []
    for i in np.where(eligible)[0]:
        m0 = margins[0, i]
        half = 0.5 * m0
        epoch_half = next((e for e in range(1, n_epochs + 1) if margins[e, i] < half), None)
        epoch_flip = next((e for e in range(1, n_epochs + 1) if preds[e, i] != labels[i]), None)
        if epoch_half is not None and epoch_flip is not None:
            lead_times.append(epoch_flip - epoch_half)

    margin_drop_epoch1 = margins[0] - margins[1] if n_epochs >= 1 else None
    auroc_drop1 = None
    if margin_drop_epoch1 is not None and baseline_correct.any():
        y_final_flip = (baseline_correct & final_wrong)[baseline_correct]
        score = margin_drop_epoch1[baseline_correct]
        if len(np.unique(y_final_flip)) > 1:
            auroc_drop1 = float(roc_auc_score(y_final_flip, score))

    return {
        "n_eventually_flip": int(eligible.sum()),
        "n_with_valid_lead_time": len(lead_times),
        "median_lead_time_epochs": float(np.median(lead_times)) if lead_times else None,
        "auroc_margin_drop_epoch1_predicts_final_flip": auroc_drop1,
    }


# ── Figures ──────────────────────────────────────────────────────────────

def make_figures(predictors: dict, neg_flip_pop: np.ndarray, class_level: dict,
                 percents: list[int], prioritization: dict, fig_dir) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ROC curves
    plt.figure(figsize=(6, 6))
    for name, scores in predictors.items():
        if len(np.unique(neg_flip_pop)) > 1:
            fpr, tpr, _ = roc_curve(neg_flip_pop, scores)
            plt.plot(fpr, tpr, label=name)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.3)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC: predicting negative flips"); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(fig_dir / "roc_curves.png", dpi=130); plt.close()

    # recall@k curves
    plt.figure(figsize=(6, 6))
    grid = np.arange(0, 101)
    for name in list(predictors.keys()) + ["random_baseline"]:
        plt.plot(grid, prioritization[name]["_curve"], label=name)
    plt.xlabel("% inspected (ranked by score)"); plt.ylabel("Recall of negative flips")
    plt.title("Prioritization: recall@k"); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(fig_dir / "recall_at_k.png", dpi=130); plt.close()

    # class-level scatter
    drop = np.array(class_level["_per_class"]["drop"])
    max_sim = np.array(class_level["_per_class"]["max_sim"])
    same = np.array(class_level["_per_class"]["same_superclass"])
    plt.figure(figsize=(6, 6))
    plt.scatter(max_sim[same], drop[same], label="shares superclass with a new class", alpha=0.7)
    plt.scatter(max_sim[~same], drop[~same], label="other", alpha=0.7)
    plt.xlabel("Max CLIP-centroid similarity to a new class"); plt.ylabel("Accuracy drop (before - after)")
    plt.title("Class-level: similarity vs. forgetting"); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(fig_dir / "class_scatter.png", dpi=130); plt.close()

    # histogram of feat_sim_new, flipped vs non-flipped
    plt.figure(figsize=(6, 6))
    feat_sim_new = predictors["feat_sim_new"]
    plt.hist(feat_sim_new[neg_flip_pop.astype(bool)], bins=30, alpha=0.6, density=True, label="flipped")
    plt.hist(feat_sim_new[~neg_flip_pop.astype(bool)], bins=30, alpha=0.6, density=True, label="not flipped")
    plt.xlabel("feat_sim_new"); plt.ylabel("density")
    plt.title("feat_sim_new: flipped vs. not flipped"); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(fig_dir / "feat_sim_hist.png", dpi=130); plt.close()


# ── Per-seed analysis ──────────────────────────────────────────────────────

def analyze_seed(cfg: dict, seed: int) -> dict:
    out_dir = seed_dir(cfg, seed)
    art = dict(np.load(out_dir / "artifacts.npz"))
    split = load_json(out_dir / "split.json")
    update_metrics_path = out_dir / "update_metrics.json"
    new_acc = load_json(update_metrics_path)["new_acc"] if update_metrics_path.exists() else None

    y_true, pred_old, pred_new = art["y_true"], art["pred_old"], art["pred_new"]
    correct_old = pred_old == y_true
    neg_flip = correct_old & (pred_new != y_true)

    n_old_test = len(y_true)
    old_acc_before = float(correct_old.mean())
    old_acc_after = float((pred_new == y_true).mean())
    nfr = float(neg_flip.sum() / n_old_test)

    log(f"[seed {seed}] old_acc_before={old_acc_before:.4f} old_acc_after={old_acc_after:.4f} NFR={nfr:.4f} "
        f"(n_old_test={n_old_test}, n_flips={int(neg_flip.sum())})")

    pop_mask = correct_old
    predictors_full, extra = compute_predictors(art, seed)
    predictors_pop = {k: v[pop_mask] for k, v in predictors_full.items() if k not in EXCLUDED_FROM_EVAL}
    neg_flip_pop = neg_flip[pop_mask]
    n_pop = int(pop_mask.sum())
    log(f"[seed {seed}] flip-prediction population (correct_old): {n_pop} samples, "
        f"{int(neg_flip_pop.sum())} eventually flip")

    acfg = cfg["analysis"]
    auroc_ap = metric_auroc_ap(predictors_pop, neg_flip_pop, acfg["n_bootstrap"], seed)
    incremental = metric_incremental_value(predictors_pop, neg_flip_pop, acfg["cv_folds"],
                                           acfg["n_bootstrap"], seed)
    class_level = metric_class_level(art, split, extra)
    prioritization = metric_prioritization(predictors_pop, neg_flip_pop, acfg["recall_at_k_percents"],
                                           acfg["n_random_rankings"], seed)
    prereg_feat_relmargin = metric_prereg_feat_relmargin_recall10(predictors_pop, neg_flip_pop,
                                                                   acfg["n_bootstrap"], seed)
    rq2 = metric_rq2(out_dir, y_true, correct_old)

    make_figures(predictors_pop, neg_flip_pop, class_level, acfg["recall_at_k_percents"],
                prioritization, out_dir / "figures")

    results = {
        "seed": seed,
        "n_old_test": n_old_test,
        "old_acc_before": old_acc_before,
        "old_acc_after": old_acc_after,
        "new_acc": new_acc,
        "negative_flip_rate": nfr,
        "flip_population_size": n_pop,
        "auroc_ap": auroc_ap,
        "incremental_value": incremental,
        "class_level": {k: v for k, v in class_level.items() if not k.startswith("_")},
        "prioritization": {k: {"recall_at_pct": v["recall_at_pct"], "apfd_area": v["apfd_area"]}
                           for k, v in prioritization.items()},
        "prereg_feat_relmargin_recall10": prereg_feat_relmargin,
        "rq2_epoch_tracking": rq2,
    }

    random_auroc = auroc_ap["random"]["auroc"]
    accept_random_ok = random_auroc is not None and 0.47 <= random_auroc <= 0.53
    accept_nfr_ok = 0.03 <= nfr <= 0.50
    log(f"[seed {seed}] Phase 5 acceptance: random_auroc~0.5: {accept_random_ok} "
        f"(={random_auroc}) | NFR in [3%,50%]: {accept_nfr_ok} (={nfr:.3f})")
    results["phase5_acceptance"] = {"random_auroc_ok": accept_random_ok, "nfr_ok": accept_nfr_ok}

    save_json(results, out_dir / "results.json")
    log(f"[seed {seed}] Saved {out_dir / 'results.json'} and figures/")
    return results


# ── Multi-seed aggregation (Phase 6) ─────────────────────────────────────────

def _fmt(mean, std):
    return f"{mean:.3f} ± {std:.3f}"


def aggregate(cfg: dict) -> None:
    seeds = cfg["seeds"]
    all_results = []
    for s in seeds:
        path = seed_dir(cfg, s) / "results.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing — run analyze.py for seed {s} first.")
        all_results.append(load_json(path))

    def _nan(v):
        return float("nan") if v is None else float(v)

    def collect(fn):
        vals = [_nan(fn(r)) for r in all_results]
        return float(np.nanmean(vals)), float(np.nanstd(vals))

    rows = []
    rows.append(("old_acc_before", *collect(lambda r: r["old_acc_before"])))
    rows.append(("old_acc_after", *collect(lambda r: r["old_acc_after"])))
    rows.append(("new_acc", *collect(lambda r: r["new_acc"])))
    rows.append(("negative_flip_rate", *collect(lambda r: r["negative_flip_rate"])))
    for name in PREDICTOR_NAMES:
        rows.append((f"auroc[{name}]", *collect(lambda r, n=name: r["auroc_ap"][n]["auroc"])))
    rows.append(("incremental_value.model_a_auroc", *collect(lambda r: r["incremental_value"]["model_a_auroc"])))
    rows.append(("incremental_value.model_b_auroc", *collect(lambda r: r["incremental_value"]["model_b_auroc"])))
    rows.append(("incremental_value.diff", *collect(lambda r: r["incremental_value"]["diff"])))
    rows.append(("class_level.spearman_rho", *collect(lambda r: r["class_level"]["spearman_rho"])))
    for name in ["margin_risk", "feat_sim_new", "feat_relmargin"]:
        rows.append((f"recall@10%[{name}]", *collect(lambda r, n=name: r["prioritization"][n]["recall_at_pct"]["10"]
                                                      if "10" in r["prioritization"][n]["recall_at_pct"]
                                                      else r["prioritization"][n]["recall_at_pct"].get(10))))

    best_embed_auroc = np.nanmean([_nan(r["auroc_ap"]["feat_sim_new"]["auroc"]) for r in all_results])
    ci_lo_feat = np.nanmean([_nan(r["auroc_ap"]["feat_sim_new"]["auroc_ci95"][0]) for r in all_results])
    signal_exists = not np.isnan(best_embed_auroc) and best_embed_auroc >= 0.65 and ci_lo_feat > 0.5

    diff_mean = np.nanmean([_nan(r["incremental_value"]["diff"]) for r in all_results])
    diff_ci_lo = np.nanmean([_nan(r["incremental_value"]["diff_ci95"][0]) for r in all_results])
    adds_beyond_margin = not np.isnan(diff_mean) and diff_mean >= 0.02 and diff_ci_lo > 0

    rho_mean = np.nanmean([_nan(r["class_level"]["spearman_rho"]) for r in all_results])
    pval_mean = np.nanmean([_nan(r["class_level"]["spearman_pvalue"]) for r in all_results])
    mw_pval_mean = np.nanmean([_nan(r["class_level"]["mannwhitney_pvalue"]) for r in all_results])
    class_level_holds = (not np.isnan(rho_mean) and not np.isnan(pval_mean) and rho_mean > 0.3 and pval_mean < 0.05) \
        or (not np.isnan(mw_pval_mean) and mw_pval_mean < 0.05)

    def recall10(name):
        vals = [_nan(r["prioritization"][name]["recall_at_pct"].get("10", r["prioritization"][name]["recall_at_pct"].get(10)))
                for r in all_results]
        return np.nanmean(vals)
    best_embed_recall10 = recall10("feat_sim_new")
    margin_recall10 = recall10("margin_risk")
    prioritization_helps = (not np.isnan(best_embed_recall10) and not np.isnan(margin_recall10)
                            and best_embed_recall10 > margin_recall10)

    prereg_diff_mean = np.nanmean([_nan(r["prereg_feat_relmargin_recall10"]["diff"]) for r in all_results])
    prereg_ci_lo = np.nanmean([_nan(r["prereg_feat_relmargin_recall10"]["diff_ci95"][0]) for r in all_results])
    prereg_confirmed = not np.isnan(prereg_diff_mean) and prereg_diff_mean > 0 and prereg_ci_lo > 0

    lines = [
        "# Multi-seed summary\n",
        f"Seeds: {seeds}\n",
        "## Key metrics (mean ± std across seeds)\n",
        "| Metric | Value |", "|---|---|",
    ]
    for name, mean, std in rows:
        lines.append(f"| {name} | {_fmt(mean, std)} |")

    lines += [
        "", "## Go / no-go criteria",
        "| Criterion | Result |", "|---|---|",
        f"| Signal exists (best embedding AUROC >= 0.65, CI excludes 0.5) | "
        f"{'PASS' if signal_exists else 'FAIL'} (best={best_embed_auroc:.3f}) |",
        f"| Adds beyond margin (model B - model A AUROC >= 0.02, CI excludes 0) | "
        f"{'PASS' if adds_beyond_margin else 'FAIL'} (diff={diff_mean:.3f}) |",
        f"| Class level holds (Spearman rho>0.3,p<0.05, or same-superclass drop significant) | "
        f"{'PASS' if class_level_holds else 'FAIL'} (rho={rho_mean:.3f}, p={pval_mean:.3f}, mw_p={mw_pval_mean:.3f}) |",
        f"| Prioritization helps (best embedding recall@10% > margin_risk recall@10%) | "
        f"{'PASS' if prioritization_helps else 'FAIL'} "
        f"(embed={best_embed_recall10:.3f}, margin={margin_recall10:.3f}) |",
        f"| [Pre-registered, confirmatory] feat_relmargin recall@10% > margin_risk recall@10%, CI excludes 0 | "
        f"{'PASS' if prereg_confirmed else 'FAIL'} "
        f"(diff={prereg_diff_mean:.3f}, ci_lo={prereg_ci_lo:.3f}) |",
        "",
        'If only the first criterion passes: "proximity is predictive but redundant with uncertainty."',
        "",
        "Note: clip_sim_new is excluded from all evaluations above (per request); the function "
        "that computes it is kept in compute_predictors() for provenance. The pre-registered row "
        "is only a valid confirmatory test when run on seeds that were NOT used to discover the "
        "feat_relmargin recall@k pattern (i.e. seeds 3, 4, 5 — not 0, 1, 2).",
    ]

    summary_path = REPO_ROOT / cfg["outputs_dir"] / "summary.md"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines) + "\n")
    log(f"Saved {summary_path}")


# ── CLI ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase 5/6: analysis, plots, multi-seed summary.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--aggregate", action="store_true", help="Phase 6: summarize all cfg['seeds'] into outputs/summary.md.")
    parser.add_argument("--seeds", default=None, help="Comma-separated seed list, overrides config.yaml's `seeds:` (used by the pipeline stage).")
    add_quick_arg(parser)
    args = parser.parse_args()

    cfg = load_config(args.config, quick=args.quick)
    if args.outputs_dir:
        cfg["outputs_dir"] = args.outputs_dir
    if args.seeds is not None:
        cfg["seeds"] = [int(s) for s in args.seeds.split(",")]

    if args.aggregate:
        aggregate(cfg)
        return

    seed = args.seed if args.seed is not None else cfg["seeds"][0]
    set_seed(seed)
    analyze_seed(cfg, seed)


if __name__ == "__main__":
    main()
