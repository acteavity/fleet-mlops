"""Evaluation: repeated grouped CV (paired), time holdout, and paired comparison on the same rows."""
import numpy as np
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from fleet.config import CV_REPEATS, CV_SPLITS, RANDOM_STATE


def metrics(y, p, k_share=0.10):
    """AUC, PR-AUC, Brier, and precision/recall when maintenance services the top 10% of rows."""
    y, p = np.asarray(y), np.asarray(p)
    k = max(1, int(len(p) * k_share))
    top = np.argsort(-p)[:k]
    return {
        "auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "precision_top10": float(y[top].mean()),
        "recall_top10": float(y[top].sum() / max(y.sum(), 1)),
        "positive_rate": float(y.mean()),
        "n": int(len(y)),
    }


def repeated_group_cv(pipelines, X, y, groups, splits=CV_SPLITS, repeats=CV_REPEATS):
    """Every model is scored on the SAME folds. Folds are grouped by vehicle, so one vehicle's
    rows are never in train and test at once. Returns {name: [auc per fold]}."""
    rng = np.random.default_rng(RANDOM_STATE)
    uniq = np.unique(groups)
    scores = {name: [] for name in pipelines}
    for _ in range(repeats):
        # reshuffle which vehicles go together, so each repeat gives different folds
        perm = dict(zip(uniq, rng.permutation(len(uniq))))
        g = np.array([perm[v] for v in groups])
        for tr, te in GroupKFold(n_splits=splits).split(X, y, g):
            for name, pipe in pipelines.items():
                m = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
                scores[name].append(float(roc_auc_score(y.iloc[te], m.predict_proba(X.iloc[te])[:, 1])))
    return scores


def paired_gain(a_scores, b_scores):
    """Mean of (b - a) over the same folds, with a 95% t-interval. Positive = b is better.
    Note: CV folds overlap, so this interval is a little optimistic (said in the README)."""
    d = np.asarray(b_scores) - np.asarray(a_scores)
    se = d.std(ddof=1) / np.sqrt(len(d))
    t = stats.t.ppf(0.975, len(d) - 1)
    return {"mean": float(d.mean()), "low": float(d.mean() - t * se), "high": float(d.mean() + t * se),
            "folds_b_better": int((d > 0).sum()), "folds": int(len(d))}


def paired_brier(champion_p, challenger_p, y):
    """Per-row Brier error, challenger minus champion, on the same rows. Negative = challenger better."""
    y = np.asarray(y, dtype=float)
    d = (np.asarray(challenger_p) - y) ** 2 - (np.asarray(champion_p) - y) ** 2
    se = d.std(ddof=1) / np.sqrt(len(d))
    return {"mean": float(d.mean()), "low": float(d.mean() - 1.96 * se), "high": float(d.mean() + 1.96 * se)}


def bootstrap_auc_diff(champion_p, challenger_p, y, n=500, seed=RANDOM_STATE):
    """Paired bootstrap of AUC(challenger) - AUC(champion) on the same rows."""
    rng = np.random.default_rng(seed)
    y, a, b = np.asarray(y), np.asarray(champion_p), np.asarray(challenger_p)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
    diffs = np.array(diffs)
    return {"mean": float(diffs.mean()), "low": float(np.quantile(diffs, 0.025)),
            "high": float(np.quantile(diffs, 0.975))}
