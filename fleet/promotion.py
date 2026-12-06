"""The promotion rules. Written in DECISION_RULES.md before any comparison was run."""
from fleet.config import BASELINE_MIN_GAIN, PROMOTE_MIN_AUC_GAIN


def pick_first_champion(cv_gains, cv_means, min_gain=BASELINE_MIN_GAIN):
    """Rule A (first champion). A candidate qualifies if its mean paired CV AUC gain over the
    baseline is >= min_gain AND the 95% interval of that gain is above 0. Among qualifiers pick
    the highest mean CV AUC; if two are within 0.005, pick the simpler one (logreg).
    If none qualifies, the baseline is the champion.
    cv_gains: {name: paired_gain dict vs baseline}; cv_means: {name: mean CV AUC}."""
    ok = [n for n, g in cv_gains.items() if g["mean"] >= min_gain - 1e-12 and g["low"] > 0]
    if not ok:
        return "baseline", "no candidate beat the baseline by the required margin"
    best = max(ok, key=lambda n: cv_means[n])
    if best != "logreg" and "logreg" in ok and cv_means[best] - cv_means["logreg"] < 0.005:
        best = "logreg"
        return best, "simpler model kept: within 0.005 AUC of the best"
    return best, f"highest mean CV AUC among candidates that beat the baseline by >= {min_gain}"


def should_promote(champion_auc, challenger_auc, brier_diff, min_gain=PROMOTE_MIN_AUC_GAIN):
    """Rule B (challenger vs champion, scored on the SAME newly labelled rows that neither model
    trained on). Promote only if BOTH:
      1. challenger AUC - champion AUC >= min_gain (0.01), and
      2. the 95% interval of the paired Brier difference (challenger - champion) is below 0.
    Returns (bool, reason)."""
    gain = challenger_auc - champion_auc
    if gain < min_gain - 1e-12:
        return False, f"AUC gain {gain:+.4f} < {min_gain}"
    if brier_diff["high"] >= 0:
        return False, f"AUC gain {gain:+.4f} ok, but Brier difference interval upper {brier_diff['high']:+.5f} is not below 0"
    return True, f"AUC gain {gain:+.4f} >= {min_gain} and Brier interval below 0"
