"""Drift: PSI per feature on weekly windows vs the reference, and the alert rule."""
import numpy as np
import pandas as pd

from fleet.config import ALERT_WINDOWS, PSI_ACT, PSI_WARN


def psi(ref, cur, bins=10):
    """Population Stability Index of one numeric feature (missing values ignored)."""
    ref = pd.Series(ref, dtype=float).dropna().to_numpy()
    cur = pd.Series(cur, dtype=float).dropna().to_numpy()
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        edges = np.array([ref.min(), ref.min()])
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def alert(psi_history, warn=PSI_WARN, act=PSI_ACT, windows=ALERT_WINDOWS):
    """ACT if the last `windows` values are ALL >= act; WARN if all >= warn; else ok."""
    last = [v for v in psi_history if not np.isnan(v)][-windows:]
    if len(last) == windows and all(v >= act for v in last):
        return "ACT"
    if len(last) == windows and all(v >= warn for v in last):
        return "WARN"
    return "OK"


def weekly_psi(reference, current, features):
    """PSI of each feature for each ISO week of `current` (weeks with < 200 rows are skipped)."""
    weeks = current["date"].dt.to_period("W-SUN")
    rows = []
    for wk, part in current.groupby(weeks):
        if len(part) < 200:
            continue
        row = {"week": str(wk.start_time.date())}
        for f in features:
            row[f] = round(psi(reference[f], part[f]), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def drift_status(table, features):
    """Apply the alert rule to every feature. Overall status = worst feature status."""
    per = {f: alert(table[f].tolist()) for f in features} if len(table) else {f: "OK" for f in features}
    order = {"OK": 0, "WARN": 1, "ACT": 2}
    overall = max(per.values(), key=lambda s: order[s]) if per else "OK"
    return overall, per
