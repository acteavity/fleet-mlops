"""Score raw telemetry rows with the champion. Used by the API AND by batch scoring, so both
paths run exactly the same cleaning -> features -> pipeline code (no train/serve skew)."""
import pandas as pd

from fleet.clean import clean_telemetry
from fleet.features import FEATURES, build_features

HISTORY_DAYS = 35   # enough past rows for the 28-day rolling features


def score_rows(model, rows, data):
    """rows: DataFrame of raw telemetry (one or many). data: the current dataset version
    (telemetry, repairs, vehicles). Returns rows' keys with a 'probability' column."""
    new, _ = clean_telemetry(rows)
    if new.empty:
        raise ValueError("no valid rows to score (bad vehicle id or date)")
    known = set(data["vehicles"]["vehicle_id"])
    unknown = sorted(set(new["vehicle_id"]) - known)
    if unknown:
        raise KeyError(f"unknown vehicle_id(s): {unknown}")
    hist = data["telemetry"]
    start = new["date"].min() - pd.Timedelta(days=HISTORY_DAYS)
    hist = hist[hist["vehicle_id"].isin(new["vehicle_id"]) & (hist["date"] >= start)]
    # a new row replaces a stored row with the same key
    hist = hist.merge(new[["vehicle_id", "date"]], on=["vehicle_id", "date"], how="left", indicator=True)
    hist = hist[hist["_merge"] == "left_only"].drop(columns="_merge")
    both = pd.concat([hist, new], ignore_index=True)
    feats = build_features(both, data["repairs"], data["vehicles"])
    out = new[["vehicle_id", "date"]].merge(feats, on=["vehicle_id", "date"], how="left")
    out["probability"] = model.predict_proba(out[FEATURES])[:, 1]
    return out[["vehicle_id", "date", "probability"]]
