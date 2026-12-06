"""The target: an UNPLANNED repair dated 1..14 days AFTER the telemetry row.

Rows whose 14-day window reaches past the last repair date we have are UNLABELLED
(their outcome is not known yet). They are never used for training or evaluation.
"""
import numpy as np
import pandas as pd

from fleet.config import HORIZON_DAYS


def label_cutoff(repairs_end):
    """Last telemetry date whose full 14-day window is covered by the repair log.
    repairs_end = last day covered by the repair files (end of the newest month)."""
    return pd.Timestamp(repairs_end) - pd.Timedelta(days=HORIZON_DAYS)


def month_end(month):
    return (pd.Period(month, freq="M").end_time).normalize()


def make_labels(telemetry, repairs, repairs_end, horizon=HORIZON_DAYS):
    """Return a Series aligned with telemetry.index: 1, 0, or NaN (unlabelled)."""
    unplanned = repairs.loc[repairs["planned"] == "N", ["vehicle_id", "repair_date"]]
    keys = telemetry[["vehicle_id", "date"]].reset_index()
    m = keys.merge(unplanned, on="vehicle_id", how="left")
    hit = (m["repair_date"] > m["date"]) & (m["repair_date"] <= m["date"] + pd.Timedelta(days=horizon))
    y = hit.groupby(m["index"]).any().astype(float)
    y = y.reindex(telemetry.index)
    y[telemetry["date"] > label_cutoff(repairs_end)] = np.nan
    return y
