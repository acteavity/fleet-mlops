"""Row-level cleaning rules. Each rule is listed in the README ("Cleaning rules") and tested.

Cross-row rules (odometer glitches) live in features.py because they must look only at the past.
"""
import numpy as np
import pandas as pd

from fleet.config import SENTINELS, TELEMETRY_REQUIRED, VALID_RANGES

DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d", "%d-%m-%Y", "%m-%d-%Y", "%d.%m.%Y", "%Y%m%d"]
NUMERIC_TELEMETRY = [c for c in TELEMETRY_REQUIRED if c not in ("date", "vehicle_id", "last_service_date")]


def normalise_vehicle_id(s):
    """' v-007 ', 'V007', 'v7' -> 'V007'. Anything without digits becomes NaN."""
    digits = s.astype("string").str.extract(r"(\d+)", expand=False)
    number = pd.to_numeric(digits, errors="coerce").astype("Int64")      # 'V0007' -> 7
    out = "V" + number.astype("string").str.zfill(3)
    return out.where(digits.notna(), other=pd.NA)


def parse_dates(s, month=None):
    """Try several formats and keep the one that parses the most values (and, if `month`
    is given, puts the most values inside that month). Unparseable values become NaT."""
    s = s.astype("string").str.strip()
    best, best_score = None, -1
    for fmt in DATE_FORMATS:
        d = pd.to_datetime(s, format=fmt, errors="coerce")
        score = d.notna().mean()
        if month is not None:
            score += (d.dt.strftime("%Y-%m") == month).mean()
        if score > best_score:
            best, best_score = d, score
    return best


def clean_telemetry(df, month=None):
    """Return (clean telemetry, stats dict). Does not modify the input."""
    stats = {"rows_in": int(len(df))}
    df = df.copy()
    df["vehicle_id"] = normalise_vehicle_id(df["vehicle_id"])
    df["date"] = parse_dates(df["date"], month)
    df["last_service_date"] = parse_dates(df["last_service_date"]) if "last_service_date" in df else pd.NaT
    for c in NUMERIC_TELEMETRY:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)

    stats["exact_duplicates"] = int(df.duplicated().sum())
    df = df.drop_duplicates()

    sentinel_count = 0
    for col, values in SENTINELS.items():
        if col in df.columns:
            mask = df[col].isin(values)
            sentinel_count += int(mask.sum())
            df.loc[mask, col] = np.nan
    stats["sentinels_to_missing"] = sentinel_count

    out_of_range = 0
    for col, (lo, hi) in VALID_RANGES.items():
        if col in df.columns:
            mask = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
            out_of_range += int(mask.sum())
            df.loc[mask, col] = np.nan
    stats["out_of_range_to_missing"] = out_of_range

    bad_key = df["vehicle_id"].isna() | df["date"].isna()
    stats["dropped_bad_key"] = int(bad_key.sum())
    df = df[~bad_key]

    # Same vehicle and day reported twice with different values (e.g. two firmware versions):
    # keep the last row, which the feed sends as the correction.
    stats["duplicate_keys"] = int(df.duplicated(["vehicle_id", "date"]).sum())
    df = df.drop_duplicates(["vehicle_id", "date"], keep="last")

    df = df.sort_values(["vehicle_id", "date"]).reset_index(drop=True)
    stats["rows_out"] = int(len(df))
    return df, stats


def drop_resent_rows(tel, stored_keys, month):
    """A batch may re-send days from the previous month that we already stored (September 2025
    re-sent 27-31 August). Rows dated BEFORE the batch month whose (vehicle_id, date) is already
    stored are dropped. Earlier-month rows we have never seen are kept, so validation still fails."""
    if stored_keys is None or month is None or tel.empty:
        return tel, 0
    old = tel["date"].dt.strftime("%Y-%m") < month
    seen = pd.MultiIndex.from_arrays([tel["vehicle_id"], tel["date"]]).isin(stored_keys)
    drop = old & seen
    return tel[~drop].reset_index(drop=True), int(drop.sum())


def clean_repairs(df, month=None):
    stats = {"rows_in": int(len(df))}
    df = df.copy()
    df["vehicle_id"] = normalise_vehicle_id(df["vehicle_id"])
    df["repair_date"] = parse_dates(df["repair_date"], month)
    df["repair_type"] = df["repair_type"].astype("string").str.strip().str.lower()
    planned = df["planned"].astype("string").str.strip().str.upper()
    df["planned"] = planned.replace({"YES": "Y", "TRUE": "Y", "1": "Y", "NO": "N", "FALSE": "N", "0": "N"})
    for c in ("cost_usd", "downtime_days"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    stats["exact_duplicates"] = int(df.duplicated().sum())
    df = df.drop_duplicates()
    stats["duplicate_repair_ids"] = int(df.duplicated("repair_id").sum())
    df = df.drop_duplicates("repair_id", keep="last")
    bad = df["vehicle_id"].isna() | df["repair_date"].isna()
    stats["dropped_bad_key"] = int(bad.sum())
    df = df[~bad].sort_values(["repair_date", "repair_id"]).reset_index(drop=True)
    stats["rows_out"] = int(len(df))
    return df, stats


def clean_vehicles(df):
    df = df.copy()
    df["vehicle_id"] = normalise_vehicle_id(df["vehicle_id"])
    df["model_year"] = pd.to_numeric(df["model_year"], errors="coerce")
    for c in ("vehicle_type", "make", "depot", "fuel_type"):
        df[c] = df[c].astype("string").str.strip().str.lower()
    return df.drop_duplicates("vehicle_id").reset_index(drop=True)
