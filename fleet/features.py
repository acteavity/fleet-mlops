"""Point-in-time features + the ONE sklearn pipeline used for training and serving.

Rule: a feature for (vehicle, date) uses only that vehicle's rows dated <= date, and only
repairs dated strictly BEFORE date. Repairs after the date are the answer, never a feature.
Driver columns are removed at ingestion and are not features.
tests/test_unit.py::test_features_are_point_in_time checks this.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fleet.config import RANDOM_STATE

TODAY = ["km_today", "engine_hours_today", "idle_min", "avg_speed_kmh", "harsh_brake_count",
         "harsh_accel_count", "max_engine_temp_c", "min_oil_pressure_kpa", "min_battery_v",
         "min_tire_pressure_kpa", "fuel_l_per_100km", "active_fault_codes", "cargo_load_pct",
         "ambient_temp_c", "odometer_km"]
DERIVED = ["temp_over_ambient", "days_since_service", "km_since_service", "vehicle_age",
           "temp_mean_7d", "oil_mean_7d", "battery_mean_7d", "tire_mean_7d", "fuel_mean_7d",
           "fault_codes_max_7d", "harsh_events_7d", "km_7d",
           "temp_trend", "oil_trend", "battery_trend",
           "unplanned_90d", "days_since_unplanned"]
NUMERIC = TODAY + DERIVED
CATEGORICAL = ["vehicle_type", "make", "depot", "fuel_type"]
FEATURES = NUMERIC + CATEGORICAL
BASELINE_FEATURES = ["active_fault_codes", "days_since_service", "max_engine_temp_c"]
ODOMETER_JUMP_KM = 5000


def _fix_odometer(t):
    """An odometer reading more than 5,000 km away from the median of the vehicle's previous
    5 readings is a glitch: set it missing, then carry the last good reading forward (past only)."""
    g = t.groupby("vehicle_id")["odometer_km"]
    prev_med = g.transform(lambda s: s.shift(1).rolling(5, min_periods=1).median())
    bad = prev_med.notna() & ((t["odometer_km"] - prev_med).abs() > ODOMETER_JUMP_KM)
    t.loc[bad, "odometer_km"] = np.nan
    t["odometer_km"] = t.groupby("vehicle_id")["odometer_km"].ffill()
    return t


def _rolling(t, col, window, how):
    r = (t.set_index("date").groupby("vehicle_id")[col]
         .rolling(window, min_periods=1).agg(how))
    return r.to_numpy()   # t is sorted by (vehicle_id, date), the same order as r


def _repair_history(t, repairs):
    unplanned = repairs.loc[repairs["planned"] == "N"]
    by_vehicle = {v: np.sort(g["repair_date"].to_numpy(dtype="datetime64[ns]"))
                  for v, g in unplanned.groupby("vehicle_id")}
    count90 = np.zeros(len(t))
    days_since = np.full(len(t), 365.0)
    dates = t["date"].to_numpy(dtype="datetime64[ns]")
    vids = t["vehicle_id"].to_numpy()
    for v in np.unique(vids):
        idx = np.where(vids == v)[0]
        rd = by_vehicle.get(v)
        if rd is None or len(rd) == 0:
            continue
        d = dates[idx]
        before = np.searchsorted(rd, d, side="left")                       # repairs strictly before d
        before90 = np.searchsorted(rd, d - np.timedelta64(90, "D"), side="left")
        count90[idx] = before - before90
        has = before > 0
        last = rd[np.clip(before - 1, 0, None)]
        days = (d - last) / np.timedelta64(1, "D")
        days_since[idx] = np.where(has, np.minimum(days, 365.0), 365.0)
    return count90, days_since


def build_features(telemetry, repairs, vehicles):
    """telemetry: cleaned rows (any number of vehicles/days). Returns a frame with
    vehicle_id, date and every column in FEATURES, in the same row order as sorted telemetry."""
    t = telemetry.sort_values(["vehicle_id", "date"]).reset_index(drop=True).copy()
    t = _fix_odometer(t)
    t["temp_over_ambient"] = t["max_engine_temp_c"] - t["ambient_temp_c"]
    days = (t["date"] - pd.to_datetime(t["last_service_date"])).dt.days
    t["days_since_service"] = days.where(days >= 0)
    km = t["odometer_km"] - t["last_service_odometer_km"]
    t["km_since_service"] = km.where(km >= 0)

    t["temp_mean_7d"] = _rolling(t, "max_engine_temp_c", "7D", "mean")
    t["oil_mean_7d"] = _rolling(t, "min_oil_pressure_kpa", "7D", "mean")
    t["battery_mean_7d"] = _rolling(t, "min_battery_v", "7D", "mean")
    t["tire_mean_7d"] = _rolling(t, "min_tire_pressure_kpa", "7D", "mean")
    t["fuel_mean_7d"] = _rolling(t, "fuel_l_per_100km", "7D", "mean")
    t["fault_codes_max_7d"] = _rolling(t, "active_fault_codes", "7D", "max")
    t["harsh"] = t["harsh_brake_count"].fillna(0) + t["harsh_accel_count"].fillna(0)
    t["harsh_events_7d"] = _rolling(t, "harsh", "7D", "sum")
    t["km_7d"] = _rolling(t, "km_today", "7D", "sum")
    t["temp_trend"] = t["temp_mean_7d"] - _rolling(t, "max_engine_temp_c", "28D", "mean")
    t["oil_trend"] = t["oil_mean_7d"] - _rolling(t, "min_oil_pressure_kpa", "28D", "mean")
    t["battery_trend"] = t["battery_mean_7d"] - _rolling(t, "min_battery_v", "28D", "mean")

    t["unplanned_90d"], t["days_since_unplanned"] = _repair_history(t, repairs)

    v = vehicles[["vehicle_id", "model_year"] + CATEGORICAL]
    t = t.merge(v, on="vehicle_id", how="left")
    t["vehicle_age"] = t["date"].dt.year - t["model_year"]
    for c in CATEGORICAL:   # plain object strings with np.nan: what sklearn and MLflow expect
        t[c] = t[c].astype(object).where(t[c].notna(), np.nan)
    for c in NUMERIC:
        t[c] = t[c].astype(float)
    return t[["vehicle_id", "date"] + FEATURES]


def _preprocessor(numeric, categorical):
    parts = [("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                               ("scale", StandardScaler())]), numeric)]
    if categorical:
        parts.append(("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                       ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
                      categorical))
    return ColumnTransformer(parts, remainder="drop")


def build_pipeline(name="hgb", params=None):
    """The single object that is fitted on training rows and then used, unchanged, to serve."""
    params = params or {}
    if name == "baseline":
        pre = _preprocessor(BASELINE_FEATURES, [])
        clf = LogisticRegression(max_iter=1000)
    elif name == "logreg":
        pre = _preprocessor(NUMERIC, CATEGORICAL)
        clf = LogisticRegression(max_iter=3000, C=params.get("C", 0.3))
    elif name == "hgb":
        pre = _preprocessor(NUMERIC, CATEGORICAL)
        clf = HistGradientBoostingClassifier(
            learning_rate=params.get("learning_rate", 0.05), max_iter=params.get("max_iter", 200),
            max_leaf_nodes=params.get("max_leaf_nodes", 15), l2_regularization=1.0,
            min_samples_leaf=params.get("min_samples_leaf", 40), random_state=RANDOM_STATE)
    else:
        raise ValueError(f"unknown model {name}")
    return Pipeline([("prep", pre), ("model", clf)])


CANDIDATES = ["logreg", "hgb"]
