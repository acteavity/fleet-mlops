"""Unit tests: labels, point-in-time features, drift, alert rule, promotion rules."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fleet import config, drift, labels, promotion
from fleet.features import FEATURES, build_features


def _tel(dates, vid="V001"):
    return pd.DataFrame({"vehicle_id": vid, "date": pd.to_datetime(dates)})


def _rep(dates, planned="N", vid="V001"):
    return pd.DataFrame({"vehicle_id": vid, "repair_date": pd.to_datetime(dates), "planned": planned})


# ---------- labels ----------
def test_label_window_is_1_to_14_days_after():
    tel = _tel(["2025-03-01"] * 4)
    for repair, expected in [("2025-03-01", 0), ("2025-03-02", 1), ("2025-03-15", 1), ("2025-03-16", 0)]:
        y = labels.make_labels(tel.head(1), _rep([repair]), "2025-04-30")
        assert y.iloc[0] == expected, repair


def test_planned_repairs_do_not_count():
    y = labels.make_labels(_tel(["2025-03-01"]), _rep(["2025-03-05"], planned="Y"), "2025-04-30")
    assert y.iloc[0] == 0


def test_rows_without_a_full_window_are_unlabelled():
    tel = _tel(["2025-04-10", "2025-04-16", "2025-04-17"])
    y = labels.make_labels(tel, _rep([]), "2025-04-30")
    assert y.tolist()[:2] == [0, 0] and np.isnan(y.iloc[2])   # cutoff = 30 Apr - 14 days = 16 Apr


# ---------- features ----------
def test_features_are_point_in_time(cleaned):
    """Adding future rows and future repairs must not change the features of earlier rows."""
    t, r, v = cleaned["telemetry"], cleaned["repairs"], cleaned["vehicles"]
    cut = pd.Timestamp("2025-02-15")
    past = build_features(t[t["date"] <= cut], r[r["repair_date"] < cut], v)
    full = build_features(t, r, v)
    full_past = full[full["date"] <= cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(past.reset_index(drop=True), full_past, check_dtype=False)


def test_repair_history_uses_only_repairs_before_the_day():
    t = pd.DataFrame({"vehicle_id": ["V001"] * 2, "date": pd.to_datetime(["2025-03-10", "2025-03-11"]),
                      "last_service_date": pd.to_datetime(["2025-01-01"] * 2)})
    for c in ["odometer_km", "last_service_odometer_km", "max_engine_temp_c", "ambient_temp_c",
              "min_oil_pressure_kpa", "min_battery_v", "min_tire_pressure_kpa", "fuel_l_per_100km",
              "active_fault_codes", "harsh_brake_count", "harsh_accel_count", "km_today",
              "engine_hours_today", "idle_min", "avg_speed_kmh", "cargo_load_pct"]:
        t[c] = 1.0
    v = pd.DataFrame({"vehicle_id": ["V001"], "model_year": [2020], "vehicle_type": ["van"],
                      "make": ["ford"], "depot": ["north"], "fuel_type": ["diesel"]})
    X = build_features(t, _rep(["2025-03-10"]), v)
    assert X["unplanned_90d"].tolist() == [0, 1]          # same-day repair is not known on that day
    assert X["days_since_unplanned"].tolist() == [365, 1]


def test_no_personal_or_future_columns_are_features():
    for bad in ["driver_name", "driver_id", "y", "repair_date", "planned", "firmware_version"]:
        assert bad not in FEATURES


# ---------- drift ----------
def test_psi_is_small_for_same_data_and_large_for_shifted():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert drift.psi(a, rng.normal(0, 1, 5000)) < 0.02
    assert drift.psi(a, rng.normal(1, 1, 5000)) > 0.25


def test_alert_rule_needs_consecutive_windows():
    assert drift.alert([0.3, 0.3]) == "ACT"
    assert drift.alert([0.05, 0.3]) == "OK"
    assert drift.alert([0.3, 0.12]) == "WARN"
    assert drift.alert([0.3]) == "OK"            # one window is not enough
    assert drift.alert([0.3, float("nan"), 0.3]) == "ACT"


# ---------- promotion ----------
def test_promotion_rule_b():
    better = {"mean": -0.002, "low": -0.003, "high": -0.001}
    unsure = {"mean": -0.001, "low": -0.003, "high": 0.001}
    assert promotion.should_promote(0.80, 0.82, better)[0]
    assert not promotion.should_promote(0.80, 0.805, better)[0]      # gain too small
    assert not promotion.should_promote(0.80, 0.82, unsure)[0]      # calibration not clearly better
    assert promotion.should_promote(0.80, 0.81, better)[0]           # exactly the minimum gain


def test_first_champion_rule_a():
    gains = {"logreg": {"mean": 0.05, "low": 0.03}, "hgb": {"mean": 0.06, "low": 0.04}}
    assert promotion.pick_first_champion(gains, {"logreg": 0.80, "hgb": 0.81})[0] == "hgb"
    assert promotion.pick_first_champion(gains, {"logreg": 0.80, "hgb": 0.803})[0] == "logreg"
    weak = {"logreg": {"mean": 0.01, "low": -0.01}, "hgb": {"mean": 0.03, "low": -0.001}}
    assert promotion.pick_first_champion(weak, {"logreg": 0.7, "hgb": 0.72})[0] == "baseline"


def test_decision_rules_file_matches_config():
    """The numbers in DECISION_RULES.md (committed first) must equal the ones the code uses."""
    text = (Path(__file__).resolve().parent.parent / "DECISION_RULES.md").read_text()
    for name in ["PSI_WARN", "PSI_ACT", "ALERT_WINDOWS", "AUC_DROP_ACT", "BASELINE_MIN_GAIN",
                 "PROMOTE_MIN_AUC_GAIN", "REFERENCE_DAYS", "RETRAIN_WINDOW_DAYS"]:
        m = re.search(rf"`{name}\s*=\s*([0-9.]+)`", text)
        assert m, f"{name} not stated in DECISION_RULES.md"
        assert float(m.group(1)) == pytest.approx(float(getattr(config, name))), name
