"""Data tests: ingestion, cleaning rules, validation that fails loudly, versioning/rollback."""
import importlib

import numpy as np
import pandas as pd
import pytest

from fleet import clean, ingest, validate
from fleet.config import PII_COLUMNS


def _clean(batch, month="2025-03"):
    t, r, veh = batch
    known = set(clean.clean_vehicles(veh)["vehicle_id"])
    notes = []
    t = ingest.drop_pii(ingest.normalise_columns(t, notes), notes)
    r = ingest.normalise_columns(r, notes)
    validate.check_raw_schema(t, r)
    tc, ts = clean.clean_telemetry(t, month)
    rc, _ = clean.clean_repairs(r, month)
    return tc, rc, ts, known


# ---------- cleaning ----------
def test_vehicle_ids_are_normalised():
    s = pd.Series([" v-007 ", "V007", "v7", "V-0007", "bad", None])
    out = clean.normalise_vehicle_id(s)
    assert out[:4].tolist() == ["V007"] * 4
    assert out[4:].isna().all()


def test_sentinels_and_impossible_values_become_missing():
    df = pd.DataFrame({"date": ["2025-03-01"] * 4, "vehicle_id": ["V001", "V002", "V003", "V004"],
                       "max_engine_temp_c": ["-999", "255", "95", "96"], "km_today": ["-50", "5000", "80", "90"],
                       "min_battery_v": ["12.1", "-999", "12.2", "12.3"]})
    out, stats = clean.clean_telemetry(df, "2025-03")
    assert out["max_engine_temp_c"].isna().sum() == 2
    assert out["km_today"].isna().sum() == 2
    assert out["min_battery_v"].isna().sum() == 1
    assert stats["sentinels_to_missing"] == 3


def test_duplicates_removed_and_last_key_kept():
    df = pd.DataFrame({"date": ["2025-03-01"] * 3, "vehicle_id": ["V001", "V001", "v-001"],
                       "km_today": ["10", "10", "20"]})
    out, stats = clean.clean_telemetry(df)
    assert len(out) == 1 and out["km_today"].iloc[0] == 20
    assert stats["exact_duplicates"] == 1 and stats["duplicate_keys"] == 1


def test_dates_in_other_formats_are_parsed():
    s = pd.Series(["03/04/2025", "15/04/2025", "30/04/2025"])
    out = clean.parse_dates(s, month="2025-04")
    assert out.dt.strftime("%Y-%m-%d").tolist() == ["2025-04-03", "2025-04-15", "2025-04-30"]


def test_resent_rows_from_last_month_are_dropped_but_unknown_ones_kept():
    tel = pd.DataFrame({"vehicle_id": ["V001", "V001", "V002"],
                        "date": pd.to_datetime(["2025-08-31", "2025-09-01", "2025-08-30"])})
    stored = pd.MultiIndex.from_arrays([["V001"], pd.to_datetime(["2025-08-31"])])
    out, n = clean.drop_resent_rows(tel, stored, "2025-09")
    assert n == 1
    assert out["date"].dt.strftime("%Y-%m-%d").tolist() == ["2025-09-01", "2025-08-30"]


def test_repairs_planned_and_type_normalised():
    df = pd.DataFrame({"repair_id": ["R1", "R2", "R2"], "vehicle_id": ["v-1", "V002", "V002"],
                       "repair_date": ["2025-03-01"] * 3, "repair_type": [" BRAKES", "cooling", "cooling"],
                       "planned": ["no", "Y", "Y"], "cost_usd": ["100", "", ""]})
    out, _ = clean.clean_repairs(df)
    assert out["planned"].tolist() == ["N", "Y"]
    assert out["repair_type"].tolist() == ["brakes", "cooling"]


# ---------- ingestion ----------
def test_personal_data_is_dropped_at_ingestion(good_batch):
    tc, _, _, _ = _clean(good_batch)
    for c in PII_COLUMNS:
        assert c not in tc.columns


def test_known_rename_and_unit_change_are_fixed():
    df = pd.DataFrame({"Veh_ID": ["V001"], "max_engine_temp_f": ["212"], "odometer_mi": ["100"]})
    notes = []
    out = ingest.normalise_columns(df, notes)
    assert "vehicle_id" in out.columns
    assert out["max_engine_temp_c"].iloc[0] == pytest.approx(100.0)
    assert out["odometer_km"].iloc[0] == pytest.approx(160.9344)
    assert len(notes) == 3


def test_failed_read_is_retried_then_succeeds(tmp_path, monkeypatch):
    p = tmp_path / "telemetry_2025-03.csv"
    pd.DataFrame({"a": [1]}).to_csv(p, index=False)
    monkeypatch.setenv("FLAKY_READS", "2")
    monkeypatch.setattr(ingest.time, "sleep", lambda s: None)
    ingest._flaky_calls.clear()
    assert len(ingest.read_csv_with_retry(p, retries=3)) == 1


def test_failed_read_raises_after_last_retry(tmp_path, monkeypatch):
    p = tmp_path / "x.csv"
    pd.DataFrame({"a": [1]}).to_csv(p, index=False)
    monkeypatch.setenv("FLAKY_READS", "5")
    monkeypatch.setattr(ingest.time, "sleep", lambda s: None)
    ingest._flaky_calls.clear()
    with pytest.raises(ingest.IngestionError):
        ingest.read_csv_with_retry(p, retries=3)
    with pytest.raises(ingest.IngestionError):
        ingest.read_csv_with_retry(tmp_path / "missing.csv")


# ---------- validation ----------
def test_good_batch_passes(good_batch):
    tc, rc, ts, known = _clean(good_batch)
    m = validate.check_clean_batch(tc, rc, ts, known, "2025-03")
    assert m["rows"] > 1500


def test_missing_column_fails_loudly(good_batch):
    t, r, _ = good_batch
    with pytest.raises(validate.DataValidationError, match="min_battery_v"):
        validate.check_raw_schema(t.rename(columns={"min_battery_v": "batt_volts"}), r)


def test_unit_change_without_a_rule_fails_loudly(good_batch):
    t, r, veh = good_batch
    t = t.copy()
    t["max_engine_temp_c"] = (pd.to_numeric(t["max_engine_temp_c"]) * 9 / 5 + 32).astype(str)  # silently in F
    tc, rc, ts, known = _clean((t, r, veh))
    with pytest.raises(validate.DataValidationError, match="max_engine_temp_c"):
        validate.check_clean_batch(tc, rc, ts, known, "2025-03")


def test_unknown_vehicles_fail(good_batch):
    tc, rc, ts, known = _clean(good_batch)
    tc = tc.copy()
    tc.loc[tc.index[:100], "vehicle_id"] = "V999"
    with pytest.raises(validate.DataValidationError, match="not in vehicles.csv"):
        validate.check_clean_batch(tc, rc, ts, known, "2025-03")


def test_dates_outside_the_month_fail(good_batch):
    tc, rc, ts, known = _clean(good_batch)
    with pytest.raises(validate.DataValidationError, match="outside 2025-05"):
        validate.check_clean_batch(tc, rc, ts, known, "2025-05")


def test_too_few_rows_fail(good_batch):
    tc, rc, ts, known = _clean(good_batch)
    with pytest.raises(validate.DataValidationError, match="rows"):
        validate.check_clean_batch(tc.head(100), rc, ts, known, "2025-03")


# ---------- versioning ----------
def test_dataset_versions_and_rollback(tmp_path, monkeypatch, cleaned):
    monkeypatch.setenv("FLEET_WORK_DIR", str(tmp_path))
    import fleet.config
    import fleet.versioning
    importlib.reload(fleet.config)
    v = importlib.reload(fleet.versioning)
    try:
        a = v.save_version(cleaned, ["2025-01"])
        small = dict(cleaned, telemetry=cleaned["telemetry"].head(10))
        b = v.save_version(small, ["2025-01", "2025-02"])
        assert (a, b) == ("v001", "v002")
        assert len(v.load_version()[0]["telemetry"]) == 10
        v.rollback("v001")
        data, manifest = v.load_version()
        assert manifest["version"] == "v001" and len(data["telemetry"]) == len(cleaned["telemetry"])
        # tampering is detected
        path = tmp_path / "data" / "clean" / "v001" / "repairs.csv"
        path.write_text(path.read_text() + "x\n")
        with pytest.raises(RuntimeError, match="hash"):
            v.load_version()
        assert np.isfinite(len(v.load_state()["versions"]))
    finally:
        monkeypatch.undo()
        importlib.reload(fleet.config)
        importlib.reload(fleet.versioning)
