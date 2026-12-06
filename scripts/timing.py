"""Timing comparison: batch scoring vs calling the API one row at a time.

Start the API first in another terminal (see README), then:
    export FLEET_API_KEY="..."            # same key as the server
    python scripts/timing.py --rows 200
Writes reports/timing.json.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fleet import registry, versioning  # noqa: E402
from fleet.config import REPORTS_DIR  # noqa: E402
from fleet.scoring import score_rows  # noqa: E402

API_COLUMNS = ["date", "vehicle_id", "odometer_km", "km_today", "engine_hours_today", "idle_min",
               "avg_speed_kmh", "harsh_brake_count", "harsh_accel_count", "max_engine_temp_c",
               "min_oil_pressure_kpa", "min_battery_v", "min_tire_pressure_kpa", "fuel_l_per_100km",
               "active_fault_codes", "cargo_load_pct", "ambient_temp_c", "last_service_date",
               "last_service_odometer_km"]
INT_COLUMNS = {"harsh_brake_count", "harsh_accel_count", "active_fault_codes"}


def to_payload(row):
    out = {}
    for c in API_COLUMNS:
        v = row[c]
        if hasattr(v, "strftime"):
            v = v.strftime("%Y-%m-%d")
        elif v != v:          # NaN -> leave out (optional fields) or 0 for the required counts
            v = 0 if c in INT_COLUMNS else None
        elif c in INT_COLUMNS:
            v = int(v)
        if v is not None:
            out[c] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=200)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    a = ap.parse_args()
    key = os.environ.get("FLEET_API_KEY")
    if not key:
        sys.exit("set FLEET_API_KEY (the same value the server uses)")

    registry.setup()
    model, _, version = registry.champion_info()
    data, _ = versioning.load_version()
    tel = data["telemetry"]
    last_day = tel["date"].max()
    rows = tel[tel["date"] == last_day]
    rows = rows.dropna(subset=["odometer_km", "km_today"]).head(a.rows)
    n = len(rows)
    hist = dict(data, telemetry=tel[tel["date"] < last_day])

    t0 = time.perf_counter()
    score_rows(model, rows[API_COLUMNS], hist)
    batch_s = time.perf_counter() - t0

    lat = []
    with requests.Session() as s:
        for _, r in rows.iterrows():
            t = time.perf_counter()
            resp = s.post(f"{a.url}/predict", json=to_payload(r), headers={"X-API-Key": key}, timeout=10)
            lat.append((time.perf_counter() - t) * 1000)
            resp.raise_for_status()
    t0 = time.perf_counter()
    payload = {"rows": [to_payload(r) for _, r in rows.iterrows()]}
    requests.post(f"{a.url}/predict_batch", json=payload, headers={"X-API-Key": key}, timeout=60).raise_for_status()
    api_batch_s = time.perf_counter() - t0

    lat.sort()
    result = {
        "rows": n, "model_version": version,
        "batch_in_process_seconds": round(batch_s, 3),
        "batch_in_process_ms_per_row": round(batch_s * 1000 / n, 3),
        "api_one_by_one_seconds": round(sum(lat) / 1000, 3),
        "api_one_by_one_median_ms": round(statistics.median(lat), 2),
        "api_one_by_one_p95_ms": round(lat[int(0.95 * (n - 1))], 2),
        "api_one_by_one_rows_per_second": round(n / (sum(lat) / 1000), 1),
        "api_predict_batch_seconds": round(api_batch_s, 3),
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "timing.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
