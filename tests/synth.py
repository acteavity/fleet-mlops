"""Small synthetic fleet data with the same columns and some of the same mess as the course data.
Used by the tests and by CI, so CI never needs the real course files."""
import numpy as np
import pandas as pd

MAKES = ["ford", "isuzu", "toyota", "mercedes"]


def make_fleet(months=("2025-01", "2025-02", "2025-03", "2025-04"), n_vehicles=80, seed=0, messy=True):
    rng = np.random.default_rng(seed)
    vids = [f"V{i:03d}" for i in range(1, n_vehicles + 1)]
    vehicles = pd.DataFrame({
        "vehicle_id": vids,
        "vehicle_type": rng.choice(["van", "pickup", "box_truck"], n_vehicles),
        "make": rng.choice(MAKES, n_vehicles),
        "model_year": rng.integers(2012, 2024, n_vehicles),
        "depot": rng.choice(["north", "south", "east", "west"], n_vehicles),
        "fuel_type": rng.choice(["diesel", "gasoline", "hybrid"], n_vehicles),
    })
    start = pd.Period(months[0], "M").start_time
    end = pd.Period(months[-1], "M").end_time.normalize()
    days = pd.date_range(start, end, freq="D")
    tel_rows, rep_rows = [], []
    rid = 1
    for v in vids:
        fails = days[rng.random(len(days)) < 1 / 45]                 # unplanned repairs
        services = days[rng.random(len(days)) < 1 / 90]              # planned services
        odo = rng.uniform(50_000, 250_000)
        last_service, last_service_odo = start - pd.Timedelta(days=30), odo - 3000
        for d in days:
            if d in services:
                last_service, last_service_odo = d, odo
            if rng.random() > 0.75:
                continue
            soon = any(0 < (f - d).days <= 14 for f in fails)
            km = rng.gamma(4, 25)
            odo += km
            tel_rows.append({
                "date": d.strftime("%Y-%m-%d"), "vehicle_id": v, "driver_id": f"D{rng.integers(1, 99):03d}",
                "driver_name": rng.choice(["Ana Lee", "Ben Cole", " KOFI CHEN "]),
                "odometer_km": round(odo, 1), "km_today": round(km, 1),
                "engine_hours_today": round(km / 35, 2), "idle_min": float(rng.integers(5, 90)),
                "avg_speed_kmh": round(rng.uniform(25, 50), 1),
                "harsh_brake_count": int(rng.poisson(2)), "harsh_accel_count": int(rng.poisson(2)),
                "max_engine_temp_c": round(rng.normal(98 if soon else 94, 3), 1),
                "min_oil_pressure_kpa": round(rng.normal(235 if soon else 258, 12), 0),
                "min_battery_v": round(rng.normal(12.2, 0.15), 2),
                "min_tire_pressure_kpa": round(rng.normal(228, 10), 0),
                "fuel_l_per_100km": round(rng.normal(13, 2), 1),
                "active_fault_codes": int(rng.poisson(1.2 if soon else 0.15)),
                "cargo_load_pct": float(rng.integers(5, 100)),
                "ambient_temp_c": round(rng.normal(10, 6), 1),
                "last_service_date": last_service.strftime("%Y-%m-%d"),
                "last_service_odometer_km": round(last_service_odo, 1),
            })
        for f in fails:
            rep_rows.append({"repair_id": f"R{rid:06d}", "vehicle_id": v, "repair_date": f.strftime("%Y-%m-%d"),
                             "repair_type": rng.choice(["brakes", "cooling", "BATTERY"]), "planned": "N",
                             "cost_usd": round(rng.uniform(300, 2000), 2), "downtime_days": int(rng.integers(1, 8))})
            rid += 1
        for s in services:
            rep_rows.append({"repair_id": f"R{rid:06d}", "vehicle_id": v, "repair_date": s.strftime("%Y-%m-%d"),
                             "repair_type": "scheduled_service", "planned": "Y",
                             "cost_usd": round(rng.uniform(150, 300), 2), "downtime_days": 1})
            rid += 1
    tel = pd.DataFrame(tel_rows)
    rep = pd.DataFrame(rep_rows)
    if messy:
        i = rng.choice(len(tel), 40, replace=False)
        tel.loc[i[:10], "max_engine_temp_c"] = -999
        tel.loc[i[10:15], "max_engine_temp_c"] = 255
        tel.loc[i[15:25], "vehicle_id"] = tel.loc[i[15:25], "vehicle_id"].str.replace("V", "v-")
        tel.loc[i[25:30], "km_today"] = -50
        tel = pd.concat([tel, tel.iloc[i[30:40]]], ignore_index=True)      # exact duplicates
    return tel, rep, vehicles


def write_raw(root, history_months, batch_months, **kw):
    """Write the files in the same layout as the course repo: <root>/history and <root>/batches."""
    tel, rep, veh = make_fleet(months=tuple(history_months) + tuple(batch_months), **kw)
    (root / "history").mkdir(parents=True, exist_ok=True)
    (root / "batches").mkdir(parents=True, exist_ok=True)
    veh.to_csv(root / "history" / "vehicles.csv", index=False)
    for m in list(history_months) + list(batch_months):
        sub = "history" if m in history_months else "batches"
        tel[tel["date"].str[:7] == m].to_csv(root / sub / f"telemetry_{m}.csv", index=False)
        rep[rep["repair_date"].str[:7] == m].to_csv(root / sub / f"repairs_{m}.csv", index=False)
    return root
