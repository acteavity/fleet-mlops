"""Validation: checks that FAIL LOUDLY on a bad batch.

Two passes:
  1. check_raw_schema(): before cleaning, the required columns must exist (after known renames).
  2. check_clean_batch(): after cleaning, volumes, units, missing shares, dates and ids must be sane.
Any failure raises DataValidationError with every problem listed; the pipeline stops and nothing
is versioned or trained.
"""
import json

import pandas as pd

from fleet.config import (REPAIRS_REQUIRED, REPORTS_DIR, TELEMETRY_REQUIRED, VALIDATION,
                          VEHICLES_REQUIRED)
from fleet.logs import get_logger

log = get_logger("fleet.validate")
SENSOR_COLUMNS = ["max_engine_temp_c", "min_oil_pressure_kpa", "min_battery_v",
                  "min_tire_pressure_kpa", "fuel_l_per_100km", "km_today", "odometer_km"]


class DataValidationError(ValueError):
    def __init__(self, problems):
        self.problems = problems
        super().__init__("data validation failed:\n  - " + "\n  - ".join(problems))


def check_raw_schema(tel, rep, vehicles=None):
    problems = []
    miss = [c for c in TELEMETRY_REQUIRED if c not in tel.columns]
    if miss:
        problems.append(f"telemetry is missing required columns {miss} "
                        f"(got {list(tel.columns)}); add a rename/unit rule in fleet/config.py if this is a known change")
    miss = [c for c in REPAIRS_REQUIRED if c not in rep.columns]
    if miss:
        problems.append(f"repairs is missing required columns {miss}")
    if vehicles is not None:
        miss = [c for c in VEHICLES_REQUIRED if c not in vehicles.columns]
        if miss:
            problems.append(f"vehicles is missing required columns {miss}")
    extra = sorted(set(tel.columns) - set(TELEMETRY_REQUIRED))
    if problems:
        raise DataValidationError(problems)
    return {"extra_telemetry_columns": extra}


def check_clean_batch(tel, rep, tel_stats, known_vehicles, month=None):
    """Return a dict of measurements; raise DataValidationError if any rule is broken."""
    V = VALIDATION
    problems, m = [], {}
    n_in = max(tel_stats["rows_in"], 1)

    m["rows"] = int(len(tel))
    if not V["min_rows"] <= len(tel) <= V["max_rows"]:
        problems.append(f"telemetry has {len(tel)} rows, expected {V['min_rows']}..{V['max_rows']}")

    m["duplicate_share"] = round(tel_stats["exact_duplicates"] / n_in, 4)
    if m["duplicate_share"] > V["max_duplicate_share"]:
        problems.append(f"duplicate share {m['duplicate_share']:.3f} > {V['max_duplicate_share']}")

    m["missing_share"] = {}
    for c in SENSOR_COLUMNS:
        share = float(tel[c].isna().mean()) if len(tel) else 1.0
        m["missing_share"][c] = round(share, 4)
        if share > V["max_missing_share"]:
            problems.append(f"{c}: {share:.1%} missing after cleaning (> {V['max_missing_share']:.0%})")

    m["medians"] = {}
    for c, (lo, hi) in V["median_ranges"].items():
        med = tel[c].median()
        m["medians"][c] = None if pd.isna(med) else round(float(med), 3)
        if pd.isna(med) or not lo <= med <= hi:
            problems.append(f"{c}: median {med} outside {lo}..{hi} (unit change?)")

    unknown = ~tel["vehicle_id"].isin(known_vehicles)
    m["unknown_vehicle_share"] = round(float(unknown.mean()), 4) if len(tel) else 0.0
    if m["unknown_vehicle_share"] > V["max_unknown_vehicle_share"]:
        problems.append(f"{unknown.sum()} rows have vehicle ids not in vehicles.csv "
                        f"(e.g. {tel.loc[unknown, 'vehicle_id'].unique()[:5].tolist()})")

    if month is not None and len(tel):
        out = tel["date"].dt.strftime("%Y-%m") != month
        m["out_of_month_share"] = round(float(out.mean()), 4)
        if m["out_of_month_share"] > V["max_out_of_month_share"]:
            problems.append(f"{out.mean():.1%} of telemetry dates are outside {month} (date format change?)")
        rout = rep["repair_date"].dt.strftime("%Y-%m") != month
        if len(rep) and rout.mean() > 0.05:
            problems.append(f"{rout.mean():.1%} of repair dates are outside {month}")

    m["repairs_rows"] = int(len(rep))
    if not V["min_repairs_rows"] <= len(rep) <= V["max_repairs_rows"]:
        problems.append(f"repairs has {len(rep)} rows, expected {V['min_repairs_rows']}..{V['max_repairs_rows']}")
    bad_planned = sorted(set(rep["planned"].dropna().unique()) - {"Y", "N"})
    if bad_planned or rep["planned"].isna().any():
        problems.append(f"repairs.planned has values other than Y/N: {bad_planned or 'missing'}")
    m["unplanned_repairs"] = int((rep["planned"] == "N").sum())

    if problems:
        log.error("validation FAILED for %s: %s", month, problems)
        raise DataValidationError(problems)
    log.info("validation passed for %s", month)
    return m


def write_report(name, report):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"{name}.json"
    path.write_text(json.dumps(report, indent=2, default=str))
    return path
