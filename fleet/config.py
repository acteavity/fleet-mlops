"""All paths, thresholds and rules in one place.

The alert thresholds and the promotion rule are ALSO written in DECISION_RULES.md,
which was committed before the October/November batches were opened.
If you change a number here, change it there too (a test checks they match).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# FLEET_WORK_DIR moves every output (data versions, reports, logs, MLflow) somewhere else.
# The end-to-end test uses it to run the whole pipeline in a temporary folder.
WORK = Path(os.environ.get("FLEET_WORK_DIR", ROOT))

# ---------- paths ----------
RAW_DIR = Path(os.environ.get("FLEET_RAW_DIR", ROOT / "data" / "raw"))
HISTORY_DIR = RAW_DIR / "history"
BATCH_DIR = RAW_DIR / "batches"
CLEAN_DIR = WORK / "data" / "clean"          # versioned, cleaned datasets (gitignored)
STATE_FILE = WORK / "data" / "state.json"    # which batches were processed, current version
REPORTS_DIR = WORK / "reports"               # small JSON/MD evidence files (committed to git)
LOG_DIR = WORK / "logs"
MLRUNS_DIR = WORK / "mlruns"

# ---------- MLflow ----------
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{WORK / 'mlflow.db'}")
EXPERIMENT_NAME = "fleet-unplanned-repair"
REGISTERED_MODEL = "fleet-unplanned-repair"
CHAMPION_ALIAS = "champion"

# ---------- the prediction target ----------
HORIZON_DAYS = 15          # unplanned repair 1..14 days AFTER the row date
RANDOM_STATE = 42

# ---------- schema ----------
TELEMETRY_REQUIRED = [
    "date", "vehicle_id", "odometer_km", "km_today", "engine_hours_today", "idle_min",
    "avg_speed_kmh", "harsh_brake_count", "harsh_accel_count", "max_engine_temp_c",
    "min_oil_pressure_kpa", "min_battery_v", "min_tire_pressure_kpa", "fuel_l_per_100km",
    "active_fault_codes", "cargo_load_pct", "ambient_temp_c", "last_service_date",
    "last_service_odometer_km",
]
REPAIRS_REQUIRED = ["repair_id", "vehicle_id", "repair_date", "repair_type", "planned"]
VEHICLES_REQUIRED = ["vehicle_id", "vehicle_type", "make", "model_year", "depot", "fuel_type"]

# Personal data: removed at ingestion, never written to clean data, logs or features.
PII_COLUMNS = ["driver_name", "driver_id"]

# Known renames. When a new batch renames a column, add it here (and say so in the README).
COLUMN_ALIASES = {
    "vehicle": "vehicle_id", "veh_id": "vehicle_id", "vehicleid": "vehicle_id",
    "day": "date", "reading_date": "date",
    "engine_temp_c": "max_engine_temp_c", "max_engine_temperature_c": "max_engine_temp_c",
    "oil_pressure_kpa": "min_oil_pressure_kpa", "battery_v": "min_battery_v",
    "tire_pressure_kpa": "min_tire_pressure_kpa", "tyre_pressure_kpa": "min_tire_pressure_kpa",
    "min_tyre_pressure_kpa": "min_tire_pressure_kpa",
    "fault_codes": "active_fault_codes", "distance_km": "km_today", "km_driven": "km_today",
    "date_of_repair": "repair_date", "is_planned": "planned",
}

# Known unit changes: source column -> (target column, function).
UNIT_CONVERSIONS = {
    "max_engine_temp_f": ("max_engine_temp_c", lambda f: (f - 32.0) * 5.0 / 9.0),
    "ambient_temp_f": ("ambient_temp_c", lambda f: (f - 32.0) * 5.0 / 9.0),
    "odometer_mi": ("odometer_km", lambda m: m * 1.609344),
    "last_service_odometer_mi": ("last_service_odometer_km", lambda m: m * 1.609344),
    "miles_today": ("km_today", lambda m: m * 1.609344),
    "min_oil_pressure_psi": ("min_oil_pressure_kpa", lambda p: p * 6.894757),
    "min_tire_pressure_psi": ("min_tire_pressure_kpa", lambda p: p * 6.894757),
    "fuel_mpg": ("fuel_l_per_100km", lambda mpg: 235.214583 / mpg),
}

# Sentinel values that mean "sensor did not report".
SENTINELS = {
    "max_engine_temp_c": [-999, 255],
    "min_oil_pressure_kpa": [-999],
    "min_battery_v": [-999],
    "min_tire_pressure_kpa": [-999],
    "fuel_l_per_100km": [-999],
}

# Physically possible ranges after cleaning; values outside become missing.
VALID_RANGES = {
    "km_today": (0, 1000),
    "engine_hours_today": (0, 24),
    "idle_min": (0, 1440),
    "avg_speed_kmh": (0, 130),
    "harsh_brake_count": (0, 200),
    "harsh_accel_count": (0, 200),
    "max_engine_temp_c": (40, 150),
    "min_oil_pressure_kpa": (50, 700),
    "min_battery_v": (8, 16),
    "min_tire_pressure_kpa": (100, 400),
    "fuel_l_per_100km": (2, 60),
    "active_fault_codes": (0, 50),
    "cargo_load_pct": (0, 100),
    "ambient_temp_c": (-40, 55),
}

# ---------- validation: a batch that breaks one of these STOPS the pipeline ----------
VALIDATION = {
    "min_rows": 1500,                 # telemetry rows per monthly batch
    "max_rows": 10000,
    "max_duplicate_share": 0.05,      # exact duplicate rows
    "max_missing_share": 0.20,        # per sensor column, after sentinels -> NaN
    "max_unknown_vehicle_share": 0.01,
    "max_out_of_month_share": 0.005,  # dates outside the month in the file name
    # medians that must hold (these catch unit changes)
    "median_ranges": {
        "max_engine_temp_c": (60, 130),
        "min_oil_pressure_kpa": (150, 450),
        "min_battery_v": (10, 15),
        "min_tire_pressure_kpa": (150, 350),
        "odometer_km": (1000, 1_000_000),
        "km_today": (10, 500),
        "fuel_l_per_100km": (4, 40),
        "ambient_temp_c": (-30, 45),
    },
    "min_repairs_rows": 20,
    "max_repairs_rows": 400,
}

# ---------- monitoring (see DECISION_RULES.md) ----------
DRIFT_FEATURES = [
    "max_engine_temp_c", "min_oil_pressure_kpa", "min_battery_v", "min_tire_pressure_kpa",
    "fuel_l_per_100km", "active_fault_codes", "km_today", "harsh_brake_count",
    "temp_over_ambient", "fault_codes_max_7d", "days_since_service", "km_since_service",
]
PSI_WARN = 0.10
PSI_ACT = 0.25
ALERT_WINDOWS = 2              # consecutive weekly windows that must all be over the level
REFERENCE_DAYS = 60            # drift reference = last 60 days of the champion's training rows
AUC_DROP_ACT = 0.05            # champion AUC on newly labelled rows falls this far below its reference

# ---------- promotion (see DECISION_RULES.md) ----------
BASELINE_MIN_GAIN = 0.02       # first champion: mean paired CV AUC gain over baseline
PROMOTE_MIN_AUC_GAIN = 0.01    # challenger vs champion on the same new rows
RETRAIN_WINDOW_DAYS = 120      # a challenger is trained on the most recent 120 labelled days
CV_SPLITS = 5
CV_REPEATS = 3

# ---------- serving ----------
RISK_THRESHOLD = 0.30          # probability at or above which the API flags "service soon"
MAX_BATCH_ROWS = 1000
