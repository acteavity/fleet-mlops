import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("FLEET_WORK_DIR", str(ROOT / ".pytest_work"))   # tests never touch real outputs

from synth import make_fleet  # noqa: E402

from fleet import clean, labels  # noqa: E402
from fleet.features import build_features  # noqa: E402


@pytest.fixture(scope="session")
def raw():
    """Raw synthetic telemetry/repairs/vehicles for Jan-Apr 2025."""
    return make_fleet()


@pytest.fixture(scope="session")
def cleaned(raw):
    tel, rep, veh = raw
    t, _ = clean.clean_telemetry(tel)
    r, _ = clean.clean_repairs(rep)
    v = clean.clean_vehicles(veh)
    return {"telemetry": t, "repairs": r, "vehicles": v}


@pytest.fixture(scope="session")
def dataset(cleaned):
    X = build_features(cleaned["telemetry"], cleaned["repairs"], cleaned["vehicles"])
    X["y"] = labels.make_labels(X, cleaned["repairs"], labels.month_end("2025-04")).to_numpy()
    return X


@pytest.fixture
def good_batch(raw):
    """One clean month from the synthetic data, as raw text columns (like a fresh CSV)."""
    tel, rep, veh = raw
    t = tel[tel["date"].str[:7] == "2025-03"].astype(str)
    r = rep[rep["repair_date"].str[:7] == "2025-03"].astype(str)
    return t.reset_index(drop=True), r.reset_index(drop=True), veh


def frame(**cols):
    return pd.DataFrame(cols)
