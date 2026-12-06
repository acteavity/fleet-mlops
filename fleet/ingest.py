"""Ingestion: read raw CSVs with retries, fix known renames/units, drop personal data.

Nothing here edits the original files: we only read them.
"""
import os
import re
import time
from pathlib import Path

import pandas as pd

from fleet.config import (BATCH_DIR, COLUMN_ALIASES, HISTORY_DIR, PII_COLUMNS,
                          UNIT_CONVERSIONS)
from fleet.logs import get_logger

log = get_logger("fleet.ingest")
_flaky_calls = {}


class IngestionError(RuntimeError):
    """Raised when a file cannot be read after all retries."""


def read_csv_with_retry(path, retries=3, backoff=1.0):
    """Read a CSV as text columns. Retry on failure; log every failure; raise after the last one.

    Set FLAKY_READS=2 to simulate two failed reads per file (for the demo/tests).
    """
    path = Path(path)
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            flaky = int(os.environ.get("FLAKY_READS", "0"))
            n = _flaky_calls.get(str(path), 0)
            if n < flaky:
                _flaky_calls[str(path)] = n + 1
                raise ConnectionError(f"simulated read failure #{n + 1}")
            df = pd.read_csv(path, dtype=str, keep_default_na=True)
            log.info("read %s: %d rows, %d columns (attempt %d)", path.name, len(df), df.shape[1], attempt)
            return df
        except FileNotFoundError:
            log.error("file not found: %s", path)
            raise IngestionError(f"file not found: {path}")
        except Exception as err:  # noqa: BLE001 - we log and retry anything else
            last_err = err
            log.warning("read failed for %s (attempt %d/%d): %s", path.name, attempt, retries, err)
            if attempt < retries:
                time.sleep(backoff * attempt)
    log.error("giving up on %s after %d attempts", path, retries)
    raise IngestionError(f"could not read {path}: {last_err}")


def normalise_columns(df, notes):
    """Lower-case, strip, apply known renames and unit conversions. Records what it did in `notes`."""
    df = df.copy()
    df.columns = [re.sub(r"\s+", "_", c.strip().lower()) for c in df.columns]
    renames = {c: COLUMN_ALIASES[c] for c in df.columns if c in COLUMN_ALIASES and COLUMN_ALIASES[c] not in df.columns}
    if renames:
        notes.append(f"renamed columns {renames}")
        df = df.rename(columns=renames)
    for src, (dst, fn) in UNIT_CONVERSIONS.items():
        if src in df.columns and dst not in df.columns:
            df[dst] = fn(pd.to_numeric(df[src], errors="coerce"))
            df = df.drop(columns=src)
            notes.append(f"converted {src} -> {dst}")
    return df


def drop_pii(df, notes):
    present = [c for c in PII_COLUMNS if c in df.columns]
    if present:
        notes.append(f"dropped personal data columns {present}")
    return df.drop(columns=present)


def month_of(path):
    """'telemetry_2025-07.csv' -> '2025-07'."""
    m = re.search(r"(\d{4}-\d{2})", Path(path).name)
    return m.group(1) if m else None


def list_months(folder):
    return sorted({month_of(p) for p in Path(folder).glob("telemetry_*.csv")} - {None})


def load_month(month, folder):
    """Read one month's telemetry + repairs. Returns (telemetry, repairs, notes)."""
    notes = []
    tel = read_csv_with_retry(Path(folder) / f"telemetry_{month}.csv")
    rep = read_csv_with_retry(Path(folder) / f"repairs_{month}.csv")
    tel = drop_pii(normalise_columns(tel, notes), notes)
    rep = normalise_columns(rep, notes)
    return tel, rep, notes


def load_vehicles(folder=HISTORY_DIR):
    notes = []
    v = normalise_columns(read_csv_with_retry(Path(folder) / "vehicles.csv"), notes)
    return v


def history_months():
    return list_months(HISTORY_DIR)


def batch_months():
    return list_months(BATCH_DIR)
