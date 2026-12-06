"""Dataset versioning with rollback.

Every validated batch creates a new immutable version folder data/clean/vNNN/ holding the full
cleaned dataset so far (telemetry, repairs, vehicles) and a manifest with SHA-256 hashes.
data/state.json points at the current version. Rolling back = pointing at an older version.
The manifests are also copied to reports/data_versions.json, which is committed to git, so the
hash of every dataset that trained a model is in the repo history.

    python -m fleet.versioning list
    python -m fleet.versioning rollback v002
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone

import pandas as pd

from fleet.config import CLEAN_DIR, REPORTS_DIR, STATE_FILE
from fleet.logs import get_logger

log = get_logger("fleet.versioning")
TABLES = ("telemetry", "repairs", "vehicles")
DATE_COLS = {"telemetry": ["date", "last_service_date"], "repairs": ["repair_date"], "vehicles": []}


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_state():
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"current": None, "versions": [], "processed_months": []}


def save_state(state):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2))


def save_version(tables, months, note=""):
    """tables: dict name -> DataFrame (the FULL dataset so far). Returns the version id."""
    state = load_state()
    vid = f"v{len(state['versions']) + 1:03d}"
    folder = CLEAN_DIR / vid
    folder.mkdir(parents=True, exist_ok=False)
    files = {}
    for name in TABLES:
        path = folder / f"{name}.csv"
        tables[name].to_csv(path, index=False, date_format="%Y-%m-%d")
        files[name] = {"rows": int(len(tables[name])), "sha256": _sha256(path)}
    manifest = {
        "version": vid, "parent": state["current"], "months": list(months), "note": note,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": files,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    state["versions"].append(vid)
    state["current"] = vid
    save_state(state)
    _publish_manifests(state)
    log.info("saved dataset %s (%s)", vid, ", ".join(months))
    return vid


def mark_processed(months):
    """Called only after a month's decision is written, so a crash mid-way leaves it unprocessed."""
    state = load_state()
    state["processed_months"] = sorted(set(state["processed_months"]) | set(months))
    save_state(state)


def load_version(vid=None):
    """Load a dataset version (the current one by default) and verify its hashes."""
    state = load_state()
    vid = vid or state["current"]
    if vid is None:
        raise FileNotFoundError("no dataset version yet: run `python pipeline.py bootstrap` first")
    folder = CLEAN_DIR / vid
    manifest = json.loads((folder / "manifest.json").read_text())
    out = {}
    for name in TABLES:
        path = folder / f"{name}.csv"
        if _sha256(path) != manifest["files"][name]["sha256"]:
            raise RuntimeError(f"{path} does not match its manifest hash: the dataset was modified")
        out[name] = pd.read_csv(path, parse_dates=DATE_COLS[name])
    return out, manifest


def rollback(vid):
    state = load_state()
    if vid not in state["versions"]:
        raise ValueError(f"unknown version {vid}; known: {state['versions']}")
    manifest = json.loads((CLEAN_DIR / vid / "manifest.json").read_text())
    state["current"] = vid
    state["processed_months"] = manifest["months"]
    save_state(state)
    _publish_manifests(state)
    log.warning("rolled back dataset to %s (%s)", vid, manifest["months"])
    return manifest


def _publish_manifests(state):
    manifests = []
    for vid in state["versions"]:
        p = CLEAN_DIR / vid / "manifest.json"
        if p.exists():
            manifests.append(json.loads(p.read_text()))
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "data_versions.json").write_text(
        json.dumps({"current": state["current"], "versions": manifests}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    rb = sub.add_parser("rollback")
    rb.add_argument("version")
    a = ap.parse_args()
    if a.cmd == "list":
        s = load_state()
        for v in s["versions"]:
            print(("* " if v == s["current"] else "  ") + v)
    else:
        print(json.dumps(rollback(a.version), indent=2))
