"""End-to-end: the whole orchestrated pipeline on synthetic data in a temporary folder."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from synth import write_raw

pytest.importorskip("mlflow")
ROOT = Path(__file__).resolve().parent.parent


def _run(args, env):
    return subprocess.run([sys.executable, "pipeline.py", *args], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=900)


@pytest.mark.slow
def test_pipeline_runs_end_to_end_and_stops_on_a_bad_batch(tmp_path):
    raw = write_raw(tmp_path / "raw", ["2025-01", "2025-02", "2025-03", "2025-04"], ["2025-05"])
    env = {**os.environ, "FLEET_RAW_DIR": str(raw), "FLEET_WORK_DIR": str(tmp_path / "work")}
    env.pop("MLFLOW_TRACKING_URI", None)

    r = _run(["run-all"], env)
    assert r.returncode == 0, r.stdout + r.stderr
    reports = tmp_path / "work" / "reports"
    decisions = (reports / "decisions.md").read_text()
    assert "FIRST CHAMPION" in decisions and "2025-05" in decisions
    assert json.loads((reports / "champion.json").read_text())["registered_model_version"]
    assert [v["version"] for v in json.loads((reports / "data_versions.json").read_text())["versions"]] == ["v001", "v002"]

    # rerunning is idempotent: nothing new happens
    r = _run(["run-all"], env)
    assert r.returncode == 0 and "already processed" in (r.stdout + r.stderr)

    # a batch with a renamed column must stop the pipeline (exit code 2) and be recorded
    tel = (raw / "batches" / "telemetry_2025-05.csv").read_text().replace("min_battery_v", "batt_volts", 1)
    (raw / "batches" / "telemetry_2025-06.csv").write_text(tel.replace("2025-05-", "2025-06-"))
    rep = (raw / "batches" / "repairs_2025-05.csv").read_text().replace("2025-05-", "2025-06-")
    (raw / "batches" / "repairs_2025-06.csv").write_text(rep)
    r = _run(["batch", "2025-06"], env)
    assert r.returncode == 2
    assert "FIX DATA" in (reports / "decisions.md").read_text()
