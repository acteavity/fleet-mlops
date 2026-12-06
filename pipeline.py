"""The orchestrated pipeline: ingest -> validate -> version -> features/labels -> train/evaluate
-> register -> monitor (drift + performance) -> decide.

Runs as a Prefect flow if Prefect is installed (pip install -r requirements-orchestration.txt),
otherwise as a plain Python script with the same steps in the same order.

    python pipeline.py bootstrap            # history Jan-Jun 2025 -> first champion
    python pipeline.py batch 2025-07        # one monthly batch
    python pipeline.py run-all              # bootstrap if needed, then every batch not yet processed
    python pipeline.py status
"""
import argparse
import json
import sys

import mlflow
import numpy as np
import pandas as pd

from fleet import clean, drift, evaluate, ingest, labels, promotion, registry, validate, versioning
from fleet.config import (AUC_DROP_ACT, BATCH_DIR, DRIFT_FEATURES, HISTORY_DIR, REFERENCE_DAYS,
                          REPORTS_DIR, RETRAIN_WINDOW_DAYS)
from fleet.features import CANDIDATES, FEATURES, build_features, build_pipeline
from fleet.logs import get_logger

log = get_logger("fleet.pipeline")

try:  # Prefect is optional: same code either way
    from prefect import flow
    from prefect import task as _prefect_task
    from prefect.cache_policies import NONE as _NO_CACHE

    def task(fn=None, **kw):
        kw.setdefault("cache_policy", _NO_CACHE)       # do not hash DataFrames/models
        return _prefect_task(fn, **kw) if fn is not None else _prefect_task(**kw)

    HAVE_PREFECT = True
except ImportError:
    HAVE_PREFECT = False

    def task(fn=None, **_):
        return fn if fn is not None else (lambda f: f)

    flow = task


# ----------------------------------------------------------------- tasks
@task
def ingest_and_validate(month, folder, known_vehicles=None, vehicles_raw=None, stored_keys=None):
    """Read (with retries, see fleet/ingest.py), check schema, clean and validate one month.
    Raises DataValidationError on a bad batch: a bad batch is not retried, it is stopped."""
    tel_raw, rep_raw, notes = ingest.load_month(month, folder)
    schema = validate.check_raw_schema(tel_raw, rep_raw, vehicles_raw)
    tel, tstats = clean.clean_telemetry(tel_raw, month)
    tel, tstats["resent_rows_dropped"] = clean.drop_resent_rows(tel, stored_keys, month)
    rep, rstats = clean.clean_repairs(rep_raw, month)
    checks = validate.check_clean_batch(tel, rep, tstats, known_vehicles, month)
    report = {"month": month, "status": "PASSED", "ingest_notes": notes, "schema": schema,
              "cleaning_telemetry": tstats, "cleaning_repairs": rstats, "checks": checks}
    return tel, rep, report


@task
def build_dataset(data):
    """Features for every row + labels. Returns the feature frame with a 'y' column."""
    X = build_features(data["telemetry"], data["repairs"], data["vehicles"])
    months = sorted(data["telemetry"]["date"].dt.strftime("%Y-%m").unique())
    X["y"] = labels.make_labels(X, data["repairs"], labels.month_end(months[-1])).to_numpy()
    return X


def _xy(df):
    """Model input = exactly the FEATURES columns (no ids, no dates, no label)."""
    return df[FEATURES], df["y"].astype(int)


@task
def select_first_champion(X, cutoff, data_version):
    """Bootstrap: baseline vs candidates with repeated grouped CV, then a time holdout."""
    lab = X[X["y"].notna()]
    hold_start = cutoff - pd.Timedelta(days=30)
    train_rows = lab[lab["date"] <= hold_start - pd.Timedelta(days=14)]  # 14-day gap: no label overlap
    hold_rows = lab[lab["date"] > hold_start]

    pipes = {"baseline": build_pipeline("baseline"), **{c: build_pipeline(c) for c in CANDIDATES}}
    Xtr, ytr = _xy(train_rows)
    log.info("repeated grouped CV on %d rows (until %s)", len(Xtr), (hold_start - pd.Timedelta(days=14)).date())
    cv = evaluate.repeated_group_cv(pipes, Xtr, ytr, train_rows["vehicle_id"].to_numpy())
    cv_means = {n: float(np.mean(s)) for n, s in cv.items()}
    gains = {c: evaluate.paired_gain(cv["baseline"], cv[c]) for c in CANDIDATES}
    champ_name, why = promotion.pick_first_champion(gains, cv_means)
    log.info("CV mean AUC %s -> first champion: %s (%s)", cv_means, champ_name, why)

    Xh, yh = _xy(hold_rows)
    holdout, preds = {}, {}
    with mlflow.start_run(run_name="bootstrap-selection") as parent:
        mlflow.set_tags({"stage": "bootstrap", "data_version": data_version})
        mlflow.log_params({"label_cutoff": str(cutoff.date()), "holdout_start": str(hold_start.date()),
                           "cv_splits": 5, "cv_repeats": 3, "rule": "A (DECISION_RULES.md)"})
        for name, pipe in pipes.items():
            with mlflow.start_run(run_name=name, nested=True):
                m = pipe.fit(Xtr, ytr)
                preds[name] = m.predict_proba(Xh)[:, 1]
                holdout[name] = evaluate.metrics(yh, preds[name])
                mlflow.log_param("model", name)
                mlflow.log_metric("cv_auc_mean", cv_means[name])
                mlflow.log_metric("cv_auc_std", float(np.std(cv[name])))
                for k, v in holdout[name].items():
                    mlflow.log_metric(f"holdout_{k}", v)
                if name in gains:
                    mlflow.log_metric("cv_gain_vs_baseline", gains[name]["mean"])
        brier_vs_base = evaluate.paired_brier(preds["baseline"], preds[champ_name], yh)
        boot_vs_base = evaluate.bootstrap_auc_diff(preds["baseline"], preds[champ_name], yh)
        result = {
            "data_version": data_version, "label_cutoff": str(cutoff.date()),
            "train_rows": int(len(Xtr)), "holdout_rows": int(len(Xh)),
            "holdout_window": [str(hold_start.date()), str(cutoff.date())],
            "cv_auc_per_fold": cv, "cv_auc_mean": cv_means, "cv_gain_vs_baseline": gains,
            "holdout": holdout, "champion": champ_name, "reason": why,
            "holdout_champion_vs_baseline": {"auc_diff_bootstrap": boot_vs_base, "brier_diff": brier_vs_base},
            "mlflow_run_id": parent.info.run_id,
        }
        registry.log_json(result, "selection.json")
        for k, v in boot_vs_base.items():
            mlflow.log_metric(f"champion_minus_baseline_auc_{k}", v)
    return champ_name, result


@task
def register_champion(name, X, cutoff, data_version, reference_auc, reason, window_days=None):
    """Refit on the labelled rows up to the cutoff (all of them, or the last `window_days`),
    register, and point the 'champion' alias at it."""
    lab = X[X["y"].notna() & (X["date"] <= cutoff)]
    if window_days:
        lab = lab[lab["date"] > cutoff - pd.Timedelta(days=window_days)]
    Xa, ya = _xy(lab)
    pipe = build_pipeline(name).fit(Xa, ya)
    with mlflow.start_run(run_name=f"register-{name}-{cutoff.date()}"):
        mlflow.log_params({"model": name, "train_rows": len(Xa), "label_cutoff": str(cutoff.date()),
                           "data_version": data_version, "train_window_days": window_days or "all"})
        mlflow.log_metric("reference_auc", reference_auc)
        version = registry.log_and_register(pipe, Xa, {
            "model_name": name, "label_cutoff": str(cutoff.date()), "data_version": data_version,
            "reference_auc": round(reference_auc, 4), "reason": reason,
            "train_window_days": window_days or "all"})
    registry.set_champion(version)
    info = {"registered_model_version": version, "model_name": name, "label_cutoff": str(cutoff.date()),
            "data_version": data_version, "reference_auc": round(reference_auc, 4), "reason": reason,
            "train_window_days": window_days or "all", "train_rows": int(len(Xa))}
    _write("champion", info)
    log.info("registered champion v%s (%s, cutoff %s)", version, name, cutoff.date())
    return version


@task
def monitor(X, champ, tags, month, new_cutoff, prev_cutoff):
    """Drift (weekly PSI vs the champion's last 60 training days) + champion performance on the
    rows that just got their labels."""
    c0 = pd.Timestamp(tags["label_cutoff"])
    ref = X[(X["date"] > c0 - pd.Timedelta(days=REFERENCE_DAYS)) & (X["date"] <= c0)]
    cur = X[X["date"].dt.strftime("%Y-%m") == month]
    table = drift.weekly_psi(ref, cur, DRIFT_FEATURES)
    status, per_feature = drift.drift_status(table, DRIFT_FEATURES)
    score_psi = drift.psi(champ.predict_proba(ref[FEATURES])[:, 1], champ.predict_proba(cur[FEATURES])[:, 1])

    window = X[X["y"].notna() & (X["date"] > prev_cutoff) & (X["date"] <= new_cutoff)]
    perf = None
    perf_status = "OK"
    if len(window) and window["y"].nunique() == 2:
        Xw, yw = _xy(window)
        perf = evaluate.metrics(yw, champ.predict_proba(Xw)[:, 1])
        if perf["auc"] < float(tags["reference_auc"]) - AUC_DROP_ACT:
            perf_status = "ACT"
    return {
        "drift_status": status,
        "drift_by_feature": per_feature,
        "drifted_features": [f for f, s in per_feature.items() if s != "OK"],
        "weekly_psi": table.to_dict(orient="records"),
        "prediction_psi": round(score_psi, 4),
        "reference_window": [str((c0 - pd.Timedelta(days=REFERENCE_DAYS)).date()), str(c0.date())],
        "eval_window": [str((prev_cutoff + pd.Timedelta(days=1)).date()), str(new_cutoff.date())],
        "champion_on_new_labels": perf,
        "performance_status": perf_status,
    }


@task
def challenge(X, champ, tags, new_cutoff, prev_cutoff):
    """Train a challenger (same model type) on the most recent RETRAIN_WINDOW_DAYS labelled days up
    to prev_cutoff, score champion and challenger on the SAME new rows (neither trained on them),
    apply rule B."""
    name = tags["model_name"]
    lab = X[X["y"].notna()]
    train_rows = lab[(lab["date"] <= prev_cutoff) &
                     (lab["date"] > prev_cutoff - pd.Timedelta(days=RETRAIN_WINDOW_DAYS))]
    window = lab[(lab["date"] > prev_cutoff) & (lab["date"] <= new_cutoff)]
    Xtr, ytr = _xy(train_rows)
    Xw, yw = _xy(window)
    chal = build_pipeline(name).fit(Xtr, ytr)
    p_champ, p_chal = champ.predict_proba(Xw)[:, 1], chal.predict_proba(Xw)[:, 1]
    m_champ, m_chal = evaluate.metrics(yw, p_champ), evaluate.metrics(yw, p_chal)
    brier = evaluate.paired_brier(p_champ, p_chal, yw)
    boot = evaluate.bootstrap_auc_diff(p_champ, p_chal, yw)
    promote, why = promotion.should_promote(m_champ["auc"], m_chal["auc"], brier)
    return promote, {"model": name, "challenger_train_rows": int(len(Xtr)),
                     "challenger_train_window": [str((prev_cutoff - pd.Timedelta(days=RETRAIN_WINDOW_DAYS)).date()),
                                                 str(prev_cutoff.date())],
                     "compared_rows": int(len(Xw)),
                     "champion": m_champ, "challenger": m_chal, "paired_brier_diff": brier,
                     "auc_diff_bootstrap": boot, "promote": promote, "reason": why}


# ----------------------------------------------------------------- flows
def _write(name, obj):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / f"{name}.json").write_text(json.dumps(obj, indent=2, default=str))


def _append_decision(row):
    path = REPORTS_DIR / "decisions.md"
    if not path.exists():
        path.write_text("| month | data version | validation | drift | performance | decision | reason |\n"
                        "|---|---|---|---|---|---|---|\n")
    with path.open("a") as f:
        f.write("| " + " | ".join(str(row[k]) for k in
                ["month", "data_version", "validation", "drift", "performance", "decision", "reason"]) + " |\n")


@flow(name="fleet-bootstrap")
def bootstrap():
    registry.setup()
    vehicles_raw = ingest.load_vehicles(HISTORY_DIR)
    vehicles = clean.clean_vehicles(vehicles_raw)
    known = set(vehicles["vehicle_id"])
    tels, reps = [], []
    months = ingest.history_months()
    if not months:
        raise SystemExit(f"no history files in {HISTORY_DIR}: run `python scripts/get_data.py` first")
    for m in months:
        tel, rep, rep_ = ingest_and_validate(m, HISTORY_DIR, known, vehicles_raw)
        _write(f"validation_{m}", rep_)
        tels.append(tel)
        reps.append(rep)
    data = {"telemetry": pd.concat(tels, ignore_index=True),
            "repairs": pd.concat(reps, ignore_index=True), "vehicles": vehicles}
    vid = versioning.save_version(data, months, note="history")
    X = build_dataset(data)
    cutoff = labels.label_cutoff(labels.month_end(months[-1]))
    champ_name, result = select_first_champion(X, cutoff, vid)
    _write("bootstrap_selection", result)
    reference_auc = result["holdout"][champ_name]["auc"]
    register_champion(champ_name, X, cutoff, vid, reference_auc, result["reason"])
    _append_decision({"month": f"{months[0]}..{months[-1]}", "data_version": vid, "validation": "PASSED",
                      "drift": "-", "performance": f"holdout AUC {reference_auc:.3f}",
                      "decision": f"FIRST CHAMPION = {champ_name}", "reason": result["reason"]})
    versioning.mark_processed(months)


@flow(name="fleet-monthly-batch")
def process_batch(month, force=False):
    registry.setup()
    state = versioning.load_state()
    if state["current"] is None:
        raise SystemExit("run `python pipeline.py bootstrap` first")
    if month in state["processed_months"] and not force:
        log.info("%s already processed (data %s); use --force to redo", month, state["current"])
        return
    data, manifest = versioning.load_version()
    known = set(data["vehicles"]["vehicle_id"])
    try:
        stored_keys = pd.MultiIndex.from_frame(data["telemetry"][["vehicle_id", "date"]])
        tel, rep, vreport = ingest_and_validate(month, BATCH_DIR, known, stored_keys=stored_keys)
    except validate.DataValidationError as err:
        _write(f"validation_{month}", {"month": month, "status": "FAILED", "problems": err.problems})
        _append_decision({"month": month, "data_version": state["current"], "validation": "FAILED",
                          "drift": "-", "performance": "-", "decision": "FIX DATA (pipeline stopped)",
                          "reason": "; ".join(err.problems)[:200]})
        raise
    _write(f"validation_{month}", vreport)

    merged = {
        "telemetry": pd.concat([data["telemetry"], tel], ignore_index=True)
            .drop_duplicates(["vehicle_id", "date"], keep="last"),
        "repairs": pd.concat([data["repairs"], rep], ignore_index=True).drop_duplicates("repair_id", keep="last"),
        "vehicles": data["vehicles"],
    }
    months = sorted(set(manifest["months"]) | {month})
    vid = versioning.save_version(merged, months, note=f"+{month}")
    X = build_dataset(merged)

    champ, tags, champ_version = registry.champion_info()
    if champ is None:
        raise SystemExit("no champion in the MLflow registry (was mlflow.db deleted?). "
                         "Start clean: rm -rf data/clean data/state.json mlflow.db mlruns && python pipeline.py run-all")
    prev_month = months[-2] if len(months) > 1 else month
    prev_cutoff = labels.label_cutoff(labels.month_end(prev_month))
    new_cutoff = labels.label_cutoff(labels.month_end(month))
    mon = monitor(X, champ, tags, month, new_cutoff, prev_cutoff)

    decision, reason, challenge_result = "WAIT", "no alert: keep champion", None
    if mon["drift_status"] == "ACT" or mon["performance_status"] == "ACT":
        promote, challenge_result = challenge(X, champ, tags, new_cutoff, prev_cutoff)
        if promote:
            ref_auc = challenge_result["challenger"]["auc"]
            new_version = register_champion(tags["model_name"], X, new_cutoff, vid, ref_auc,
                                            f"promoted after {month}: {challenge_result['reason']}",
                                            window_days=RETRAIN_WINDOW_DAYS)
            decision, reason = f"RETRAIN -> PROMOTE (v{new_version})", challenge_result["reason"]
        else:
            decision, reason = "RETRAIN -> KEEP CHAMPION", challenge_result["reason"]
    elif mon["drift_status"] == "WARN":
        decision, reason = "WAIT + INVESTIGATE", f"WARN on {mon['drifted_features']}"

    out = {"month": month, "data_version": vid, "champion_version_before": champ_version,
           "validation": vreport, "monitoring": mon, "challenge": challenge_result,
           "decision": decision, "reason": reason}
    with mlflow.start_run(run_name=f"batch-{month}"):
        mlflow.set_tags({"stage": "monthly-batch", "month": month, "data_version": vid, "decision": decision})
        mlflow.log_metric("prediction_psi", mon["prediction_psi"])
        if mon["champion_on_new_labels"]:
            mlflow.log_metric("champion_auc_new_labels", mon["champion_on_new_labels"]["auc"])
        if mon["weekly_psi"]:
            for f in DRIFT_FEATURES:
                mlflow.log_metric(f"psi_max_{f}", max(row[f] for row in mon["weekly_psi"]))
        if challenge_result:
            mlflow.log_metric("challenger_auc", challenge_result["challenger"]["auc"])
            mlflow.log_metric("champion_auc", challenge_result["champion"]["auc"])
        registry.log_json(out, f"batch_{month}.json")
        out["mlflow_run_id"] = mlflow.active_run().info.run_id
    _write(f"batch_{month}", out)
    perf = mon["champion_on_new_labels"]
    _append_decision({"month": month, "data_version": vid, "validation": "PASSED",
                      "drift": f"{mon['drift_status']} {mon['drifted_features'] or ''}".strip(),
                      "performance": f"{mon['performance_status']} (AUC {perf['auc']:.3f})" if perf else "n/a",
                      "decision": decision, "reason": reason})
    versioning.mark_processed([month])
    log.info("%s: drift %s, performance %s -> %s", month, mon["drift_status"], mon["performance_status"], decision)


@flow(name="fleet-run-all")
def run_all():
    if versioning.load_state()["current"] is None:
        bootstrap()
    for m in ingest.batch_months():
        process_batch(m)


def status():
    state = versioning.load_state()
    print(json.dumps({"current_data_version": state["current"], "processed_months": state["processed_months"],
                      "batches_available": ingest.batch_months()}, indent=2))
    registry.setup()
    _, tags, version = registry.champion_info()
    print("champion:", version, tags)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bootstrap")
    b = sub.add_parser("batch")
    b.add_argument("month", help="e.g. 2025-07")
    b.add_argument("--force", action="store_true")
    sub.add_parser("run-all")
    sub.add_parser("status")
    a = ap.parse_args()
    log.info("running '%s' (%s)", a.cmd, "Prefect flow" if HAVE_PREFECT else "plain script, Prefect not installed")
    try:
        if a.cmd == "bootstrap":
            bootstrap()
        elif a.cmd == "batch":
            process_batch(a.month, a.force)
        elif a.cmd == "run-all":
            run_all()
        else:
            status()
    except validate.DataValidationError as err:
        log.error("STOPPED: %s", err)
        sys.exit(2)
