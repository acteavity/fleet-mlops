# Fleet maintenance: unplanned-repair risk (ITS 58100 final project)

Predict which delivery vehicles will have an **unplanned repair 1–14 days after a given day**, so
maintenance can service them first. The model is deliberately simple; the project is the system
around it: reproducible runs, ingestion with retries, validation that fails loudly, versioned
data with rollback, a written promotion rule, MLflow tracking and registry, an API with an API
key, tests in CI, an orchestrated pipeline, drift monitoring, a model card and a threat model.

Data: **synthetic fleet data supplied by the course** (200 vehicles, January–December 2025).
Nothing here describes real vehicles or real people.

| | |
|---|---|
| Author | Hoang Thien Thanh Le (Tea), working alone (one extra done for bonus: explainability) |
| Rules written before the Oct/Nov batches | [`DECISION_RULES.md`](DECISION_RULES.md) (see its commit date) |
| Model card | [`docs/model_card.md`](docs/model_card.md) |
| Threat model | [`docs/threat_model.md`](docs/threat_model.md) |
| Evidence files | [`reports/`](reports/) (every number below links to one) |
| CI | [green run](https://github.com/acteavity/fleet-mlops/actions/runs/47611710205) · [red run](https://github.com/acteavity/fleet-mlops/actions/runs/47611896826) |

---

## 1. Run it from a fresh clone

Tested on Ubuntu (WSL) with **Python 3.11** (CI uses 3.11 too). Every command is run from the repo root.
The pins (numpy 1.26, MLflow 2.14) have no wheels for Python 3.13; if `python3 --version` shows 3.13,
use the `uv` lines below, which download Python 3.11 for this project only.

```bash
# 1. clone and enter
git clone https://github.com/acteavity/fleet-mlops.git
cd fleet-mlops

# 2. pinned environment
python3 -m venv .venv            # Python 3.11 or 3.12
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
# if your python3 is 3.13, instead:
#   curl -LsSf https://astral.sh/uv/install.sh | sh
#   ~/.local/bin/uv venv --python 3.11 .venv && source .venv/bin/activate
#   ~/.local/bin/uv pip install -r requirements.txt
# optional, for the Prefect DAG view (the pipeline also runs without it):
pip install -r requirements-orchestration.txt

# 3. get the data (not committed; see section 2)
python scripts/get_data.py --repo-url https://github.com/MLOps-class/mlops-course-material.git

# 4. run the whole pipeline: history -> first champion -> every monthly batch
python pipeline.py run-all

# 5. tests
pytest -q

# 6. serve the registered champion
export FLEET_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(24))')"
uvicorn serve.app:app --host 127.0.0.1 --port 8000
```

In a second terminal (same folder, venv active, same `FLEET_API_KEY`):

```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/predict \
     -H "X-API-Key: $FLEET_API_KEY" -H "Content-Type: application/json" \
     -d @scripts/example_request.json
python scripts/timing.py --rows 200        # batch vs API timing -> reports/timing.json
python scripts/explain.py                  # extra: explainability -> reports/explainability.*
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000   # browse runs and the registry
```

Start again from nothing: `rm -rf data/clean data/state.json mlflow.db mlruns logs && python pipeline.py run-all`.

## 2. Get the data

The course repo holds the files in `project/data/history` (January–June 2025 + `vehicles.csv`)
and `project/data/batches` (one telemetry and one repairs file per month, July–December).
`scripts/get_data.py` copies them into `data/raw/` (gitignored). It never edits the originals.

```bash
# from your local clone of the course repo (pull it first: git pull upstream main)
python scripts/get_data.py --source ~/teaganle
# or straight from the course repo
python scripts/get_data.py --repo-url https://github.com/MLOps-class/mlops-course-material.git
```

## 3. What is in the repo

```
pipeline.py               orchestrated pipeline (Prefect flow if installed, plain script otherwise)
fleet/config.py           every path, threshold and rule in one place
fleet/ingest.py           read with retries, known renames/unit fixes, drop personal data
fleet/clean.py            row-level cleaning rules
fleet/validate.py         checks that stop the pipeline on a bad batch
fleet/versioning.py       immutable dataset versions with SHA-256 manifests + rollback
fleet/labels.py           the target, and which rows are still unlabelled
fleet/features.py         point-in-time features + the ONE sklearn pipeline (train and serve)
fleet/evaluate.py         metrics, repeated grouped CV, paired comparisons
fleet/promotion.py        Rule A (first champion) and Rule B (challenger vs champion)
fleet/drift.py            PSI, weekly windows, the alert rule
fleet/registry.py         MLflow tracking + model registry (alias "champion")
fleet/scoring.py          raw rows -> features -> probability (used by the API and batch scoring)
serve/app.py              FastAPI service with input validation and an API key
scripts/                  get_data, timing, explain, example request
tests/                    data, unit, model, API and end-to-end tests (synthetic data)
reports/                  evidence: validation, selection, batch decisions, data versions
docs/                     model card, threat model
```

## 4. The pipeline

`python pipeline.py run-all` runs these steps (Prefect shows them as a DAG):

1. **Ingest** each month: read with up to 3 attempts (back-off, every failure logged in
   `logs/pipeline.log`), lower-case column names, apply known renames and unit conversions, drop
   `driver_name` and `driver_id`. Try `FLAKY_READS=2 python pipeline.py batch 2025-08 --force` to
   see the retries.
2. **Validate** (schema before cleaning, then volumes, units, missing shares, ids, dates after
   cleaning). A failure raises `DataValidationError`, writes `reports/validation_<month>.json`
   with status FAILED, adds a "FIX DATA" row to [`reports/decisions.md`](reports/decisions.md),
   and exits with code 2. Nothing is versioned or trained.
3. **Version** the full cleaned dataset as `data/clean/vNNN/` with a manifest of SHA-256 hashes;
   all manifests are copied to [`reports/data_versions.json`](reports/data_versions.json) (in git).
4. **Features and labels** (point in time; see section 6).
5. **Bootstrap only:** compare baseline and candidates (Rule A), register the first champion.
6. **Each batch:** monitor drift and performance, decide (WAIT / INVESTIGATE / RETRAIN), apply
   Rule B, register and move the `champion` alias if promoted.

Single steps: `python pipeline.py bootstrap`, `python pipeline.py batch 2025-08`,
`python pipeline.py status`. Rerunning a processed month does nothing unless `--force`.
Roll back the data: `python -m fleet.versioning list`, `python -m fleet.versioning rollback v003`.

## 5. Cleaning rules

Found by profiling the history and the July batch; each one is tested in `tests/test_data.py`.

| Problem found | Rule |
|---|---|
| Vehicle ids written as `v001`, `V-001`, ` V001 ` | normalise to `V` + 3 digits |
| Exact duplicate rows (~0.8% per month) | drop |
| Same vehicle and day twice with different values (July: two `firmware_version` values) | keep the last row |
| `-999` in temperature, oil, battery, tyre, fuel; `255` in engine temperature | sensor did not report → missing |
| Impossible values (e.g. `km_today` < 0 or > 1,000; battery outside 8–16 V) | → missing |
| Odometer glitches (a reading > 5,000 km away from the median of the vehicle's previous 5) | → missing, then last good reading carried forward (past only) |
| Driver names in odd case/spaces; names are personal data | column dropped at ingestion |
| `repair_type` in mixed case (`COOLING`) | lower-case |
| `planned` as yes/no/true/false/1/0 | Y/N |
| New column `firmware_version` (July) | kept in clean data, not a feature (it did not exist before July) |
| Missing sensor values left after cleaning | median imputation inside the model pipeline (fitted on training rows only) |
| September 2025 batch re-sends 27–31 August (636 rows identical to rows already stored) | rows dated before the batch month whose (vehicle, date) is already stored are dropped; unknown earlier rows still fail validation ([first run: FAILED](reports/decisions.md), fixed in commit `ab4c14a`) |
| October 2025: engine temperature sent in °F as `max_engine_temp_f`; dates as `mm/dd/yyyy` | converted to °C by `UNIT_CONVERSIONS`; the date parser picks the format that puts the dates inside the batch month |

Known renames/unit changes handled automatically are listed in `COLUMN_ALIASES` and
`UNIT_CONVERSIONS` in `fleet/config.py`. Unknown changes stop the pipeline on purpose.

## 6. Target, features and leakage

- **Target:** 1 if the vehicle has a repair with `planned = N` dated 1–14 days **after** the row
  (a same-day repair does not count). Built from the repair log in `fleet/labels.py`.
- **Unlabelled rows:** a row dated after (last repair date we have − 14 days) cannot know its
  outcome yet. It is never used for training or evaluation; it gets a label when the next month's
  repairs arrive.
- **Features** (`fleet/features.py`): that day's readings; 7-day means of engine temperature, oil
  pressure, battery, tyre pressure and fuel use; 7-day max fault codes; 7-day harsh events and km;
  7-day minus 28-day trends; engine temperature over ambient; days and km since the last service;
  unplanned repairs in the previous 90 days and days since the last one (repairs strictly
  **before** the day); vehicle age, type, make, depot, fuel type.
- **Point in time:** every feature for (vehicle, date) uses only rows dated on or before that
  date. `tests/test_unit.py::test_features_are_point_in_time` rebuilds features with all future
  rows and repairs removed and checks nothing changes.
- **Not features:** driver name and id, anything from repairs after the date, `firmware_version`.

## 7. Evaluation and promotion

Rules are in [`DECISION_RULES.md`](DECISION_RULES.md), committed before the comparison was run.

- **Baseline:** logistic regression on 3 features (fault codes, days since service, engine temp).
- **Candidates:** logistic regression and histogram gradient boosting on all features.
- **Comparison:** repeated grouped CV, 5 folds × 3 repeats grouped by vehicle, the same folds for
  every model, paired AUC differences with a 95% t-interval. Then a **time holdout** (last 30
  labelled days, with a 14-day gap so no training label overlaps the holdout) for honest numbers.
- **Tracked in MLflow:** experiment `fleet-unplanned-repair` (one parent run `bootstrap-selection`
  with a nested run per model; one run per batch; one run per registration). Registered model
  `fleet-unplanned-repair`, alias `champion`. Model version tags hold the label cutoff, the data
  version and the reference AUC.

## 8. Serving

`serve/app.py` loads `models:/fleet-unplanned-repair@champion` when the server starts.

- `POST /predict` takes one vehicle-day of **raw** telemetry. The server adds that vehicle's stored
  recent history and runs the **same** cleaning + feature code + fitted pipeline as training
  (`fleet/scoring.py`), so there is no train/serve skew; `tests/test_model.py` checks the API path
  and the offline path give identical probabilities.
- Input validation (pydantic): physical ranges, id pattern, real dates; unknown fields are
  rejected, so `driver_name` cannot be sent; unknown vehicles get 422.
- API key: header `X-API-Key`, compared in constant time with `FLEET_API_KEY` from the
  environment. No key in the repo. `/health` needs no key.
- `POST /predict_batch` takes up to 1,000 rows.
- `service_soon` is `probability >= 0.30`.

**Timing** (`python scripts/timing.py --rows 200`, 170 vehicles with complete readings on the last
day, champion v1, laptop + WSL; [`reports/timing.json`](reports/timing.json)):

| Way of scoring 170 vehicles | Total | Per vehicle |
|---|---|---|
| Batch, in process (`fleet.scoring.score_rows`) | 0.16 s | 0.95 ms |
| API `/predict_batch`, one request | 0.23 s | 1.4 ms |
| API `/predict`, one request per vehicle | 16.5 s | median 90 ms, p95 122 ms (10 rows/s) |

Reading: one request per vehicle is about 100 times slower, because every call pays for HTTP,
input validation and a lookup of that vehicle's history. Nightly scoring of the whole fleet should
run as a batch; `/predict` is for one vehicle at a time (for example a mechanic checking a truck).

## 9. Tests and CI

`pytest -q` runs 45 tests on synthetic data made by `tests/synth.py` (CI never needs the course
files):

- **data** (`test_data.py`): id normalisation, sentinels, duplicates, date formats, personal
  data dropped, renames/unit fixes, read retries, every validation rule fails loudly, versioning
  + rollback + tamper detection;
- **unit** (`test_unit.py`): label window edges, censoring, point-in-time features, PSI, alert
  rule, promotion rules, DECISION_RULES.md matches the code;
- **model** (`test_model.py`): learns and beats the baseline, deterministic, handles missing values
  and unseen categories, no train/serve skew;
- **API** (`test_api.py`): key required, bad input rejected, unknown vehicle rejected, batch;
- **end to end** (`test_pipeline_e2e.py`): the whole pipeline with MLflow in a temp folder, rerun
  is idempotent, a renamed column stops it with exit code 2.

GitHub Actions: [`.github/workflows/ci.yml`](.github/workflows/ci.yml) on every push and PR.
- Green run: <https://github.com/acteavity/fleet-mlops/actions/runs/47611710205> (commit `e02ae7f`, all tests pass)
- Red run: <https://github.com/acteavity/fleet-mlops/actions/runs/47611896826> — commit `5db4ee7` changed the label window to 15 days; `test_label_window_is_1_to_14_days_after` failed; reverted in `054432d`.
- A real red run also happened: the first push ([run](https://github.com/acteavity/fleet-mlops/actions/runs/47605558020)) failed because MLflow 2.14 needs `pkg_resources`; fixed by pinning `setuptools`, `SQLAlchemy` and `alembic` in `053c40d`.

## 10. Monitoring and drift

- Reference: the champion's last 60 training days. Each new month is split into ISO weeks; PSI per
  monitored feature per week; alert per feature if the last 2 weeks are both over the level
  (WARN ≥ 0.10, ACT ≥ 0.25). Also the PSI of the champion's scores.
- Performance: AUC of the champion on rows that just received labels vs its reference AUC
  (ACT if it falls by 0.05 or more).
- Everything per batch is in `reports/batch_<month>.json` and in the MLflow run `batch-<month>`.

## 11. Results and decisions

**(1) Baseline vs champion on the same data** — [`reports/bootstrap_selection.json`](reports/bootstrap_selection.json)

Training rows: 17,448 (Jan 1 – May 3, 2025). Holdout: 4,138 rows, May 17 – Jun 16, 2025, positive
rate 9.3%. Repeated grouped CV (15 folds, same folds for all models):

| Model | CV AUC mean | Paired gain vs baseline (95% CI) | Holdout AUC | Holdout PR-AUC | Brier | Precision @ top 10% | Recall @ top 10% |
|---|---|---|---|---|---|---|---|
| Baseline (3-feature logreg) | 0.676 | — | 0.700 | 0.219 | 0.087 | 0.254 | 0.273 |
| Logistic regression | 0.759 | +0.083 (+0.071, +0.095), 15/15 folds | **0.816** | 0.401 | 0.070 | 0.395 | 0.424 |
| Gradient boosting | 0.754 | +0.078 (+0.065, +0.091), 15/15 folds | 0.780 | 0.342 | 0.075 | 0.329 | 0.354 |

Rule A picks **logistic regression** (both candidates qualify; it has the highest CV AUC). On the
holdout, champion minus baseline: AUC +0.116 (paired bootstrap 95% CI +0.094 to +0.138), Brier
−0.017 (−0.020 to −0.015). Registered as version 1, trained on all 23,558 labelled rows up to
2025-06-16 ([`reports/champion.json`](reports/champion.json)); MLflow run `bootstrap-selection`
id `116e1a50eb544b379eaae5e230de6a25` (commit `b739e86`).

**(2) Each batch: what the drift check found and what we decided** — full table in
[`reports/decisions.md`](reports/decisions.md); details in `reports/batch_<month>.json`.

| Month | Validation (cleaning) | Drift: features at ACT/WARN | Champion AUC on new labels (ref 0.816) | Challenger vs champion | Decision (rule) | MLflow run / commit |
|---|---|---|---|---|---|---|
| Jul | passed; 18 duplicates, 17 duplicate keys (firmware), 48 sentinels | ACT: engine temp, temp over ambient, days since service | 0.814 → OK | +0.001 AUC | RETRAIN → **KEEP** (gain < 0.01) | `888e68ca…` / `6be2adb` |
| Aug | passed; 33 duplicates, 56 sentinels | ACT: temp over ambient, days since service | 0.828 → OK | +0.004 AUC | RETRAIN → **KEEP** (gain < 0.01) | `a411d400…` / `73f543e` |
| Sep (1st run) | **FAILED**: 12.8% of dates outside September | – | – | – | **FIX DATA**, pipeline stopped (exit 2) | – / `08d99e7` |
| Sep | passed after new rule; 636 re-sent August rows dropped | WARN: days and km since service | 0.773 → OK | not trained | **WAIT + INVESTIGATE** | `20e6af73…` / `540735b` |
| Oct | passed; °F converted, `mm/dd/yyyy` parsed | ACT: engine temp, temp over ambient, days since service | 0.806 → OK | −0.002 AUC | RETRAIN → **KEEP** | `71ae21e4…` / `b49bf78` |
| **Nov** | passed | **ACT: km today, engine temp, temp over ambient; WARN: harsh braking** | **0.760 → ACT** (drop 0.056 ≥ 0.05) | **+0.014 AUC** (95% CI +0.006 to +0.023), Brier diff CI −0.0029 to **+0.0002** | RETRAIN → **KEEP** (Brier rule not met) | `3fa132dd…` / `607ec30` |
| Dec | passed | ACT: km today, harsh braking, engine temp, temp over ambient | 0.830 → OK | −0.001 AUC | RETRAIN → **KEEP** | `e9a42af8…` / `e02ae7f` |

Reading.
- **Seasonal drift (Jul–Oct).** Ambient temperature rises then falls faster than engine
  temperature, so the engine-over-ambient gap moves every month (weekly PSI up to 2.7). The alert
  fires as designed, but the champion's AUC on newly labelled rows stays within 0.05 of its
  reference and a challenger trained on the last 120 days is never 0.01 better, so the champion
  stays. Lesson: a seasonal feature makes the drift alert noisy; performance on new labels is the
  better trigger.
- **The data problems.** September re-sent five days of August; validation stopped the pipeline
  instead of training on duplicated days, we wrote one rule, added a test and reran. October changed
  units and date format; the known-change rules handled it, and the unit-range checks would have
  stopped it otherwise.
- **The shift (November–December).** Peak season: median km per day 90 → 126, cargo load 40% → 60%,
  harsh braking +45% ([`reports/batch_2025-11.json`](reports/batch_2025-11.json)). Drift on `km_today`
  reached PSI 0.23–0.36 every week and the champion's AUC fell to 0.760, so both alerts fired.
  The challenger was clearly better on AUC (+0.014, interval above 0) but its calibration was not
  clearly better (Brier interval crosses 0 by 0.0002), so Rule B kept the champion. We report it as
  the rule says, without changing the rule afterwards. In December the champion's AUC recovered to
  0.830 on the new labels. If November-style drops came back, the next step would be a challenger
  trained with more peak-season data or recalibrated, still judged by Rule B.

**(3) What the system cannot do** — see section 13 and the model card.

## 12. Extra (bonus, individual): explainability

`python scripts/explain.py` → [`reports/explainability.json`](reports/explainability.json),
[`reports/explainability.png`](reports/explainability.png). Permutation importance (AUC drop when a
feature is shuffled, 5 repeats) for champion v1 on the 25,828 labelled rows **after** its training
cutoff (July–December), so the numbers are not inflated by training data:

| Feature | AUC drop |
|---|---|
| 7-day mean oil pressure | 0.130 |
| 7-day mean fuel use | 0.106 |
| vehicle type | 0.022 |
| 7-day mean battery voltage | 0.014 |
| vehicle age | 0.013 |
| fuel use today | 0.009 |

Sanity check against domain sense: falling oil pressure, rising fuel use and weak batteries are
classic warning signs before engine, cooling and electrical failures, and older vehicles break more
often, so the top drivers make sense. The standardised weights give the expected directions:
lower oil pressure → more risk (−0.72), higher fuel use → more risk (+0.74). Box trucks get lower
risk than vans and pickups in this synthetic data; we report it but do not explain it. None of the
top features is a peak-season feature (km per day, cargo), which fits the November AUC drop: the
model has no signal for the new driving pattern.

## 13. Limits (what this model cannot do)

- It ranks vehicle-days by risk; it does not say **what** will break or **when** inside the 14 days.
- About 60% of unplanned repairs in the holdout are **not** in the top 10% of scores (recall@10% = 0.42).
- Trained on 6 months of one synthetic fleet (winter to summer). It has never seen autumn or
  winter-to-summer transitions twice; seasonal patterns may be learnt as signal.
- Rows from the newest 14 days are unlabelled, so the newest month is always evaluated late.
- Probabilities are calibrated only roughly (Brier 0.070); the 0.30 threshold is a starting point,
  not a tuned maintenance policy.
- Vehicles not in `vehicles.csv` cannot be scored.
- It must not be used to judge or rank individual drivers (driver data is removed).

## 14. AI disclosure

I used Claude (Anthropic) as an assistant throughout this project. Claude profiled the course data
to find the problems listed in section 5, drafted the code structure, the tests, the CI workflow
and the first versions of this README, the model card and the threat model, and explained PSI,
grouped cross-validation and paired comparisons to me. When a batch failed (September) or the
environment broke (Python 3.13, MLflow needing `pkg_resources`), it diagnosed the cause and wrote
the fix. I set up the repository and the environment, ran every pipeline step, test, API call and
script on my own machine, committed the decision rules before running the October and November
batches, checked the outputs against `reports/`, and made the decisions recorded in section 11.
