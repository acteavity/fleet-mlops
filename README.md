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
| CI | green run: TODO(Tea) link · red run: TODO(Tea) link |

---

## 1. Run it from a fresh clone

Tested on Ubuntu (WSL) with Python 3.11/3.12 (CI uses 3.11). Every command is run from the repo root.

```bash
# 1. clone and enter
git clone https://github.com/<your-user>/fleet-mlops.git
cd fleet-mlops

# 2. pinned environment
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
# optional, for the Prefect DAG view (the pipeline also runs without it):
pip install -r requirements-orchestration.txt

# 3. get the data (not committed; see section 2)
python scripts/get_data.py --source ~/path/to/your/course-repo-clone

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
# or straight from a git URL
python scripts/get_data.py --repo-url https://github.com/<owner>/<course-repo>.git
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
| TODO(Tea): add one line per new problem found in Aug–Dec batches | |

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

**Timing** (`python scripts/timing.py --rows 200`, [`reports/timing.json`](reports/timing.json)):
TODO(Tea): fill in after running, e.g. "batch in process: X ms per row; API one by one: median
Y ms, p95 Z ms, N rows/s; /predict_batch: W s for 200 rows". Reading: one HTTP call per row is
dominated by network + feature lookup overhead; nightly scoring of the whole fleet should use
batch scoring, the API is for one vehicle at a time.

## 9. Tests and CI

`pytest -q` runs 44 tests on synthetic data made by `tests/synth.py` (CI never needs the course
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
- Green run: TODO(Tea) link
- Red run: TODO(Tea) link (commit `<sha>` changed the label window to 15 days; `test_label_window_is_1_to_14_days_after` failed; reverted in `<sha>`)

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
| Baseline (3-feature logreg) | 0.679 | — | 0.700 | 0.219 | 0.087 | 0.254 | 0.273 |
| Logistic regression | 0.758 | +0.079 (+0.063, +0.095), 15/15 folds | **0.816** | 0.401 | 0.070 | 0.395 | 0.424 |
| Gradient boosting | 0.740 | +0.061 (+0.047, +0.076), 15/15 folds | 0.776 | 0.325 | 0.076 | 0.320 | 0.344 |

Rule A picks **logistic regression** (both candidates qualify; it has the highest CV AUC). On the
holdout, champion minus baseline: AUC +0.116 (paired bootstrap 95% CI +0.094 to +0.138), Brier
−0.017 (−0.020 to −0.015). Registered as version 1, trained on all 23,558 labelled rows up to
2025-06-16 ([`reports/champion.json`](reports/champion.json)). TODO(Tea): add the MLflow run id
from `reports/bootstrap_selection.json`.

**(2) Each batch: what the drift check found and what we decided** — full table in
[`reports/decisions.md`](reports/decisions.md); details in `reports/batch_<month>.json`.

| Month | Validation | Drift (features) | Champion AUC on new labels | Decision (rule) |
|---|---|---|---|---|
| Jul 2025 | passed; 18 duplicates, 17 duplicate keys (firmware), 48 sentinels | **ACT**: `temp_over_ambient` (weekly PSI 0.49–0.65); WARN: engine temp, days since service | 0.814 (ref 0.816) → OK | RETRAIN → **KEEP**: challenger +0.001 AUC < 0.01 (Rule B) |
| Aug 2025 | TODO | TODO | TODO | TODO |
| Sep 2025 | TODO | TODO | TODO | TODO |
| Oct 2025 | TODO | TODO | TODO | TODO |
| Nov 2025 | TODO | TODO | TODO | TODO |
| Dec 2025 | TODO | TODO | TODO | TODO |

Reading of July: summer heat raises ambient temperature faster than engine temperature, so the
engine-over-ambient gap moved a lot (seasonal covariate shift). The alert fired as designed, but
the champion's AUC on the newly labelled rows did not fall, and a challenger trained on the most
recent 120 days was not better, so the champion stayed. TODO(Tea): one or two sentences per later
month, especially the month where the planted shift appears.

**(3) What the system cannot do** — see section 13 and the model card.

## 12. Extra (bonus, individual): explainability

`python scripts/explain.py` → [`reports/explainability.json`](reports/explainability.json),
[`reports/explainability.png`](reports/explainability.png). Permutation importance (AUC drop
when a feature is shuffled) for champion v1, on the last 30 labelled days (the champion trained
on these, so values are optimistic):

| Feature | AUC drop |
|---|---|
| 7-day mean oil pressure | 0.126 |
| 7-day mean fuel use | 0.103 |
| vehicle age | 0.024 |
| vehicle type | 0.019 |
| 7-day mean battery voltage | 0.015 |
| oil-pressure trend (7 d − 28 d) | 0.011 |

Sanity check against domain sense: falling oil pressure, rising fuel use and weak batteries are
classic warning signs before engine, cooling and electrical failures, and older vehicles break
more often, so the top drivers make sense. The weights say lower oil pressure → more risk and
higher fuel use → more risk, which is the expected direction. Box trucks get lower risk than vans
and pickups in this synthetic data; we report it but do not explain it.
TODO(Tea): rerun on the final champion and update this table.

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

TODO(Tea, write in your own words). Example: "I used Claude (Anthropic) to profile the data,
draft the pipeline structure, the tests and the documentation, and to explain PSI and paired
comparisons. I ran every step myself, checked the outputs, changed X and Y, and I can explain
every file."
