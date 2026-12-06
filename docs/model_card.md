# Model card: fleet unplanned-repair risk

**Model.** Predicts the probability that a vehicle has an unplanned repair (repair log
`planned = N`) dated 1–14 days after a given day. Registered in MLflow as
`fleet-unplanned-repair`, alias `champion`. Version 1 (bootstrap): logistic regression on 36
point-in-time features, trained on 23,558 labelled vehicle-days up to 2025-06-16.
No later batch promoted a new champion (July–December 2025: every challenger failed Rule B), so version 1 is still the champion.

| On the same holdout (May 17 – Jun 16, 2025, 4,138 rows) | AUC | PR-AUC | Brier | Precision @ top 10% | Recall @ top 10% |
|---|---|---|---|---|---|
| Baseline: 3-feature logistic regression | 0.700 | 0.219 | 0.087 | 0.254 | 0.273 |
| Champion v1: logistic regression | **0.816** | 0.401 | 0.070 | 0.395 | 0.424 |

Source: `reports/bootstrap_selection.json`.

**Intended use.** A maintenance planner ranks vehicles each day and books the highest-risk ones
for an inspection before they break down. Output is a ranking aid used together with mechanics'
judgment.
**Must not be used for:** judging, ranking, paying or disciplining **drivers**; deciding that a
vehicle is safe to drive (a low score is not a safety check); insurance or resale decisions;
any real fleet (it was trained on synthetic data).

**Data.** Synthetic fleet data supplied by the course: 200 vehicles, daily telemetry (about 4,000
to 4,500 rows a month) and a repair log (80–110 rows a month), January–June 2025 for training,
then monthly batches. Known problems and what we did: duplicate rows and duplicate vehicle-days
(dropped, last kept), ids written in several ways (normalised), sentinel values -999/255 and
impossible values (set missing), odometer glitches (set missing, carried forward from the past),
inconsistent text in `repair_type`/`planned` (normalised), a new `firmware_version` column in July
(kept, not a feature). Full list: README section 5.

**Performance after deployment** (newly labelled rows each month, `reports/batch_*.json`): AUC 0.814
(Jul), 0.828 (Aug), 0.773 (Sep), 0.806 (Oct), **0.760 (Nov, peak-season shift)**, 0.830 (Dec).

**Limits.** Ranks risk; does not say what will fail or exactly when. Misses about 58% of
unplanned repairs if only the top 10% are serviced. Six months of training history covers one
season change only; the July batch already shows a large seasonal shift in engine-minus-ambient
temperature. The newest 14 days cannot be evaluated until the next month's repairs arrive. AUC
does not show the cost of a missed breakdown vs an unnecessary inspection, and it does not show
how the model does for rare vehicle types.

**PII and privacy.** The telemetry contains `driver_name` and `driver_id`. Names are invented but
treated as real personal data: both columns are removed at ingestion (`fleet/ingest.py`), so they
never reach the cleaned data, the dataset versions, the features, the logs, MLflow, or the model.
The API rejects any request that contains a driver field. No examples in this card or the README
contain driver data.

**Bias and fairness risks.** No person is scored, but two indirect risks exist. (1) If drivers are
assigned to depots or vehicle types, a depot with high scores could be blamed on its drivers; the
model must not be used that way. (2) Vehicle type, make and depot are features; groups with fewer
vehicles (hybrids: 30 of 200) get less reliable scores, so some vehicles may be serviced too late.
Not yet checked: AUC by depot and by vehicle type (a next step).

**Threat model.** Summary below; full version in `docs/threat_model.md`.

| Threat | Defence |
|---|---|
| Bad input to the API | pydantic ranges, id pattern, unknown fields rejected, unknown vehicles 422 |
| Bad or poisoned batch | validation stops the pipeline; versioned data with hashes and rollback; promotion needs a measured gain |
| Leaked API key | key only in the environment, `.env` in `.gitignore`, constant-time check, rotate by restarting with a new key |
| Stolen model | only aggregate patterns of synthetic data, no personal data inside; MLflow store kept local and gitignored |

**Monitoring.** Weekly PSI on 12 features against the champion's last 60 training days and the
PSI of the scores; champion AUC on newly labelled rows each month. Alert rule: per feature, ACT if
the last 2 weekly PSI values are both ≥ 0.25, WARN if both ≥ 0.10; performance ACT if AUC drops by
≥ 0.05 from the reference. ACT → train a challenger on the most recent 120 days and apply Rule B
(gain ≥ 0.01 AUC and a paired Brier interval below 0). Rules: `DECISION_RULES.md`.
