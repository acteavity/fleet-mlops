# Decision rules (written before looking at the October and November batches)

These rules are fixed **before** any challenger is compared and **before** the October/November
2025 batches were opened. The commit date of this file is the evidence. The same numbers live in
`fleet/config.py`; `tests/test_unit.py::test_decision_rules_file_matches_config` fails if the two
ever disagree.

## 1. Data validation (a failed check stops the pipeline: "FIX DATA")

A monthly batch is rejected, nothing is versioned and nothing is trained, if any of these hold
(after known renames/unit conversions in `fleet/config.py`):

- a required column is missing;
- fewer than 1,500 or more than 10,000 telemetry rows; fewer than 20 or more than 400 repair rows;
- more than 5% exact duplicate rows;
- more than 20% missing in any sensor column after sentinels (-999, 255 °C) become missing;
- the median of a sensor is outside its physical range (catches unit changes), e.g. engine
  temperature 60–130 °C, oil pressure 150–450 kPa, battery 10–15 V;
- more than 1% of rows have a vehicle id not in `vehicles.csv`;
- more than 0.5% of telemetry dates fall outside the month named in the file;
- `planned` has values other than Y/N after normalising yes/no/true/false.

What we do then: read the error, decide whether it is a known kind of change (rename, unit,
format). If it is, add one line to `COLUMN_ALIASES` or `UNIT_CONVERSIONS`, write it in the README
"Cleaning rules", add a test, and rerun. If it is not, the batch waits.

## 2. Drift alert rule

- Reference: the champion's last `REFERENCE_DAYS = 60` days of training rows.
- Each new month is cut into ISO weeks (weeks with < 200 rows are skipped). For each monitored
  feature we compute PSI(reference, week).
- Per feature: **ACT** if the last `ALERT_WINDOWS = 2` weekly PSI values are all ≥ `PSI_ACT = 0.25`;
  **WARN** if they are all ≥ `PSI_WARN = 0.10`; otherwise OK. Overall status = worst feature.
- Performance alert: when a month arrives, the rows from the previous label cutoff to the new
  one get their labels. **ACT** if the champion's AUC on those rows is below its reference AUC by
  `AUC_DROP_ACT = 0.05` or more.

## 3. What happens after the alert

| Status | Decision |
|---|---|
| Validation failed | FIX DATA: pipeline stops, champion unchanged |
| Drift ACT or performance ACT | RETRAIN: train a challenger, apply Rule B |
| Drift WARN only | WAIT + INVESTIGATE: champion unchanged, note the features |
| OK | WAIT: champion unchanged |

The challenger is the champion's model type retrained on the most recent
`RETRAIN_WINDOW_DAYS = 120` labelled days up to the previous label cutoff, so it never sees the
rows it is judged on.

## 4. Promotion rules

**Rule A — first champion (history, January–June 2025).**
Baseline = logistic regression on three features (active fault codes, days since service, engine
temperature). Candidates = logistic regression and histogram gradient boosting on all features.
All models are scored with repeated grouped cross-validation (5 folds × 3 repeats, grouped by
vehicle, same folds for every model). A candidate qualifies if its mean paired AUC gain over the
baseline is ≥ `BASELINE_MIN_GAIN = 0.02` **and** the 95% interval of the gain is above 0. Among
qualifiers, the highest mean CV AUC wins; if the best is within 0.005 AUC of logistic regression,
logistic regression wins (simpler). If none qualifies, the baseline is the champion.

**Rule B — challenger vs champion (each monthly batch with an ACT).**
Both models are scored on the same newly labelled rows (neither trained on them). Promote only if
1. challenger AUC − champion AUC ≥ `PROMOTE_MIN_AUC_GAIN = 0.01`, **and**
2. the 95% interval of the paired per-row Brier difference (challenger − champion) is entirely
   below 0.

If promoted, the challenger's configuration is refitted on the most recent 120 labelled days up to
the new cutoff, registered in MLflow, and the `champion` alias is moved to it.
