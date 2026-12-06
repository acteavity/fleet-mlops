| month | data version | validation | drift | performance | decision | reason |
|---|---|---|---|---|---|---|
| 2025-01..2025-06 | v001 | PASSED | - | holdout AUC 0.816 | FIRST CHAMPION = logreg | highest mean CV AUC among candidates that beat the baseline by >= 0.02 |
| 2025-07 | v002 | PASSED | ACT ['max_engine_temp_c', 'temp_over_ambient', 'days_since_service'] | OK (AUC 0.814) | RETRAIN -> KEEP CHAMPION | AUC gain +0.0012 < 0.01 |
| 2025-08 | v003 | PASSED | ACT ['temp_over_ambient', 'days_since_service'] | OK (AUC 0.828) | RETRAIN -> KEEP CHAMPION | AUC gain +0.0038 < 0.01 |
