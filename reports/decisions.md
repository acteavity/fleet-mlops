| month | data version | validation | drift | performance | decision | reason |
|---|---|---|---|---|---|---|
| 2025-01..2025-06 | v001 | PASSED | - | holdout AUC 0.816 | FIRST CHAMPION = logreg | highest mean CV AUC among candidates that beat the baseline by >= 0.02 |
| 2025-07 | v002 | PASSED | ACT ['max_engine_temp_c', 'temp_over_ambient', 'days_since_service'] | OK (AUC 0.814) | RETRAIN -> KEEP CHAMPION | AUC gain +0.0012 < 0.01 |
| 2025-08 | v003 | PASSED | ACT ['temp_over_ambient', 'days_since_service'] | OK (AUC 0.828) | RETRAIN -> KEEP CHAMPION | AUC gain +0.0038 < 0.01 |
| 2025-09 | v003 | FAILED | - | - | FIX DATA (pipeline stopped) | 12.8% of telemetry dates are outside 2025-09 (date format change?) |
| 2025-09 | v004 | PASSED | WARN ['days_since_service', 'km_since_service'] | OK (AUC 0.773) | WAIT + INVESTIGATE | WARN on ['days_since_service', 'km_since_service'] |
| 2025-10 | v005 | PASSED | ACT ['max_engine_temp_c', 'temp_over_ambient', 'days_since_service'] | OK (AUC 0.806) | RETRAIN -> KEEP CHAMPION | AUC gain -0.0019 < 0.01 |
| 2025-11 | v006 | PASSED | ACT ['max_engine_temp_c', 'km_today', 'harsh_brake_count', 'temp_over_ambient'] | ACT (AUC 0.760) | RETRAIN -> KEEP CHAMPION | AUC gain +0.0142 ok, but Brier difference interval upper +0.00017 is not below 0 |
| 2025-12 | v007 | PASSED | ACT ['max_engine_temp_c', 'km_today', 'harsh_brake_count', 'temp_over_ambient'] | OK (AUC 0.830) | RETRAIN -> KEEP CHAMPION | AUC gain -0.0011 < 0.01 |
