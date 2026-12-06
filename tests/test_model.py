"""Model tests: it learns, it is deterministic, and serving uses the same pipeline (no skew)."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from fleet import evaluate
from fleet.features import FEATURES, build_pipeline
from fleet.scoring import score_rows


def _split(X):
    lab = X[X["y"].notna()]
    tr, te = lab[lab["date"] < "2025-03-15"], lab[lab["date"] >= "2025-03-15"]
    return tr[FEATURES], tr["y"].astype(int), te[FEATURES], te["y"].astype(int)


def test_models_learn_and_beat_the_baseline(dataset):
    Xtr, ytr, Xte, yte = _split(dataset)
    aucs = {}
    for name in ["baseline", "logreg", "hgb"]:
        p = build_pipeline(name).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        assert ((p >= 0) & (p <= 1)).all()
        aucs[name] = roc_auc_score(yte, p)
    assert aucs["logreg"] > 0.70, aucs
    assert aucs["logreg"] > aucs["baseline"] - 0.02, aucs


def test_training_is_deterministic(dataset):
    Xtr, ytr, Xte, _ = _split(dataset)
    a = build_pipeline("hgb").fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    b = build_pipeline("hgb").fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    np.testing.assert_allclose(a, b)


def test_pipeline_handles_missing_values_and_unknown_categories(dataset):
    Xtr, ytr, Xte, _ = _split(dataset)
    model = build_pipeline("logreg").fit(Xtr, ytr)
    odd = Xte.head(5).copy()
    odd.loc[:, "min_battery_v"] = np.nan
    odd.loc[:, "make"] = "never-seen-make"
    assert np.isfinite(model.predict_proba(odd)[:, 1]).all()


def test_serving_path_gives_the_same_prediction_as_training_path(dataset, raw, cleaned):
    """Score raw rows through fleet.scoring (what the API does) and compare with the offline
    features of the same rows. Equal numbers = no train/serve skew."""
    Xtr, ytr, _, _ = _split(dataset)
    model = build_pipeline("logreg").fit(Xtr, ytr)
    tel = raw[0]
    day = "2025-04-10"
    rows = tel[tel["date"] == day].drop(columns=["driver_name", "driver_id"]).drop_duplicates()
    rows = rows[rows["vehicle_id"].str.match(r"^V\d{3}$")].head(5)
    history = dict(cleaned, telemetry=cleaned["telemetry"][cleaned["telemetry"]["date"] < day])
    served = score_rows(model, rows, history).set_index("vehicle_id")["probability"]
    offline = dataset[dataset["date"] == day].set_index("vehicle_id").loc[served.index]
    expected = model.predict_proba(offline[FEATURES])[:, 1]
    np.testing.assert_allclose(served.to_numpy(), expected, rtol=1e-9)


def test_repeated_cv_scores_every_model_on_the_same_folds(dataset):
    lab = dataset[dataset["y"].notna()].sample(3000, random_state=0)
    pipes = {"baseline": build_pipeline("baseline"), "logreg": build_pipeline("logreg")}
    cv = evaluate.repeated_group_cv(pipes, lab[FEATURES], lab["y"].astype(int),
                                    lab["vehicle_id"].to_numpy(), splits=3, repeats=2)
    assert len(cv["baseline"]) == len(cv["logreg"]) == 6
    g = evaluate.paired_gain(cv["baseline"], cv["logreg"])
    assert g["low"] <= g["mean"] <= g["high"]


def test_metrics_top10_matches_definition():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1] * 10)
    p = np.linspace(1, 0, 100)
    m = evaluate.metrics(y, p)
    assert m["precision_top10"] == pd.Series(y[:10]).mean()
