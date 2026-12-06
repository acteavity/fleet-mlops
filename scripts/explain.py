"""Extra: explainability for the champion (permutation importance + logistic-regression weights).

    python scripts/explain.py
Writes reports/explainability.json and reports/explainability.png.
Permutation importance = how much AUC drops when one feature's values are shuffled, on the most
recent labelled month (rows the champion did not train on when possible).
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fleet import labels, registry, versioning  # noqa: E402
from fleet.config import RANDOM_STATE, REPORTS_DIR  # noqa: E402
from fleet.features import FEATURES, build_features  # noqa: E402


def main():
    registry.setup()
    model, tags, version = registry.champion_info()
    data, manifest = versioning.load_version()
    X = build_features(data["telemetry"], data["repairs"], data["vehicles"])
    X["y"] = labels.make_labels(X, data["repairs"], labels.month_end(manifest["months"][-1])).to_numpy()
    lab = X[X["y"].notna()]
    cutoff = pd.Timestamp(tags["label_cutoff"])
    window = lab[lab["date"] > cutoff]
    note = "rows after the champion's training cutoff"
    if window["y"].nunique() < 2 or len(window) < 500:
        window = lab[lab["date"] > lab["date"].max() - pd.Timedelta(days=30)]
        note = "last 30 labelled days (the champion trained on these: importance is optimistic)"

    res = permutation_importance(model, window[FEATURES], window["y"].astype(int), scoring="roc_auc",
                                 n_repeats=5, random_state=RANDOM_STATE, n_jobs=1)
    imp = (pd.DataFrame({"feature": FEATURES, "auc_drop_mean": res.importances_mean,
                         "auc_drop_std": res.importances_std})
           .sort_values("auc_drop_mean", ascending=False))

    weights = None
    clf = model.named_steps["model"]
    if hasattr(clf, "coef_"):
        names = model.named_steps["prep"].get_feature_names_out()
        weights = (pd.Series(clf.coef_[0], index=names).sort_values(key=np.abs, ascending=False)
                   .head(15).round(3).to_dict())

    top = imp.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(top["feature"], top["auc_drop_mean"], xerr=top["auc_drop_std"], color="#4C78A8")
    ax.set_xlabel("AUC drop when the feature is shuffled")
    ax.set_title(f"Champion v{version} ({tags['model_name']}): permutation importance")
    fig.tight_layout()
    REPORTS_DIR.mkdir(exist_ok=True)
    fig.savefig(REPORTS_DIR / "explainability.png", dpi=130)

    out = {"champion_version": version, "model": tags["model_name"], "rows": int(len(window)), "rows_used": note,
           "permutation_importance": imp.round(4).to_dict(orient="records"),
           "logreg_standardised_weights_top15": weights}
    (REPORTS_DIR / "explainability.json").write_text(json.dumps(out, indent=2))
    print(imp.head(10).to_string(index=False))
    if weights:
        print("\nlargest standardised weights (positive = more risk):")
        for k, v in list(weights.items())[:10]:
            print(f"  {k:40s} {v:+.3f}")


if __name__ == "__main__":
    main()
