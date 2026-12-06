"""MLflow tracking + model registry helpers (local SQLite store, no server needed)."""
import json

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature

from fleet.config import (CHAMPION_ALIAS, EXPERIMENT_NAME, MLFLOW_TRACKING_URI, MLRUNS_DIR,
                          REGISTERED_MODEL)
from fleet.features import FEATURES


def setup():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=MLRUNS_DIR.as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)
    return MlflowClient()


def log_and_register(pipe, X_sample, tags):
    """Log the fitted pipeline in the ACTIVE run, register it, and return the new version number."""
    sample = X_sample[FEATURES].head(50)
    try:
        signature = infer_signature(sample, pipe.predict_proba(sample)[:, 1])
    except Exception:  # noqa: BLE001 - a signature is nice to have, never a reason to fail
        signature = None
    info = mlflow.sklearn.log_model(pipe, artifact_path="model", signature=signature,
                                    registered_model_name=REGISTERED_MODEL)
    client = MlflowClient()
    version = getattr(info, "registered_model_version", None)
    if version is None:  # older MLflow: look it up from the run
        run_id = mlflow.active_run().info.run_id
        version = max(int(v.version) for v in client.search_model_versions(f"name='{REGISTERED_MODEL}'")
                      if v.run_id == run_id)
    for k, v in tags.items():
        client.set_model_version_tag(REGISTERED_MODEL, str(version), k, str(v))
    return str(version)


def set_champion(version):
    MlflowClient().set_registered_model_alias(REGISTERED_MODEL, CHAMPION_ALIAS, str(version))


def champion_info():
    """Return (model, tags dict, version) for the current champion, or (None, None, None)."""
    client = MlflowClient()
    try:
        mv = client.get_model_version_by_alias(REGISTERED_MODEL, CHAMPION_ALIAS)
    except Exception:  # noqa: BLE001 - no registered model / alias yet
        return None, None, None
    model = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL}@{CHAMPION_ALIAS}")
    return model, dict(mv.tags), str(mv.version)


def log_json(obj, name):
    mlflow.log_text(json.dumps(obj, indent=2, default=str), name)
