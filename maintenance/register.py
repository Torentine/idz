import json

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from maintenance.config import MODEL
from maintenance.dataset import feature_names, store_reference


def versions():
    try:
        return list(MlflowClient().search_model_versions(f"name = '{MODEL}'"))
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        return []


def current_version(stage):
    matching = [item for item in versions() if item.current_stage == stage]
    return max(matching, key=lambda item: int(item.version), default=None)


def register(model_info, stage, reference):
    client = MlflowClient()
    try:
        client.create_registered_model(MODEL)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_ALREADY_EXISTS":
            raise

    matches = [item for item in versions() if item.run_id == model_info["run_id"]]
    if matches:
        item = max(matches, key=lambda item: int(item.version))
    else:
        item = client.create_model_version(
            MODEL,
            model_info["model_uri"],
            run_id=model_info["run_id"],
            tags={
                "threshold": str(model_info["threshold"]),
                "features": json.dumps(feature_names(reference)),
                "algorithm": model_info["algorithm"],
                "window_sha256": model_info["window_sha256"],
                "code_sha256": model_info["code_sha256"],
            },
            description=f"Validation ROC-AUC {model_info['metrics']['roc_auc']:.4f}",
        )
    store_reference(item.version, reference)
    if item.current_stage == "None":
        item = client.transition_model_version_stage(MODEL, item.version, stage, True)
    elif item.current_stage != stage:
        raise RuntimeError(f"Version {item.version} is already in {item.current_stage}")
    return {"version": str(item.version), "stage": item.current_stage, "run_id": item.run_id}
