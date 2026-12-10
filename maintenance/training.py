import hashlib
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from maintenance.config import DATA, SEED, TARGET, file_hash, limit, read_json, write_json
from maintenance.dataset import feature_names, read_window
from maintenance.metrics import select_threshold, summary
from maintenance.register import current_version, register

ALGORITHMS = ["lr", "dt", "rf", "et", "lightgbm", "xgboost"]
CV_EXPERIMENT = "Scania APS - PyCaret CV"
MODEL_EXPERIMENT = "Scania APS - registered candidates"


def code_hash():
    repo = Path(__file__).resolve().parents[1]
    files = sorted((repo / "maintenance").glob("*.py")) + [repo / "app.py", repo / "requirements.txt"]
    return hashlib.sha256("".join(file_hash(path) for path in files).encode()).hexdigest()


def split(frame, validation_fraction):
    return train_test_split(
        frame, test_size=validation_fraction, stratify=frame[TARGET], random_state=SEED
    )


def log_selected(model, algorithm, train, calibration, validation, data_hash, directory):
    features = feature_names(train)
    x = train[features].astype(float)
    cal_score = model.predict_proba(calibration[features].astype(float))[:, 1]
    cutoff = select_threshold(calibration[TARGET], cal_score)
    validation_score = model.predict_proba(validation[features].astype(float))[:, 1]
    stats = summary(validation[TARGET], validation_score >= cutoff, validation_score)
    source = code_hash()

    mlflow.set_experiment(MODEL_EXPERIMENT)
    with mlflow.start_run(run_name=algorithm) as run:
        mlflow.set_tags({"window_sha256": data_hash, "code_sha256": source})
        mlflow.log_params({
            "algorithm": algorithm, "threshold": cutoff, "seed": SEED,
            "train_rows": len(train), "calibration_rows": len(calibration),
            "validation_rows": len(validation),
        })
        mlflow.log_metrics({
            f"validation_{key}": value
            for key, value in stats.items() if isinstance(value, (int, float))
        })
        mlflow.log_dict(stats, "validation.json")
        pipeline_params = model.steps[-1][1].get_params()
        mlflow.log_dict({key: str(value) for key, value in pipeline_params.items()}, "estimator_params.json")
        leaderboard = directory / "leaderboard.csv"
        if leaderboard.exists():
            mlflow.log_artifact(str(leaderboard))
        cutoff_example = x.head(3)
        info = mlflow.sklearn.log_model(
            model,
            artifact_path="pipeline",
            signature=infer_signature(cutoff_example, model.predict_proba(cutoff_example)),
            pyfunc_predict_fn="predict_proba",
            pip_requirements=str(Path(__file__).resolve().parents[1] / "requirements.txt"),
        )

    result = {
        "run_id": run.info.run_id, "model_uri": info.model_uri, "algorithm": algorithm,
        "threshold": cutoff, "metrics": stats, "window_sha256": data_hash, "code_sha256": source,
        "train_rows": len(train), "calibration_rows": len(calibration),
        "validation_rows": len(validation),
    }
    write_json(directory / "training.json", result)
    return result


def bootstrap(directory):
    production = current_version("Production")
    if production is not None:
        return {"version": str(production.version), "stage": "Production", "reused": True}
    directory.mkdir(parents=True, exist_ok=True)
    window = DATA / "old.csv"
    train, rest = split(read_window(window), 0.30)
    calibration, validation = split(rest, 0.50)
    features = feature_names(train)
    model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                          StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))
    model.fit(train[features].astype(float), train[TARGET])
    info = log_selected(
        model, "LogisticRegression (baseline)", train, calibration, validation,
        file_hash(window), directory
    )
    result = register(info, "Production", train)
    write_json(directory / "registry.json", result)
    return result


def candidate(window, directory):
    from pycaret.classification import ClassificationExperiment

    checked_hash = read_json(directory / "drift.json")["window_sha256"]
    if file_hash(window) != checked_hash:
        raise RuntimeError("The current window changed after the drift check")
    result_path = directory / "training.json"
    if result_path.exists():
        return read_json(result_path)

    train, rest = split(read_window(window), 0.25)
    calibration, validation = split(rest, 0.50)
    features = feature_names(train)
    exp = ClassificationExperiment()
    # test_data is PyCaret's holdout. The extra validation slice remains outside setup.
    exp.setup(
        data=train[features + [TARGET]], target=TARGET,
        test_data=calibration[features + [TARGET]], session_id=SEED,
        fold=3, fold_strategy="stratifiedkfold", fold_shuffle=True, n_jobs=2, html=False,
        numeric_features=features, numeric_imputation="median", normalize=True,
        log_experiment=True, experiment_name=CV_EXPERIMENT, verbose=False,
        system_log=str(directory / "pycaret.log"),
        experiment_custom_tags={"window_sha256": checked_hash, "pipeline_run": directory.name},
    )
    best_model = exp.compare_models(include=ALGORITHMS, sort="AUC", errors="raise", verbose=False)
    leaderboard = exp.pull().rename_axis("model_id")
    leaderboard.to_csv(directory / "leaderboard.csv")
    model, _ = exp.save_model(best_model, str(directory / "best_model"), verbose=False)
    mlflow.end_run()  # PyCaret keeps its setup run active until the experiment ends.
    return log_selected(
        model, type(best_model).__name__, train, calibration, validation, checked_hash, directory
    )


def stage_candidate(window, directory):
    info = read_json(directory / "training.json")
    if file_hash(window) != info["window_sha256"]:
        raise RuntimeError("The current window changed after candidate training")
    stats = info["metrics"]
    gates = {
        "roc_auc": limit("STAGING_MIN_AUC", 0.85),
        "recall": limit("STAGING_MIN_RECALL", 0.75),
    }
    if any(stats[metric] is None or stats[metric] < required for metric, required in gates.items()):
        result = {"eligible": False, "thresholds": gates, "metrics": stats}
    else:
        train, _ = split(read_window(window), 0.25)
        result = {"eligible": True, **register(info, "Staging", train), "thresholds": gates}
    write_json(directory / "registry.json", result)
    return result
