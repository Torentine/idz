import hashlib
import json
import math
import re
from collections import defaultdict
from functools import lru_cache
from uuid import uuid4

import mlflow.sklearn
import pandas as pd
from flask import Flask, jsonify, request
from mlflow import MlflowClient

from maintenance import journal
from maintenance.config import MODEL
from maintenance.register import current_version

IDENTIFIER = re.compile(r"[A-Za-z0-9_.:-]{1,100}")
BATCH_LIMIT = 128
RESULT_FIELDS = ("request_id", "experiment_id", "subject_id", "arm", "version", "share_b",
                 "probability", "prediction")


class ApiError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def identifier(value, key):
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise ApiError(f"{key} must contain 1?100 ASCII letters, numbers or ._:-")
    return value


def weight(value):
    if type(value) is not int or not 0 <= value <= 100:
        raise ApiError("share_b must be an integer between 0 and 100")
    return value


def bucket(subject_id):
    digest = hashlib.blake2b(f"scania-aps-cohort-v1\x1f{subject_id}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % 100


@lru_cache(maxsize=6)
def load_version(version):
    item = MlflowClient().get_model_version(MODEL, version)
    model = mlflow.sklearn.load_model(f"models:/{MODEL}/{version}")
    columns = json.loads(item.tags["features"])
    return model, columns, float(item.tags["threshold"])


def check_features(raw, columns):
    if not isinstance(raw, dict) or set(raw) != set(columns):
        raise ApiError(f"features must contain exactly the {len(columns)} model inputs")
    if any(value is not None and
           (type(value) not in (int, float) or abs(value) > 1e30 or not math.isfinite(value))
           for value in raw.values()):
        raise ApiError("feature values must be finite numbers or null")
    return json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=False)


def public_prediction(row):
    return {key: row[key] for key in RESULT_FIELDS}


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024
    journal.initialize()

    @app.errorhandler(ApiError)
    def invalid(error):
        return jsonify(error=str(error)), error.status

    def body():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ApiError("expected a JSON object")
        return payload

    def find_experiment(db, experiment_id):
        row = journal.experiment(db, experiment_id)
        if row is None:
            raise ApiError("experiment not found", 404)
        return row

    def require_items(payload):
        items = payload.get("items")
        if not isinstance(items, list) or not 1 <= len(items) <= BATCH_LIMIT:
            raise ApiError(f"items must contain 1?{BATCH_LIMIT} objects")
        if any(not isinstance(item, dict) for item in items):
            raise ApiError("all items must be JSON objects")
        return items

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.get("/schema")
    def schema():
        production = current_version("Production")
        if production is None:
            raise ApiError("production is not initialized", 503)
        _, columns, _ = load_version(production.version)
        return jsonify(model=MODEL, version=production.version, features=columns)

    @app.put("/experiments/<experiment_id>")
    def open_experiment(experiment_id):
        identifier(experiment_id, "experiment_id")
        if experiment_id.startswith("production-"):
            raise ApiError("experiment ID is reserved")
        payload = body()
        share_b = weight(payload.get("share_b"))
        a = identifier(payload.get("version_a"), "version_a")
        b = identifier(payload.get("version_b"), "version_b")
        with journal.connection() as db:
            existing = journal.experiment(db, experiment_id)
        if existing:
            if (existing["version_a"], existing["version_b"], existing["share_b"]) != (a, b, share_b):
                raise ApiError("experiment ID already exists with different settings", 409)
            return jsonify(dict(existing))

        production, staging = current_version("Production"), current_version("Staging")
        if production is None or staging is None or (a, b) != (production.version, staging.version):
            raise ApiError("experiment requires the current Production and Staging pair", 409)
        if load_version(a)[1] != load_version(b)[1]:
            raise ApiError("model feature schemas differ", 409)
        with journal.connection(write=True) as db:
            db.execute("INSERT OR IGNORE INTO experiments VALUES (?, ?, ?, ?, 0)",
                       (experiment_id, a, b, share_b))
            saved = dict(find_experiment(db, experiment_id))
            if (saved["version_a"], saved["version_b"], saved["share_b"]) != (a, b, share_b):
                raise ApiError("experiment ID already exists with different settings", 409)
        return jsonify(saved), 201

    @app.patch("/experiments/<experiment_id>")
    def change_share(experiment_id):
        share_b = weight(body().get("share_b"))
        with journal.connection(write=True) as db:
            entry = find_experiment(db, experiment_id)
            if entry["closed"] or entry["version_b"] is None:
                raise ApiError("traffic split is fixed for this experiment", 409)
            db.execute("UPDATE experiments SET share_b = ? WHERE id = ?", (share_b, experiment_id))
        return jsonify(experiment_id=experiment_id, share_b=share_b)

    @app.post("/experiments/<experiment_id>/close")
    def close_experiment(experiment_id):
        with journal.connection(write=True) as db:
            entry = find_experiment(db, experiment_id)
            if entry["version_b"] is None:
                raise ApiError("production traffic cannot be closed", 409)
            db.execute("UPDATE experiments SET closed = 1 WHERE id = ?", (experiment_id,))
        return jsonify(experiment_id=experiment_id, closed=True)

    @app.get("/experiments/<experiment_id>")
    def experiment_status(experiment_id):
        with journal.connection() as db:
            config = dict(find_experiment(db, experiment_id))
            group_counts = journal.counts(db, experiment_id)
        return jsonify(**config, counts=group_counts)

    @app.get("/experiments/<experiment_id>/results")
    def outcomes_for_analysis(experiment_id):
        with journal.connection() as db:
            config = dict(find_experiment(db, experiment_id))
            rows = db.execute(
                """SELECT p.request_id, p.subject_id, p.arm, p.version, p.share_b,
                p.probability, p.prediction, p.created_at, o.actual
                FROM predictions p LEFT JOIN outcomes o USING(request_id)
                WHERE p.experiment_id = ? ORDER BY p.request_id""", (experiment_id,),
            ).fetchall()
        return jsonify(experiment=config, rows=[dict(row) for row in rows])

    def infer(experiment_id, items):
        if experiment_id is None:
            production = current_version("Production")
            if production is None:
                raise ApiError("production is not initialized", 503)
            experiment_id = f"production-v{production.version}"
            with journal.connection(write=True) as db:
                db.execute("INSERT OR IGNORE INTO experiments VALUES (?, ?, NULL, 0, 0)",
                           (experiment_id, production.version))
        identifier(experiment_id, "experiment_id")

        # A transaction keeps assignments, config and prediction events consistent.
        # Batch scoring limits the time this local SQLite writer lock is held.
        with journal.connection() as db:
            config = find_experiment(db, experiment_id)
        models = {"A": load_version(config["version_a"])}
        if config["version_b"] is not None:
            models["B"] = load_version(config["version_b"])
        columns = models["A"][1]
        seen = set()
        prepared = []
        for item in items:
            subject = identifier(item.get("subject_id"), "subject_id")
            req_id = identifier(item.get("request_id", uuid4().hex), "request_id")
            if req_id in seen:
                raise ApiError("request_id must be unique within the batch")
            seen.add(req_id)
            raw = item.get("features")
            prepared.append((req_id, subject, raw, check_features(raw, columns)))

        with journal.connection(write=True) as db:
            config = find_experiment(db, experiment_id)
            results = {}
            pending = defaultdict(list)
            for req_id, subject, raw, serialized in prepared:
                logged = db.execute("SELECT * FROM predictions WHERE request_id = ?", (req_id,)).fetchone()
                if logged:
                    if (logged["experiment_id"], logged["subject_id"], logged["features"]) != (
                        experiment_id, subject, serialized
                    ):
                        raise ApiError("request_id was used with a different payload", 409)
                    results[req_id] = public_prediction(logged)
                    continue
                if config["closed"]:
                    raise ApiError("experiment is closed", 409)
                assignment = db.execute(
                    "SELECT arm FROM assignments WHERE experiment_id = ? AND subject_id = ?",
                    (experiment_id, subject),
                ).fetchone()
                if assignment:
                    arm = assignment["arm"]
                else:
                    arm = "B" if bucket(subject) < config["share_b"] else "A"
                    db.execute("INSERT INTO assignments VALUES (?, ?, ?)", (experiment_id, subject, arm))
                pending[arm].append((req_id, subject, raw, serialized))

            for arm, records in pending.items():
                model, _, threshold = models[arm]
                frame = pd.DataFrame([row[2] for row in records], columns=columns, dtype=float)
                scores = model.predict_proba(frame)[:, 1]
                for (req_id, subject, _, serialized), score in zip(records, scores, strict=True):
                    result = {
                        "request_id": req_id, "experiment_id": experiment_id, "subject_id": subject,
                        "arm": arm, "version": config[f"version_{arm.lower()}"],
                        "share_b": config["share_b"], "probability": float(score),
                        "prediction": int(score >= threshold),
                    }
                    db.execute(
                        """INSERT INTO predictions (request_id, experiment_id, subject_id, arm,
                        version, share_b, features, probability, prediction) VALUES
                        (:request_id, :experiment_id, :subject_id, :arm, :version, :share_b,
                        :features, :probability, :prediction)""", {**result, "features": serialized},
                    )
                    results[req_id] = result
        return [results[req_id] for req_id, *_ in prepared]

    @app.post("/predict")
    def predict():
        payload = body()
        return jsonify(infer(payload.get("experiment_id"), [payload])[0])

    @app.post("/predict/batch")
    def predict_batch():
        payload = body()
        return jsonify(items=infer(payload.get("experiment_id"), require_items(payload)))

    @app.post("/outcomes")
    def record_outcomes():
        items = require_items(body())
        with journal.connection(write=True) as db:
            for item in items:
                req_id = identifier(item.get("request_id"), "request_id")
                actual = item.get("actual")
                if type(actual) is not int or actual not in (0, 1):
                    raise ApiError("actual must be integer 0 or 1")
                if db.execute("SELECT 1 FROM predictions WHERE request_id = ?", (req_id,)).fetchone() is None:
                    raise ApiError("prediction not found", 404)
                old = db.execute("SELECT actual FROM outcomes WHERE request_id = ?", (req_id,)).fetchone()
                if old and old["actual"] != actual:
                    raise ApiError("outcome was already recorded with a different label", 409)
                db.execute("INSERT OR IGNORE INTO outcomes (request_id, actual) VALUES (?, ?)",
                           (req_id, actual))
        return jsonify(accepted=len(items))

    return app
