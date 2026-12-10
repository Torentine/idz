import json

import requests

from maintenance.config import DATA, REPLAY_SHARE_B, REPLAY_URL, SUBJECT, TARGET, file_hash
from maintenance.dataset import feature_names, read_window


def call(session, method, path, **kwargs):
    response = session.request(method, f"{REPLAY_URL}{path}", timeout=(5, 120), **kwargs)
    if not response.ok:
        raise RuntimeError(f"Router {method} {path}: {response.status_code} {response.text[:400]}")
    return response.json()


def run_replay(experiment_id, version_a, version_b):
    path = DATA / "replay.csv"
    replay = read_window(path)
    features = feature_names(replay)
    if not replay[SUBJECT].is_unique:
        raise ValueError("Replay requires one unique record ID per experimental subject")
    with requests.Session() as session:
        endpoint = f"/experiments/{experiment_id}"
        scope = call(session, "PUT", endpoint, json={
            "version_a": version_a, "version_b": version_b, "share_b": REPLAY_SHARE_B,
        })
        if not scope["closed"]:
            for start in range(0, len(replay), 128):
                chunk = replay.iloc[start:start + 128]
                feature_rows = json.loads(chunk[features].to_json(orient="records", double_precision=15))
                items = [
                    {"request_id": f"{experiment_id}:{subject}", "subject_id": subject, "features": row}
                    for subject, row in zip(chunk[SUBJECT], feature_rows, strict=True)
                ]
                prediction = call(
                    session, "POST", "/predict/batch", json={"experiment_id": experiment_id, "items": items},
                )["items"]
                actual = [{"request_id": row["request_id"], "actual": int(label)}
                          for row, label in zip(prediction, chunk[TARGET], strict=True)]
                call(session, "POST", "/outcomes", json={"items": actual})
            call(session, "POST", f"{endpoint}/close")
        status = call(session, "GET", endpoint)
    return {
        "experiment_id": experiment_id, "expected_rows": len(replay),
        "replay_sha256": file_hash(path), **status,
    }
