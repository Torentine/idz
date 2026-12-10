import argparse
import json
import os
from pathlib import Path

import requests
from mlflow import MlflowClient

from maintenance.analysis import analyze
from maintenance.config import (
    DATA, MODEL, RUNS, file_hash, limit, read_json, run_directory, write_json,
)
from maintenance.dataset import prepare
from maintenance.drift import measure
from maintenance.register import current_version
from maintenance.replay import call, run_replay
from maintenance.training import bootstrap, candidate, stage_candidate

COMMANDS = ("prepare", "bootstrap", "drift", "train", "stage", "replay", "analyze", "decide")


def check_drift(window, directory):
    path = directory / "drift.json"
    if path.exists():
        return read_json(path)
    production = current_version("Production")
    if production is None:
        raise RuntimeError("Run prepare and bootstrap before triggering the DAG")
    digest = file_hash(window)
    result = {
        **measure(DATA / f"reference-v{production.version}.csv", window, limit("DRIFT_THRESHOLD", 0.20)),
        "production_version": str(production.version), "window_sha256": digest, "window": window.stem,
    }
    processed = any(
        report.get("window_sha256") == digest and report.get("production_before") == production.version
        for report in (read_json(p) for p in RUNS.glob("*/decision.json"))
    )
    result.update(retrain=result["drift"] and not processed, already_evaluated=processed)
    write_json(path, result)
    return result


def replay_candidate(directory):
    path = directory / "replay.json"
    if path.exists():
        return read_json(path)
    stage = read_json(directory / "registry.json")
    if not stage["eligible"]:
        result = {"skipped": "candidate failed Staging gates"}
    else:
        drift = read_json(directory / "drift.json")
        result = run_replay(f"replay-{directory.name}", drift["production_version"], stage["version"])
    write_json(path, result)
    return result


def evaluate(directory):
    path = directory / "analysis.json"
    if path.exists():
        return read_json(path)
    replay = read_json(directory / "replay.json")
    if "skipped" in replay:
        result = {"promote": False, "reason": replay["skipped"]}
    else:
        if file_hash(DATA / "replay.csv") != replay["replay_sha256"]:
            raise RuntimeError("Replay data changed after predictions were collected")
        with requests.Session() as session:
            payload = call(session, "GET", f"/experiments/{replay['experiment_id']}/results")
        result = analyze(payload, replay)
    write_json(path, result)
    return result


def decide(directory):
    path = directory / "decision.json"
    if path.exists():
        return read_json(path)
    report = read_json(directory / "analysis.json")
    drift = read_json(directory / "drift.json")
    stage = read_json(directory / "registry.json")
    a, b = drift["production_version"], stage.get("version")
    production = current_version("Production")
    if production is None:
        raise RuntimeError("Production version is missing")
    client = MlflowClient()
    if report["promote"] and production.version != b:
        staged = current_version("Staging")
        if production.version != a or staged is None or staged.version != b:
            raise RuntimeError("The evaluated Production/Staging pair has changed")
        production = client.transition_model_version_stage(MODEL, b, "Production", True)

    result = {
        "promoted": report["promote"], "production_before": a,
        "production_after": str(production.version), "candidate": b,
        "window_sha256": drift["window_sha256"], "experiment_id": report.get("experiment_id"),
        "reason": ("all A/B gates passed" if report["promote"] else
                   report.get("reason", [key for key, passed in report.get("gates", {}).items() if not passed])),
    }
    if "run_id" in stage:
        client.log_artifact(stage["run_id"], str(directory / "analysis.json"), artifact_path="ab")
        client.set_model_version_tag(MODEL, b, "ab_decision", "promoted" if report["promote"] else "hold")
    write_json(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Scania APS pipeline steps")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--archive", type=Path, help="Local copy of the official UCI archive for prepare")
    parser.add_argument("--window", choices=("stable", "current"), default=os.getenv("APS_WINDOW", "current"))
    parser.add_argument("--run-key", default=os.getenv("APS_RUN_KEY", "local"))
    args = parser.parse_args()
    directory = run_directory(args.run_key)
    directory.mkdir(parents=True, exist_ok=True)
    window = DATA / f"{args.window}.csv"

    action = {
        "prepare": lambda: prepare(args.archive),
        "bootstrap": lambda: bootstrap(RUNS / "bootstrap"),
        "drift": lambda: check_drift(window, directory),
        "train": lambda: candidate(window, directory),
        "stage": lambda: stage_candidate(window, directory),
        "replay": lambda: replay_candidate(directory),
        "analyze": lambda: evaluate(directory),
        "decide": lambda: decide(directory),
    }
    result = action[args.command]()
    # BashOperator parses the last stdout line as JSON.
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
