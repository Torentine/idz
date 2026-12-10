import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(os.getenv("APS_RUNTIME", "/workspace/runtime"))
DATA = ROOT / "data"
RUNS = ROOT / "runs"
MODEL = "scania_aps_diagnostics"
TARGET = "aps_failure"
SUBJECT = "record_id"
SEED = 421
MONITORED = ("aa_000", "ah_000", "an_000", "bb_000", "ci_000", "ee_005")
FP_COST = 10
FN_COST = 500
ALPHA = 0.05
MIN_PER_GROUP = 1000
MIN_POSITIVES = 30
MIN_RECALL = 0.80
MAX_RECALL_DROP = 0.03
MAX_ACCURACY_DROP = 0.02
MIN_COST_REDUCTION = 0.10
REPLAY_SHARE_B = 50
REPLAY_URL = os.getenv("ROUTER_URL", "http://localhost:8007")


def limit(name, default):
    value = float(os.getenv(name, str(default)))
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")
    return value


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_directory(key):
    return RUNS / hashlib.sha256(key.encode()).hexdigest()[:20]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))
