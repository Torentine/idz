import io
import shutil
import zipfile

import pandas as pd
import requests
from sklearn.model_selection import train_test_split

from maintenance.config import DATA, MONITORED, SEED, SUBJECT, TARGET, file_hash, write_json

SOURCE = "https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip"
SHA256 = "5504d0402f54faaf97ac0ca085a621645763f5cfea2eb29c592b057d43d4db89"


def load_uci(archive, partition):
    with archive.open(f"aps_failure_{partition}_set.csv") as stream:
        lines = io.TextIOWrapper(stream, encoding="utf-8")
        for line in lines:
            if line.startswith("class,"):
                frame = pd.read_csv(lines, names=line.strip().split(","), na_values="na")
                break
        else:
            raise ValueError(f"CSV header absent from {partition} partition")
    frame.insert(0, SUBJECT, [f"{partition}-{index:05d}" for index in frame.index])
    frame[TARGET] = frame.pop("class").map({"neg": 0, "pos": 1})
    if frame[TARGET].isna().any():
        raise ValueError(f"Unknown labels in {partition}")
    return frame


def feature_names(frame):
    return [column for column in frame if column not in (TARGET, SUBJECT)]


def read_window(path):
    return pd.read_csv(path, dtype={TARGET: int})


def prepare(archive_path=None):
    DATA.mkdir(parents=True, exist_ok=True)
    target = DATA / "uci-aps.zip"
    if archive_path is not None:
        shutil.copyfile(archive_path, target)
    elif not target.exists():
        with requests.get(SOURCE, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            partial = target.with_suffix(".download")
            with partial.open("wb") as stream:
                for block in response.iter_content(chunk_size=1024 * 1024):
                    stream.write(block)
            if file_hash(partial) != SHA256:
                raise ValueError("Unexpected checksum for the downloaded UCI dataset")
            partial.replace(target)
    if file_hash(target) != SHA256:
        raise ValueError("Unexpected checksum for the UCI dataset")

    with zipfile.ZipFile(target) as archive:
        original = load_uci(archive, "training")
        replay = load_uci(archive, "test")

    old_pool, current = train_test_split(
        original, train_size=24_000, stratify=original[TARGET], random_state=SEED
    )
    cut = old_pool["aa_000"].median()
    low = old_pool[old_pool["aa_000"] <= cut]
    high = old_pool[old_pool["aa_000"] > cut].sample(frac=0.15, random_state=SEED)
    old_window = pd.concat([low, high]).sort_index()
    old, stable = train_test_split(
        old_window, test_size=0.25, stratify=old_window[TARGET], random_state=SEED
    )

    # The replay retains the official test rows, untouched by fitting or threshold selection.
    manifest = {"source_sha256": SHA256, "old_aa_000_cut": float(cut), "windows": {}}
    for name, frame in {"old": old, "stable": stable, "current": current, "replay": replay}.items():
        path = DATA / f"{name}.csv"
        frame.sort_index().to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
        manifest["windows"][name] = {
            "rows": len(frame),
            "positives": int(frame[TARGET].sum()),
            "sha256": file_hash(path),
        }
    write_json(DATA / "manifest.json", manifest)
    return manifest


def store_reference(version, train):
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"reference-v{version}.csv"
    train.loc[:, list(MONITORED)].to_csv(path.with_suffix(".tmp"), index=False)
    path.with_suffix(".tmp").replace(path)
