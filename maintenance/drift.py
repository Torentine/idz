import numpy as np
import pandas as pd

from maintenance.config import MONITORED


def psi(reference, current, bins=10, epsilon=0.5):
    """Use reference quantiles, open tails and a separate missing-value bucket."""
    ref = reference.dropna().to_numpy(dtype=float)
    now = current.dropna().to_numpy(dtype=float)
    if not ref.size:
        raise ValueError(f"Missing reference values for {reference.name}")
    quantiles = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    edges = np.r_[-np.inf, quantiles, np.inf]
    ref_counts = np.r_[np.histogram(ref, edges)[0], reference.isna().sum()]
    now_counts = np.r_[np.histogram(now, edges)[0], current.isna().sum()]
    ref_share = (ref_counts + epsilon) / (ref_counts.sum() + epsilon * len(ref_counts))
    now_share = (now_counts + epsilon) / (now_counts.sum() + epsilon * len(now_counts))
    return float(np.sum((now_share - ref_share) * np.log(now_share / ref_share)))


def measure(reference_path, current_path, threshold):
    reference = pd.read_csv(reference_path, usecols=MONITORED)
    current = pd.read_csv(current_path, usecols=MONITORED)
    if len(reference) < 100 or len(current) < 100:
        raise ValueError("PSI requires at least 100 records in each window")
    scores = {name: psi(reference[name], current[name]) for name in MONITORED}
    leader = max(scores, key=scores.get)
    return {
        "threshold": threshold,
        "max_psi": scores[leader],
        "max_feature": leader,
        "features": scores,
        "drift": scores[leader] > threshold,
        "reference_rows": len(reference),
        "current_rows": len(current),
    }
