import numpy as np
import pandas as pd
from scipy import stats

from maintenance.config import (
    ALPHA,
    MAX_ACCURACY_DROP,
    MAX_RECALL_DROP,
    MIN_COST_REDUCTION,
    MIN_PER_GROUP,
    MIN_POSITIVES,
    MIN_RECALL,
    REPLAY_SHARE_B,
)
from maintenance.metrics import losses, summary


def categorical_test(counts):
    table = np.array(counts)
    if np.any(table.sum(axis=0) == 0):
        return {"test": "constant", "p_value": 1.0}
    chi = stats.chi2_contingency(table, correction=False)
    if chi.expected_freq.min() < 5:
        return {"test": "Fisher exact", "p_value": float(stats.fisher_exact(table).pvalue)}
    return {"test": "Pearson chi-square", "p_value": float(chi.pvalue)}


def analyze(payload, replay):
    rows = pd.DataFrame(payload["rows"])
    config = payload["experiment"]
    if config["id"] != replay["experiment_id"] or not config["closed"]:
        raise ValueError("The A/B experiment must be closed before analysis")
    if len(rows) != replay["expected_rows"] or not rows["subject_id"].is_unique:
        raise ValueError("Replay must contain exactly one prediction per held-out record")
    if rows["actual"].isna().any() or set(rows["share_b"]) != {REPLAY_SHARE_B}:
        raise ValueError("Promotion requires complete outcomes and one fixed traffic split")

    groups = {arm: rows[rows["arm"] == arm] for arm in ("A", "B")}
    if any(group.empty for group in groups.values()):
        raise ValueError("Both treatment arms need observations")
    for arm, group in groups.items():
        if set(group["version"]) != {replay[f"version_{arm.lower()}"]}:
            raise ValueError(f"Unexpected model version in arm {arm}")
    scores = {
        arm: summary(group["actual"], group["prediction"], group["probability"])
        for arm, group in groups.items()
    }
    a, b = scores["A"], scores["B"]
    loss_a, loss_b = (
        losses(groups[arm]["actual"], groups[arm]["prediction"]) for arm in ("A", "B")
    )
    welch = stats.ttest_ind(loss_b, loss_a, equal_var=False)
    interval = welch.confidence_interval()
    cost_delta = b["cost_per_1000"] - a["cost_per_1000"]
    cost_reduction = -cost_delta / a["cost_per_1000"] if a["cost_per_1000"] else 0.0
    p_value = float(welch.pvalue) if np.isfinite(welch.pvalue) else None
    ci = [float(interval.low * 1000), float(interval.high * 1000)] if np.isfinite(interval.low) else None
    accuracy = [[s["confusion_matrix"][0][0] + s["confusion_matrix"][1][1],
                 s["confusion_matrix"][0][1] + s["confusion_matrix"][1][0]]
                for s in (a, b)]
    recall = [[s["confusion_matrix"][1][1], s["confusion_matrix"][1][0]] for s in (a, b)]
    share_b = REPLAY_SHARE_B / 100
    srm = stats.chisquare([a["n"], b["n"]], [len(rows) * (1 - share_b), len(rows) * share_b])
    gates = {
        "enough_records": all(s["n"] >= MIN_PER_GROUP and s["positives"] >= MIN_POSITIVES for s in (a, b)),
        "traffic_balance": bool(srm.pvalue >= 0.01),
        "cost_reduction": bool(cost_reduction >= MIN_COST_REDUCTION),
        "significant_cost_reduction": bool(cost_delta < 0 and p_value is not None and p_value < ALPHA),
        "recall_floor": bool(b["recall"] >= MIN_RECALL),
        "recall_guardrail": bool(b["recall"] >= a["recall"] - MAX_RECALL_DROP),
        "accuracy_guardrail": bool(b["accuracy"] >= a["accuracy"] - MAX_ACCURACY_DROP),
    }
    return {
        "experiment_id": config["id"],
        "versions": {"A": replay["version_a"], "B": replay["version_b"]},
        "period_utc": [rows["created_at"].min(), rows["created_at"].max()],
        "rows": len(rows),
        "groups": scores,
        "tests": {
            "cost": {"test": "Welch t-test, two-sided", "p_value": p_value,
                     "delta_B_minus_A_per_1000": cost_delta, "ci95_per_1000": ci,
                     "relative_reduction": cost_reduction},
            "accuracy": categorical_test(accuracy),
            "recall": categorical_test(recall),
            "traffic": {"p_value": float(srm.pvalue), "share_b": share_b},
        },
        "gates": gates,
        "promote": all(gates.values()),
    }
