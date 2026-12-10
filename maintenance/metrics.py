import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from maintenance.config import FN_COST, FP_COST


def losses(labels, decisions):
    y = np.asarray(labels)
    pred = np.asarray(decisions)
    return np.where((y == 0) & (pred == 1), FP_COST, 0) + np.where(
        (y == 1) & (pred == 0), FN_COST, 0
    )


def summary(labels, decisions, scores):
    tn, fp, fn, tp = confusion_matrix(labels, decisions, labels=[0, 1]).ravel()
    has_both_classes = len(np.unique(labels)) == 2
    cost = int(FP_COST * fp + FN_COST * fn)
    return {
        "n": int(len(labels)),
        "positives": int(tp + fn),
        "accuracy": float(accuracy_score(labels, decisions)),
        "precision": float(precision_score(labels, decisions, zero_division=0)),
        "recall": float(recall_score(labels, decisions, zero_division=0)),
        "f1": float(f1_score(labels, decisions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)) if has_both_classes else None,
        "average_precision": float(average_precision_score(labels, scores)) if has_both_classes else None,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "alert_rate": float((tp + fp) / len(labels)),
        "cost_total": cost,
        "cost_per_1000": cost * 1000 / len(labels),
    }


def select_threshold(labels, scores):
    # Evaluate each distinct probability in descending order, plus the no-alert policy.
    y = np.asarray(labels)
    p = np.asarray(scores)
    order = np.argsort(-p, kind="stable")
    y, p = y[order], p[order]
    last = np.r_[np.flatnonzero(p[:-1] != p[1:]), len(p) - 1]
    total_if_none = FN_COST * y.sum()
    cost = total_if_none + np.cumsum(np.where(y == 1, -FN_COST, FP_COST))[last]
    best = int(np.argmin(cost))
    if cost[best] >= total_if_none:
        return float(np.nextafter(p[0], np.inf))
    return float(p[last[best]])
