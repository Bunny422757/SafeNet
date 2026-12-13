"""Independent toxicity metrics and validation-only calibration."""
import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_recall_fscore_support, roc_auc_score,
)


def binary_metrics(labels, scores, threshold=0.5):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if labels.ndim != 1 or labels.size == 0 or scores.shape != labels.shape:
        raise ValueError("Expected nonempty aligned labels and scores.")
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all() or not ((0 <= scores) & (scores <= 1)).all():
        raise ValueError("Expected binary labels and finite probabilities.")
    predicted = scores >= threshold
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel().tolist()
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predicted, labels=[0, 1], zero_division=0
    )
    has_both = bool(labels.min() != labels.max())
    bins = []
    gap = 0.0
    assignment = np.minimum((scores * 10).astype(int), 9)
    for index in range(10):
        mask = assignment == index
        count = int(mask.sum())
        mean = float(scores[mask].mean()) if count else None
        observed = float(labels[mask].mean()) if count else None
        bins.append({"lower": index / 10, "count": count, "mean_score": mean, "observed_toxicity": observed})
        if count:
            gap += count * abs(mean - observed) / len(labels)
    return {
        "samples": len(labels), "threshold": threshold, "accuracy": accuracy_score(labels, predicted),
        "precision": float(precision[1]), "recall": float(recall[1]),
        "macro_f1": f1_score(labels, predicted, labels=[0, 1], average="macro", zero_division=0),
        "weighted_f1": f1_score(labels, predicted, labels=[0, 1], average="weighted", zero_division=0),
        "per_class": {
            name: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
            for name, p, r, f, n in zip(("neutral", "toxic"), precision, recall, f1, support)
        },
        "confusion_matrix": matrix.tolist(), "false_positive_rate": fp / (tn + fp) if tn + fp else None,
        "false_negative_rate": fn / (tp + fn) if tp + fn else None,
        "roc_auc": roc_auc_score(labels, scores) if has_both else None,
        "pr_auc_average_precision": average_precision_score(labels, scores) if has_both else None,
        "brier_score": brier_score_loss(labels, scores), "expected_calibration_error": gap,
        "calibration_bins": bins,
    }


def log_odds(scores):
    bounded = np.clip(np.asarray(scores), 1e-6, 1 - 1e-6)
    return np.log(bounded / (1 - bounded)).reshape(-1, 1)


def fit_calibrator(scores, labels):
    return LogisticRegression(C=1.0).fit(log_odds(scores), labels)


def apply_calibrator(calibrator, scores):
    return calibrator.predict_proba(log_odds(scores))[:, 1]


def wilson_lower(correct, total):
    if not total:
        return None
    proportion = correct / total
    z = 1.96
    return (proportion + z**2 / (2 * total)
            - z * math.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2))) / (1 + z**2 / total)


def policy_metrics(labels, decisions, automatic):
    labels = np.asarray(labels, dtype=int)
    decisions = np.asarray(decisions)
    automatic = np.asarray(automatic, dtype=bool)
    direct = decisions != "review"
    correct = (decisions == np.where(labels == 1, "toxic", "neutral"))
    decided = int(direct.sum())
    auto_count = int(automatic.sum())
    auto_correct = int(labels[automatic].sum())
    return {
        "review": len(labels) - decided, "review_rate": (len(labels) - decided) / len(labels),
        "direct_count": decided, "direct_accuracy": correct[direct].mean() if decided else None,
        "direct_false_allows": int(((decisions == "neutral") & (labels == 1)).sum()),
        "direct_false_flags": int(((decisions == "toxic") & (labels == 0)).sum()),
        "automatic_count": auto_count, "automatic_coverage": auto_count / len(labels),
        "automatic_accuracy": auto_correct / auto_count if auto_count else None,
        "automatic_precision_95pct_lower": wilson_lower(auto_correct, auto_count),
    }
