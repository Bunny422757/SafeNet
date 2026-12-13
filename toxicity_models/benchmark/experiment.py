"""Compare frozen-feature candidates against SafeNet on identical public held-out rows."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.metrics import f1_score

from comments.moderation import hybrid_classify
from toxicity_models.benchmark.metrics import (
    apply_calibrator, binary_metrics, fit_calibrator, policy_metrics, wilson_lower,
)
from toxicity_models.benchmark.prepare_data import CACHE, ROOT
from toxicity_models.domain_head import ARTIFACT, _features, _load_head, automation_validated, predict
from toxicity_models.transformers.bert_infer import MODEL_REVISION, iter_comment_features

RUNS = ROOT / "local_runs"
REPORT = ROOT / "independent_results.json"


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def collect(rows, batch_size, cache_file):
    fingerprint = hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()
    if cache_file.exists():
        cached = joblib.load(cache_file)
        if cached["fingerprint"] == fingerprint and cached["checkpoint"] == MODEL_REVISION:
            return cached
    owners, scores, features, windows = [], [], [], []
    started = perf_counter()
    for batch_owners, batch_scores, batch_embeddings, batch_windows in iter_comment_features(
        [row["text"] for row in rows], batch_size=batch_size
    ):
        owners.extend(batch_owners)
        scores.extend(batch_scores)
        features.extend(batch_embeddings)
        windows.extend(batch_windows)
    data = {"owners": np.asarray(owners), "scores": np.asarray(scores), "embeddings": np.asarray(features),
            "windows": windows, "fingerprint": fingerprint, "checkpoint": MODEL_REVISION,
            "feature_seconds": perf_counter() - started}
    joblib.dump(data, cache_file, compress=1)
    return data


def aggregate(data, size, scores):
    result = np.zeros(size)
    np.maximum.at(result, data["owners"], scores)
    return result


def tune_threshold(labels, scores):
    return max(
        (i / 100 for i in range(10, 91, 2)),
        key=lambda t: (f1_score(labels, scores >= t, average="macro", zero_division=0), t),
    )


def select_trial_policy(labels, scores):
    """Select operating points from validation only, with minimum evidence."""
    points = []
    for cutoff in np.arange(0.05, 1.0, 0.025):
        for side in ("allow", "remove"):
            mask = scores <= cutoff if side == "allow" else scores >= cutoff
            support = int(mask.sum())
            correct = int((labels[mask] == (side == "remove")).sum())
            lower = wilson_lower(correct, support)
            points.append({"action": side, "threshold": round(float(cutoff), 3),
                           "support": support, "accuracy": correct / support if support else None,
                           "precision_95pct_lower": lower})
    def choose(side, target):
        eligible = [row for row in points if row["action"] == side and row["support"] >= 30
                    and row["precision_95pct_lower"] >= target]
        return max(eligible, key=lambda row: row["support"], default=None)
    return {"allow": choose("allow", 0.95), "remove": choose("remove", 0.95),
            "minimum_support": 30, "target_precision_lower_bound": 0.95}


def run(options):
    import torch

    torch.set_num_threads(options.threads)
    civil = read_rows(options.data / "civil.jsonl")
    telugu = read_rows(options.data / "telugu_hate.jsonl")
    contrastive = json.loads((ROOT / "contrastive_benchmark.json").read_text(encoding="utf-8-sig"))
    contrastive = [dict(row, split="contrastive", label=int(row["expected_label"] == "toxic")) for row in contrastive]
    rows = civil + telugu + contrastive
    size = len(rows)
    options.runs.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    predict([rows[0]["text"]], batch_size=1)
    cold = perf_counter() - started
    data = collect(rows, options.batch_size, options.runs / "features.joblib")
    print(f"Loaded features for {len(rows)} comments.", flush=True)
    windows = data["windows"]
    score = data["scores"]
    labels = np.asarray([row["label"] for row in rows])
    split_ids = {name: np.asarray([i for i, row in enumerate(civil) if row["split"] == name])
                 for name in ("train", "validation", "test")}
    train = np.isin(data["owners"], split_ids["train"])
    train_windows = [window for window, use in zip(windows, train) if use]
    train_y = labels[data["owners"][train]]
    val = split_ids["validation"]
    test = split_ids["test"]

    base = aggregate(data, size, score)
    scores = {"Original BERT": (base, 0.45)}
    adapted, current_validation = None, None
    eligible = np.zeros(size, dtype=bool)
    active_model = "BERT-only fallback"
    if ARTIFACT.is_file():
        vectorizer, model, current_validation = _load_head(ARTIFACT.stat().st_mtime_ns)
        adapted_windows = _features(vectorizer.transform(windows), data["embeddings"], score)
        base_window_adapted = model.predict_proba(adapted_windows)[:, 1]
        adapted = aggregate(data, size, base_window_adapted)
        eligible = aggregate(data, size, np.minimum(score, base_window_adapted)) >= 0.97
        scores["Current adapted BERT"] = (adapted, 0.5)
        active_model = "Current adapted BERT"
    comparison_models = tuple(scores)
    candidates = {}
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("character", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])
    features.fit(train_windows)
    lexical = features.transform(windows)
    for name, matrix in (
        ("Civil Comments lexical", lexical),
        ("Civil Comments frozen BERT", _features(lexical, data["embeddings"], score)),
    ):
        trials = []
        best = None
        for regularization in (0.25, 1.0, 4.0):
            for weights in (None, "balanced"):
                candidate = LogisticRegression(C=regularization, class_weight=weights, max_iter=500)
                candidate.fit(matrix[train], train_y)
                raw = aggregate(data, size, candidate.predict_proba(matrix)[:, 1])
                threshold = tune_threshold(labels[val], raw[val])
                value = f1_score(labels[val], raw[val] >= threshold, average="macro", zero_division=0)
                trials.append({"C": regularization, "class_weight": weights, "validation_macro_f1": value})
                if best is None or value > best[0]:
                    best = (value, candidate, raw, regularization, weights)
        _, candidate, raw, regularization, weights = best
        calibrator = fit_calibrator(raw[val], labels[val])
        calibrated = apply_calibrator(calibrator, raw)
        threshold = tune_threshold(labels[val], calibrated[val])
        scores[name] = (calibrated, threshold)
        candidates[name] = {"C": regularization, "class_weight": weights, "trials": trials,
                            "threshold": threshold, "validation": binary_metrics(labels[val], calibrated[val], threshold)}
        joblib.dump({"checkpoint": MODEL_REVISION, "vectorizer": features, "classifier": candidate,
                     "calibrator": calibrator, "threshold": threshold}, options.runs / f"{name.lower().replace(' ', '_')}.joblib", compress=3)
        print(f"Fitted {name}.", flush=True)

    for name in comparison_models:
        raw, _ = scores[name]
        calibrator = fit_calibrator(raw[val], labels[val])
        calibrated = apply_calibrator(calibrator, raw)
        threshold = tune_threshold(labels[val], calibrated[val])
        scores[f"{name} calibrated"] = (calibrated, threshold)

    trial_name = max(candidates, key=lambda name: candidates[name]["validation"]["macro_f1"])
    best_prob = scores[trial_name][0]
    trial_policy = select_trial_policy(labels[val], best_prob[val])
    allow = trial_policy["allow"]
    remove = trial_policy["remove"]
    auto = best_prob[test] >= remove["threshold"] if remove else np.zeros(len(test), dtype=bool)
    decision = np.full(len(test), "review", dtype="<U7")
    if allow:
        decision[best_prob[test] <= allow["threshold"]] = "neutral"
    decision[auto] = "toxic"
    slices = {"Civil Comments English": test,
              "Telugu script, hate-speech proxy": np.arange(len(civil), len(civil) + len(telugu))}
    for language in sorted({row["language"] for row in contrastive}):
        slices[f"Contrastive: {language}"] = np.asarray([
            i for i, row in enumerate(rows) if row["split"] == "contrastive" and row["language"] == language
        ])
    policies = hybrid_classify(
        [row["text"] for row in rows], bert_scores=base.tolist(),
        domain_scores=None if adapted is None else adapted.tolist(),
    )
    current = policy_metrics(
        labels[test], [policies[i]["moderation_status"] for i in test],
        [bool(eligible[i] and policies[i]["moderation_status"] == "toxic") for i in test],
    )
    serving = policy_metrics(
        labels[test], [policies[i]["moderation_status"] for i in test],
        [bool(automation_validated(current_validation, 0.97) and eligible[i]
              and policies[i]["moderation_status"] == "toxic") for i in test],
    )
    started = perf_counter()
    for row in civil[:8]:
        predict([row["text"]], batch_size=1)
    single_ms = (perf_counter() - started) * 1000 / 8
    started = perf_counter()
    predict([row["text"] for row in civil[:32]], batch_size=8)
    batch_seconds = perf_counter() - started
    report = {
        "dataset": json.loads((options.data / "manifest.json").read_text(encoding="utf-8")),
        "checkpoint": MODEL_REVISION, "active_model": active_model, "trial_selected_on_validation": trial_name,
        "metrics": {slice_name: {name: binary_metrics(labels[indices], values[indices], threshold)
                                 for name, (values, threshold) in scores.items()}
                    for slice_name, indices in slices.items()},
        "training": candidates,
        "policy": {"previous_eligibility": current, "current": serving, "calibration_trial_validation": trial_policy,
                   "calibration_trial_test": policy_metrics(labels[test], decision, auto)},
        "runtime": {"platform": platform.system(), "torch_threads": options.threads, "device": "CPU",
                    "cold_first_comment_seconds": cold, "single_average_ms": single_ms,
                    "batch_32_seconds": batch_seconds, "batch_comments_per_second": 32 / batch_seconds},
        "limitations": [
            "Using a public test split independent of SafeNet trial training. Upstream pretraining overlap cannot be ruled out.",
            "English Civil Comments is a news-comment domain, not YouTube or production traffic.",
            "Telugu hate-speech benchmark is case-control and measures a narrower task than overall toxicity.",
            "The contrastive slices are small diagnostic sets. Trial models were selected using English validation only.",
        ],
    }
    options.report.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    with options.rows.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["slice", "id", "label", "model", "score", "predicted", "status"])
        for name, indices in slices.items():
            for i in indices:
                for model_name, (probabilities, threshold) in scores.items():
                    serving_row = "Original BERT" if adapted is None else "Current adapted BERT"
                    status = policies[i]["moderation_status"] if model_name == serving_row else ""
                    writer.writerow([name, rows[i]["id"], labels[i], model_name, probabilities[i], int(probabilities[i] >= threshold), status])
    print(f"Saved {options.report} and {options.rows}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=CACHE)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--rows", type=Path, default=ROOT / "independent_predictions.csv")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--threads", type=int, default=6)
    run(parser.parse_args())
