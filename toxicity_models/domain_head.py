"""Train and serve a project-specific toxicity head on frozen BERT features."""
import argparse
import csv
from functools import lru_cache
import json
import logging
from pickle import UnpicklingError
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
from scipy.sparse import hstack
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize

from .transformers.bert_infer import MODEL_REVISION, iter_comment_features, normalize_comment

logger = logging.getLogger(__name__)
AUTO_MODERATION_SCORE = 0.97
ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT / "models" / "bert_domain_head.joblib"
TRIAL_OUTPUT = ROOT / "benchmark" / "local_runs" / "rebuilt_domain_head.joblib"


def _features(lexical, embeddings, bert_scores):
    return hstack([lexical, normalize(embeddings) * 0.5, np.asarray(bert_scores)[:, None] * 0.3]).tocsr()


def _training_rows(dataset, excluded_texts):
    rows = {}
    with dataset.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            text = normalize_comment(row["Context_or_Example_Sentence"])
            key = text.casefold()
            if not text or re.search(r"\{[^{}]+\}", text) or key in excluded_texts:
                continue
            label = row["Category_of_Toxicity"] != "Neutral"
            if key not in rows:
                rows[key] = (text, {label})
            else:
                rows[key][1].add(label)
    return [(text, labels.pop()) for text, labels in rows.values() if len(labels) == 1]


def train(dataset, benchmark, output, threads):
    import torch

    if output.resolve() == ARTIFACT.resolve():
        raise ValueError("Train into a trial directory. Keep the active head separate from experiments.")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(threads)
    with benchmark.open(encoding="utf-8-sig") as file:
        benchmark_rows = json.load(file)
    excluded = {normalize_comment(row["text"]).casefold() for row in benchmark_rows}
    texts, targets = zip(*_training_rows(dataset, excluded))
    # The adapted head learns from complete, short training comments. Production
    # inference applies the same feature extraction independently to every window.
    training_texts, labels, scores, embeddings = [], [], [], []
    for owners, batch_scores, batch_embeddings, windows in iter_comment_features(texts, batch_size=24):
        for owner, score, embedding, window in zip(owners, batch_scores, batch_embeddings, windows):
            training_texts.append(window)
            labels.append(targets[owner])
            scores.append(score)
            embeddings.append(embedding)

    vectorizer = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"[^\W_]+")),
        ("character", TfidfVectorizer(analyzer="char", ngram_range=(2, 5))),
    ])
    features = _features(vectorizer.fit_transform(training_texts), embeddings, scores)
    model = LogisticRegression(C=4, class_weight="balanced", max_iter=1000).fit(features, labels)
    bundle = {
        "checkpoint": MODEL_REVISION,
        "sklearn_version": sklearn.__version__,
        "training_comments": len(texts),
        "vectorizer": vectorizer,
        "model": model,
    }
    with NamedTemporaryFile(dir=output.parent, suffix=".joblib", delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        joblib.dump(bundle, staged, compress=3)
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)
    print(f"Trained the SafeNet head on {len(texts)} unique comments.")


@lru_cache(maxsize=2)
def _load_head(modified_at):
    bundle = joblib.load(ARTIFACT)
    if bundle["checkpoint"] != MODEL_REVISION or bundle["sklearn_version"] != sklearn.__version__:
        raise ValueError("The domain head must be rebuilt for this checkpoint and scikit-learn version.")
    return bundle["vectorizer"], bundle["model"], bundle.get("automation_validation")


def _predict_windows(texts, device, batch_size, head, agreement_threshold):
    bert = [0.0] * len(texts)
    domain = None if head is None else [0.0] * len(texts)
    agreement = [False] * len(texts)
    for owners, scores, embeddings, window_texts in iter_comment_features(texts, device, batch_size):
        for owner, score in zip(owners, scores):
            bert[owner] = max(bert[owner], float(score))
        if head is None:
            continue
        vectorizer, model, _ = head
        features = _features(vectorizer.transform(window_texts), embeddings, scores)
        for owner, bert_score, score in zip(owners, scores, model.predict_proba(features)[:, 1]):
            domain[owner] = max(domain[owner], float(score))
            agreement[owner] |= min(float(bert_score), float(score)) >= agreement_threshold
    return bert, domain, agreement


def automation_validated(validation, minimum_score):
    """Require independent evidence before a head can authorize external removal."""
    if not isinstance(validation, dict) or validation.get("checkpoint") != MODEL_REVISION:
        return False
    from .benchmark.metrics import wilson_lower

    correct = validation.get("correct")
    eligible = validation.get("eligible")
    threshold = validation.get("threshold")
    return (
        isinstance(correct, int) and isinstance(eligible, int)
        and 0 <= correct <= eligible and eligible >= 30
        and isinstance(threshold, (int, float)) and threshold == minimum_score
        and validation.get("dataset_role") == "independent_test"
        and wilson_lower(correct, eligible) >= 0.95
    )


def predict(texts, device=-1, batch_size=8, *, agreement_threshold=AUTO_MODERATION_SCORE):
    try:
        head = _load_head(ARTIFACT.stat().st_mtime_ns)
    except FileNotFoundError:
        head = None
    except (ValueError, OSError, EOFError, KeyError, UnpicklingError):
        logger.warning("SafeNet domain head is unreadable or incompatible. Using BERT-only review routing.")
        head = None
    unique = list(dict.fromkeys(texts))
    bert, domain, agreement = _predict_windows(unique, device, batch_size, head, agreement_threshold)
    lookup = {text: index for index, text in enumerate(unique)}
    owners = [lookup[text] for text in texts]
    validation = head[2] if head is not None else None
    authorized = automation_validated(validation, agreement_threshold)
    return (
        [bert[index] for index in owners],
        [domain[index] for index in owners] if domain is not None else None,
        [authorized and agreement[index] for index in owners],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "cleaned_shuffled_dataset.csv")
    parser.add_argument("--benchmark", type=Path, default=ROOT / "benchmark" / "contrastive_benchmark.json")
    parser.add_argument("--output", type=Path, default=TRIAL_OUTPUT)
    parser.add_argument("--threads", type=int, default=6)
    options = parser.parse_args()
    train(options.dataset, options.benchmark, options.output, options.threads)
