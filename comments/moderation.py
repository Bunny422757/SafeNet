"""Combine BERT evidence and route comments through the moderation policy."""
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import math
import re
import logging
import numpy as np
from django.conf import settings

logger = logging.getLogger(__name__)

TOXIC_THRESHOLD = 0.45
REVIEW_THRESHOLD = 0.30
CATEGORY_CONFIDENCE_THRESHOLD = 0.70
DOMAIN_NEUTRAL_THRESHOLD = 0.35
TOXIC_AGREEMENT_THRESHOLD = 0.70
TELUGU_SCRIPT = re.compile(r"[ఀ-౿]")
LATIN_LETTER = re.compile(r"[a-zA-Z]")

TOXIC_CATEGORIES = {
    "Abusive / Insult",
    "Harassment / Bullying",
    "Hate Speech",
    "Other",
    "Sexual / Obscene",
}

# Module-level cache for retrained artifacts
_cached_bundle = None
_cached_mtimes = None


def get_retrained_model() -> Optional[Tuple[Any, Any, Any]]:
    """Safely load and cache the retrained TF-IDF + LogisticRegression model.

    Returns:
        tuple (classifier, vectorizer, label_encoder) or None if unavailable/incompatible.
    """
    global _cached_bundle, _cached_mtimes

    models_dir = Path(__file__).resolve().parents[1] / "toxicity_models" / "models"
    clf_path = models_dir / "toxicity_classifier.joblib"
    vec_path = models_dir / "tfidf_vectorizer.joblib"
    le_path = models_dir / "label_encoder.joblib"
    metrics_path = models_dir / "performance_metrics.json"

    if not (clf_path.is_file() and vec_path.is_file() and le_path.is_file() and metrics_path.is_file()):
        return None

    try:
        current_mtimes = (
            clf_path.stat().st_mtime,
            vec_path.stat().st_mtime,
            le_path.stat().st_mtime,
            metrics_path.stat().st_mtime,
        )
    except OSError:
        return None

    if _cached_bundle is not None and _cached_mtimes == current_mtimes:
        return _cached_bundle

    try:
        import json
        import joblib
        import sklearn

        metadata = json.loads(metrics_path.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or 'dataset_size' not in metadata or 'class_distribution' not in metadata:
            logger.warning("Retrained model validation failed: performance_metrics.json missing required schema")
            _cached_bundle = None
            _cached_mtimes = None
            return None

        trained_version = metadata.get("scikit_learn_version")
        if trained_version != sklearn.__version__:
            logger.warning(
                "Retrained model version mismatch: artifacts use %s, runtime uses %s. Retrain before use.",
                trained_version, sklearn.__version__,
            )
            _cached_bundle = None
            _cached_mtimes = None
            return None

        clf = joblib.load(str(clf_path))
        vec = joblib.load(str(vec_path))
        le = joblib.load(str(le_path))

        # Validate classifier and vectorizer dimensions
        if not (hasattr(clf, "coef_") and hasattr(vec, "vocabulary_")):
            logger.warning("Retrained model validation failed: missing coef_ or vocabulary_")
            _cached_bundle = None
            _cached_mtimes = None
            return None

        if clf.coef_.shape[1] != len(vec.vocabulary_):
            logger.warning(
                f"Dimension mismatch: classifier expects {clf.coef_.shape[1]} features, "
                f"vectorizer has {len(vec.vocabulary_)} features"
            )
            _cached_bundle = None
            _cached_mtimes = None
            return None

        # Validate classifier and label encoder class counts
        if not (hasattr(clf, "classes_") and hasattr(le, "classes_")):
            logger.warning("Retrained model validation failed: missing classes_")
            _cached_bundle = None
            _cached_mtimes = None
            return None

        if len(clf.classes_) != len(le.classes_):
            logger.warning(
                f"Class count mismatch: classifier has {len(clf.classes_)} classes, "
                f"label encoder has {len(le.classes_)} classes"
            )
            _cached_bundle = None
            _cached_mtimes = None
            return None

        _cached_bundle = (clf, vec, le)
        _cached_mtimes = current_mtimes
        return _cached_bundle
    except Exception as e:
        logger.warning(f"Failed to load or validate retrained model artifacts: {e}")
        _cached_bundle = None
        _cached_mtimes = None
        return None


def _category_predictions(texts):
    bundle = get_retrained_model()
    if bundle is None:
        return [(None, None)] * len(texts)
    try:
        classifier, vectorizer, encoder = bundle
        probabilities = classifier.predict_proba(vectorizer.transform(texts))
        columns = np.argmax(probabilities, axis=1)
        classes = getattr(classifier, "classes_", None)
        categories = encoder.inverse_transform(classes[columns] if classes is not None else columns)
        return [(str(category), float(row[column])) for category, row, column in zip(categories, probabilities, columns)]
    except Exception:
        logger.exception("Toxicity category inference failed")
        return [(None, None)] * len(texts)


def hybrid_classify(
    texts: list[str] | str,
    bert_scores: list[float] | None = None,
    device: int = -1,
    batch_size: int = 8,
    *,
    domain_scores: list[float] | None = None,
) -> list[dict]:
    """Classify model agreement and send ambiguous text to a human reviewer."""
    from toxicity_models.transformers.bert_infer import normalize_comment

    texts = [texts] if isinstance(texts, str) else texts
    if not texts:
        return []
    if any(not isinstance(text, str) for text in texts):
        raise ValueError("Each comment must be text.")
    texts = [normalize_comment(text) for text in texts]
    agreement = [False] * len(texts)
    if bert_scores is None:
        from toxicity_models.domain_head import predict
        threshold = settings.MODERATION_AUTOMATIC_SCORE if settings.configured else 0.97
        bert_scores, domain_scores, agreement = predict(
            texts, device, batch_size, agreement_threshold=threshold
        )
    for scores in (bert_scores, domain_scores):
        if scores is not None and (
            len(scores) != len(texts) or any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores)
        ):
            raise ValueError("Classifier scores must contain one finite probability per comment.")
    domain_scores = [None] * len(texts) if domain_scores is None else domain_scores

    results = []
    categories = _category_predictions(texts)
    for text, bert, domain, eligible, (category, confidence) in zip(
        texts, bert_scores, domain_scores, agreement, categories
    ):
        has_telugu = bool(TELUGU_SCRIPT.search(text))
        language = "Mixed script" if has_telugu and LATIN_LETTER.search(text) else "Telugu script" if has_telugu else "Unconfirmed"
        disagreement = domain is not None and (
            (bert < REVIEW_THRESHOLD and domain >= TOXIC_AGREEMENT_THRESHOLD)
            or (domain <= DOMAIN_NEUTRAL_THRESHOLD and bert >= TOXIC_AGREEMENT_THRESHOLD)
        )
        scores_text = f"TextDetox {bert:.0%}"
        if domain is not None:
            scores_text += f" ? SafeNet {domain:.0%}"
        if not text:
            decision, reason = "review", "No comment text was available."
        elif has_telugu:
            decision, reason = "review", f"Telugu script requires human review. {scores_text}."
        elif domain is None:
            decision = "neutral" if bert < REVIEW_THRESHOLD else "review"
            reason = f"SafeNet domain scores were unavailable. {scores_text}."
        elif min(bert, domain) >= TOXIC_AGREEMENT_THRESHOLD:
            decision, reason = "toxic", f"Both models flagged toxicity. {scores_text}."
        elif bert < REVIEW_THRESHOLD and domain <= DOMAIN_NEUTRAL_THRESHOLD:
            decision, reason = "neutral", f"Both models returned low toxicity scores. {scores_text}."
        elif disagreement:
            decision, reason = "review", f"The models disagreed. {scores_text}."
        else:
            decision, reason = "review", f"Model evidence calls for human review. {scores_text}."

        supports_category = category in TOXIC_CATEGORIES and confidence >= CATEGORY_CONFIDENCE_THRESHOLD
        results.append({
            "bert_probability": float(bert),
            "domain_score": float(domain) if domain is not None else None,
            "moderation_status": decision,
            "toxicity_category": "Neutral" if decision == "neutral" else category if supports_category else None,
            "retrained_confidence": confidence,
            "retrained_category": category,
            "decision_reason": reason,
            "language": language,
            "model_disagreement": disagreement,
            "auto_moderate": decision == "toxic" and eligible,
        })
    return results


def classify_label1_score(prob_label1):
    """Map the BERT LABEL_1 score to the existing moderation decision."""
    if prob_label1 > TOXIC_THRESHOLD:
        return "toxic"
    if REVIEW_THRESHOLD <= prob_label1 <= TOXIC_THRESHOLD:
        return "review"
    return "neutral"


def get_authenticated_channel_id(youtube) -> Optional[str]:
    """Retrieve the channel ID associated with this OAuth client."""
    try:
        ch_resp = youtube.channels().list(part="id", mine=True).execute()
        items = ch_resp.get("items", [])
        if items:
            return items[0].get("id")
    except Exception as e:
        logger.warning("Could not determine the authenticated channel (%s)", type(e).__name__)
    return None


def verify_comment_removal_on_youtube(youtube, comment_id: str) -> Tuple[bool, Optional[str]]:
    """Check the comment directly after the moderation request."""
    try:
        response = youtube.comments().list(part="snippet", id=comment_id).execute()
        items = response.get("items")
        if not isinstance(items, list):
            return False, "YouTube returned an invalid verification response."
        if not items:
            return True, "Comment is no longer returned by YouTube."
        status = items[0].get("snippet", {}).get("moderationStatus")
        if status == "rejected":
            return True, "YouTube reports the comment as rejected."
        return False, f"YouTube still returns the comment (status: {status or 'published'})."
    except Exception as exc:
        logger.warning("YouTube verification failed (%s)", type(exc).__name__)
        return False, "YouTube could not verify the moderation result."


def reject_toxic_comment(youtube, comment_id: str) -> Dict[str, Any]:
    """Reject or delete one toxic comment on YouTube and verify its removal.

    Handles both:
    1. Channel owner's own comments: Deleted via `youtube.comments().delete(id=comment_id)`
       (since YouTube setModerationStatus is silently ignored on self-authored comments).
    2. Third-party comments: Moderated via `youtube.comments().setModerationStatus(id=comment_id, moderationStatus='rejected')`.

    Immediately performs a fresh YouTube API read to verify the comment is no longer visible.

    Returns:
        Dict with 'action', 'verified', 'details', 'comment_id'.
    Raises:
        RuntimeError or HttpError if the YouTube operation or verification fails.
    """
    owner_channel_id = get_authenticated_channel_id(youtube)

    # Determine comment author channel ID if available
    is_owner = False
    try:
        c_res = youtube.comments().list(part="snippet", id=comment_id).execute()
        items = c_res.get("items", [])
        if items:
            author_ch = items[0].get("snippet", {}).get("authorChannelId", {}).get("value")
            if owner_channel_id and author_ch and author_ch == owner_channel_id:
                is_owner = True
    except Exception as e:
        logger.debug("YouTube author verification failed (%s)", type(e).__name__)

    if is_owner:
        youtube.comments().delete(id=comment_id).execute()
        action_taken = "deleted (self-authored)"
    else:
        youtube.comments().setModerationStatus(id=comment_id, moderationStatus="rejected").execute()
        action_taken = "rejected"

    is_verified, detail = verify_comment_removal_on_youtube(youtube, comment_id)
    if not is_verified:
        raise RuntimeError(f"YouTube moderation verification failed: {detail}")
    return {"success": True, "action": action_taken, "verified": True, "comment_id": comment_id, "details": detail}
