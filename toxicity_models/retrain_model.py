"""Train and safely promote the auxiliary feedback model.

Metrics are reported only from a stratified held-out set.  When the feedback
set is too small for that, a model can still be trained for local use but its
validation metrics are deliberately recorded as unavailable.
"""

import json
import math
import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUEUE_PATH = PROJECT_ROOT / 'comments' / 'retrain_queue.csv'
DEFAULT_MODELS_DIR = Path(__file__).resolve().parent / 'models'
ARTIFACT_NAMES = ('toxicity_classifier.joblib', 'tfidf_vectorizer.joblib', 'label_encoder.joblib', 'performance_metrics.json')
VALID_CATEGORIES = {
    'Neutral', 'Abusive / Insult', 'Harassment / Bullying', 'Hate Speech',
    'Other', 'Sexual / Obscene',
}


class TrainingError(RuntimeError):
    pass


def legacy_feedback_records(queue_path=DEFAULT_QUEUE_PATH):
    if not Path(queue_path).exists():
        return []
    try:
        frame = pd.read_csv(queue_path, header=None, names=[
            'comment_id', 'language_type', 'toxic_word', 'context', 'toxicity_category'
        ])
    except (OSError, pd.errors.ParserError) as exc:
        raise TrainingError(f'Unable to read legacy feedback CSV: {exc}') from exc
    return frame.to_dict('records')


def database_feedback_records():
    """Read newly verified feedback without making this script require Django."""
    try:
        from django.db.models import F
        from comments.models import TrainingFeedback
    except Exception:
        return []
    return list(TrainingFeedback.objects.filter(context=F('comment__text')).values(
        'comment_id', 'language_type', 'toxic_word', 'context', 'toxicity_category'
    ))


def normalize_records(records):
    frame = pd.DataFrame(records)
    if frame.empty:
        raise TrainingError('No verified feedback is available for retraining.')
    required = {'comment_id', 'context', 'toxicity_category'}
    if not required.issubset(frame.columns):
        raise TrainingError('Feedback records have an invalid schema.')
    frame = frame.drop_duplicates(subset=['comment_id'], keep='last').copy()
    frame['context'] = frame['context'].fillna('').astype(str).str.strip()
    frame['toxicity_category'] = frame['toxicity_category'].fillna('').astype(str).str.strip()
    frame = frame[(frame['context'] != '') & frame['toxicity_category'].isin(VALID_CATEGORIES)].copy()
    frame['_normalized_context'] = frame['context'].str.normalize('NFKC').str.casefold().str.split().str.join(' ')
    unanimous = frame.groupby('_normalized_context')['toxicity_category'].transform('nunique') == 1
    frame = frame[unanimous].drop_duplicates('_normalized_context').drop(columns='_normalized_context')
    if len(frame) < 2 or frame['toxicity_category'].nunique() < 2:
        raise TrainingError('At least two labelled categories and two non-empty comments are required.')
    return frame


def _evaluation_split(texts, labels):
    class_counts = labels.value_counts()
    class_count = len(class_counts)
    # Stratification requires at least two samples per class and one held-out
    # sample per class. Avoid publishing a misleading training score otherwise.
    if class_counts.min() < 2 or len(labels) < class_count * 2:
        return None
    test_count = max(class_count, math.ceil(len(labels) * 0.20))
    if len(labels) - test_count < class_count:
        return None
    try:
        return train_test_split(texts, labels, test_size=test_count, random_state=42, stratify=labels)
    except ValueError:
        return None


def _extract_top_features(model, vectorizer, encoder, top_n=6):
    """Extract top predictive features per class from fitted model."""
    top_features = {}
    try:
        feature_names = np.array(vectorizer.get_feature_names_out())
        classes = encoder.classes_
        if len(classes) == 2:
            coef = model.coef_[0]
            idx_0 = np.argsort(coef)[:top_n]
            top_features[str(classes[0])] = [str(feature_names[i]) for i in idx_0 if coef[i] < 0]
            idx_1 = np.argsort(coef)[::-1][:top_n]
            top_features[str(classes[1])] = [str(feature_names[i]) for i in idx_1 if coef[i] > 0]
        elif len(classes) > 2:
            for idx, class_name in enumerate(classes):
                coef = model.coef_[idx]
                top_indices = np.argsort(coef)[::-1][:top_n]
                top_features[str(class_name)] = [str(feature_names[i]) for i in top_indices if coef[i] > 0]
    except Exception:
        top_features = {}
    return top_features


def validate_staged_artifacts(staging_dir: Path):
    """Validate that every newly generated staged artifact is present, loadable, and structurally consistent."""
    required_files = [
        'toxicity_classifier.joblib',
        'tfidf_vectorizer.joblib',
        'label_encoder.joblib',
        'performance_metrics.json',
    ]
    for filename in required_files:
        filepath = staging_dir / filename
        if not filepath.is_file():
            raise TrainingError(f"Staged artifact validation failed: missing expected file '{filename}'.")

    # Validate classifier
    try:
        clf = joblib.load(staging_dir / 'toxicity_classifier.joblib')
    except Exception as exc:
        raise TrainingError(f"Staged artifact validation failed: unable to load classifier: {exc}") from exc
    if not (hasattr(clf, 'coef_') and hasattr(clf, 'classes_')):
        raise TrainingError("Staged artifact validation failed: classifier missing required 'coef_' or 'classes_' attributes.")

    # Validate vectorizer
    try:
        vec = joblib.load(staging_dir / 'tfidf_vectorizer.joblib')
    except Exception as exc:
        raise TrainingError(f"Staged artifact validation failed: unable to load vectorizer: {exc}") from exc
    if not hasattr(vec, 'vocabulary_') or not isinstance(vec.vocabulary_, dict) or len(vec.vocabulary_) == 0:
        raise TrainingError("Staged artifact validation failed: vectorizer missing non-empty 'vocabulary_'.")

    # Validate label encoder
    try:
        le = joblib.load(staging_dir / 'label_encoder.joblib')
    except Exception as exc:
        raise TrainingError(f"Staged artifact validation failed: unable to load label encoder: {exc}") from exc
    if not hasattr(le, 'classes_') or len(le.classes_) == 0:
        raise TrainingError("Staged artifact validation failed: label encoder missing non-empty 'classes_'.")

    # Validate dimension and class consistency between components
    if clf.coef_.shape[1] != len(vec.vocabulary_):
        raise TrainingError(
            f"Staged artifact validation failed: dimension mismatch between classifier features "
            f"({clf.coef_.shape[1]}) and vectorizer vocabulary ({len(vec.vocabulary_)})."
        )
    if len(clf.classes_) != len(le.classes_):
        raise TrainingError(
            f"Staged artifact validation failed: class count mismatch between classifier "
            f"({len(clf.classes_)}) and label encoder ({len(le.classes_)})."
        )

    # Validate performance metrics JSON
    metrics_file = staging_dir / 'performance_metrics.json'
    try:
        raw_text = metrics_file.read_text(encoding='utf-8').strip()
        if not raw_text:
            raise ValueError("Metrics file is empty.")
        metrics_data = json.loads(raw_text)
    except Exception as exc:
        raise TrainingError(f"Staged artifact validation failed: invalid performance_metrics.json: {exc}") from exc

    required_keys = {'dataset_size', 'class_distribution', 'scikit_learn_version'}
    if not required_keys.issubset(metrics_data.keys()):
        missing = required_keys - set(metrics_data.keys())
        raise TrainingError(f"Staged artifact validation failed: performance_metrics.json missing required keys: {missing}.")
    if not isinstance(metrics_data.get('class_distribution'), dict):
        raise TrainingError("Staged artifact validation failed: class_distribution in performance_metrics.json must be a dict.")


def train_and_promote(records, models_dir=DEFAULT_MODELS_DIR):
    """Train candidate artifacts, validate them in staging, and atomically replace the active model with rollback protection."""
    frame = normalize_records(records)
    texts = frame['context']
    labels = frame['toxicity_category']
    sorted_classes = sorted(labels.unique())
    class_counts = labels.value_counts()
    class_dist = {cls: int(class_counts.get(cls, 0)) for cls in sorted_classes}
    insufficient_classes = {cls: int(count) for cls, count in class_counts.items() if count < 2}

    metrics = {
        'dataset_size': int(len(frame)),
        'class_distribution': class_dist,
        'scikit_learn_version': sklearn.__version__,
        'evaluation_method': 'not available: insufficient samples per class for stratified evaluation',
        'evaluation_reason': None,
        'insufficient_classes': insufficient_classes,
        'accuracy': None,
        'precision': None,
        'recall': None,
        'f1': None,
        'confusion_matrix': None,
        'roc_auc': None,
        'cv_accuracy': None,
        'cv_method': None,
        'top_features': {},
    }

    if insufficient_classes:
        class_list_str = ', '.join(f"{k} ({v} sample{'s' if v != 1 else ''})" for k, v in sorted(insufficient_classes.items()))
        metrics['evaluation_reason'] = (
            f"Stratified evaluation requires at least 2 samples in every category (minimum 1 training and 1 held-out test sample). "
            f"Category with insufficient samples: {class_list_str}. "
            f"Full validation metrics will be computed once each category has at least 2 verified samples."
        )
    elif len(labels) < len(class_counts) * 2:
        metrics['evaluation_reason'] = (
            f"Stratified evaluation requires at least {len(class_counts) * 2} total samples across {len(class_counts)} categories "
            f"(minimum 1 training and 1 test sample per class). Current total: {len(labels)} samples."
        )

    vectorizer = TfidfVectorizer(max_features=1000)
    features = vectorizer.fit_transform(texts)
    encoder = LabelEncoder()
    encoded_labels = encoder.fit_transform(labels)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(features, encoded_labels)

    metrics['top_features'] = _extract_top_features(model, vectorizer, encoder)

    evaluation = _evaluation_split(texts, labels)
    if evaluation is not None:
        train_texts, test_texts, train_labels, test_labels = evaluation
        eval_vec = TfidfVectorizer(max_features=1000)
        train_feats = eval_vec.fit_transform(train_texts)
        eval_model = LogisticRegression(max_iter=1000, random_state=42)
        eval_model.fit(train_feats, train_labels)

        test_feats = eval_vec.transform(test_texts)
        predictions = eval_model.predict(test_feats)
        precision, recall, f1, _ = precision_recall_fscore_support(
            test_labels, predictions, average='weighted', zero_division=0
        )
        cm = confusion_matrix(test_labels, predictions, labels=sorted_classes).tolist()

        roc_auc = None
        try:
            if hasattr(eval_model, 'predict_proba'):
                probs = eval_model.predict_proba(test_feats)
                if len(eval_model.classes_) == 2:
                    roc_auc = float(roc_auc_score(test_labels, probs[:, 1]))
                elif len(eval_model.classes_) > 2:
                    roc_auc = float(roc_auc_score(
                        test_labels, probs, multi_class='ovr', average='weighted', labels=eval_model.classes_
                    ))
        except Exception:
            roc_auc = None

        cv_accuracy = None
        cv_method = None
        try:
            min_count = int(class_counts.min())
            if min_count >= 2:
                k = min(min_count, 5)
                skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
                cv_model = LogisticRegression(max_iter=1000, random_state=42)
                cv_scores = cross_val_score(cv_model, features, encoded_labels, cv=skf)
                cv_accuracy = float(np.mean(cv_scores))
                cv_method = f"{k}-fold stratified cross-validation"
        except Exception:
            cv_accuracy = None
            cv_method = None

        metrics.update({
            'evaluation_method': 'stratified held-out test set (random_state=42)',
            'evaluation_reason': None,
            'insufficient_classes': {},
            'train_size': int(len(train_texts)),
            'test_size': int(len(test_texts)),
            'accuracy': float(accuracy_score(test_labels, predictions)),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'confusion_matrix': cm,
            'roc_auc': roc_auc,
            'cv_accuracy': cv_accuracy,
            'cv_method': cv_method,
        })

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = models_dir / f".staging_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    staging_dir.mkdir(parents=True, exist_ok=True)
    try:
        artifact_map = {
            'toxicity_classifier.joblib': model,
            'tfidf_vectorizer.joblib': vectorizer,
            'label_encoder.joblib': encoder,
        }
        for filename, artifact in artifact_map.items():
            joblib.dump(artifact, staging_dir / filename)
        (staging_dir / 'performance_metrics.json').write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8'
        )

        # Step 2: Validate all staged artifacts BEFORE touching any production files
        validate_staged_artifacts(staging_dir)

        promote_category_artifacts(staging_dir, models_dir)

    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
    return metrics


def promote_category_artifacts(staging_dir, models_dir):
    """Publish a validated local category bundle with a rollback snapshot."""
    # Step 1: Create backups of all existing production artifacts.
    # If backup creation fails for ANY existing file, abort immediately without touching production files!
    backup_created = {}
    for filename in ARTIFACT_NAMES:
        target = models_dir / filename
        if target.exists():
            backup_path = target.with_suffix(target.suffix + '.bak')
            try:
                shutil.copy2(target, backup_path)
                backup_created[filename] = backup_path
            except OSError as exc:
                raise TrainingError(
                    f"Model promotion aborted: failed to create safety backup for '{filename}': {exc}"
                ) from exc

    # Step 3: Promote staged files with automated rollback protection
    promoted_files = []
    try:
        for filename in ARTIFACT_NAMES:
            staged_file = staging_dir / filename
            target_file = models_dir / filename
            os.replace(staged_file, target_file)
            promoted_files.append(filename)
    except Exception as exc:
        # ROLLBACK: Restore previously existing files from backup and delete newly promoted ones
        for filename in promoted_files:
            target_file = models_dir / filename
            if filename in backup_created and backup_created[filename].exists():
                try:
                    shutil.copy2(backup_created[filename], target_file)
                except OSError:
                    pass
            else:
                try:
                    target_file.unlink(missing_ok=True)
                except OSError:
                    pass
        raise TrainingError(f"Model promotion failed during file replacement; rolled back: {exc}") from exc


def restore_category_backup(models_dir=DEFAULT_MODELS_DIR):
    """Restore the saved previous bundle after staging and validation."""
    with tempfile.TemporaryDirectory(prefix=".restore_", dir=models_dir) as temp:
        stage = Path(temp)
        for name in ARTIFACT_NAMES:
            backup = models_dir / (name + ".bak")
            if not backup.is_file():
                raise TrainingError("The previous category checkpoint is incomplete.")
            shutil.copy2(backup, stage / name)
        validate_staged_artifacts(stage)
        promote_category_artifacts(stage, models_dir)


def main():
    try:
        metrics = train_and_promote(legacy_feedback_records())
    except TrainingError as exc:
        print(f'Retraining skipped: {exc}')
        return 1
    print(f'Model promoted. Evaluation: {metrics["evaluation_method"]}.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
