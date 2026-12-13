"""Small, testable services for YouTube synchronization and moderation."""

from dataclasses import dataclass
from datetime import datetime, timezone as datetime_timezone
from hashlib import sha256
from itertools import islice
import logging
import re
from time import sleep
from typing import Any, Iterable

from django.conf import settings
from django.db import IntegrityError, transaction
from googleapiclient.errors import HttpError
from django.utils import timezone

from .models import ChannelVideo, Comment, ModerationAction
from .moderation import hybrid_classify, reject_toxic_comment


logger = logging.getLogger(__name__)
CLASSIFICATION_BATCH_SIZE = 64
CLASSIFICATION_FAILED = "Classification failed:"
HUMAN_DECISION = "Human reviewer"
VIDEO_ID_RE = re.compile(r'^[A-Za-z0-9_-]{11}$')


class YouTubeFetchError(RuntimeError):
    """A recoverable error reported by the YouTube API while synchronizing."""


def validate_video_id(video_id: str | None) -> str:
    value = (video_id or '').strip()
    if not VIDEO_ID_RE.fullmatch(value):
        raise ValueError('Enter a valid 11-character YouTube video ID.')
    return value


def parse_published_at(value: Any):
    """Return a timezone-aware timestamp even when API metadata is incomplete."""
    if not value or not isinstance(value, str):
        return timezone.now()
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=datetime_timezone.utc)
    except ValueError:
        return timezone.now()


def iter_comment_pages(youtube, video_id: str, page_size: int = 100) -> Iterable[dict]:
    """Yield every page of top-level comments for one video."""
    page_token = None
    seen_tokens = set()
    while True:
        kwargs = {
            'part': 'snippet',
            'videoId': video_id,
            'textFormat': 'plainText',
            'maxResults': min(max(page_size, 1), 100),
        }
        if page_token:
            kwargs['pageToken'] = page_token
        try:
            response = _read_youtube(lambda: youtube.commentThreads().list(**kwargs))
        except Exception as exc:
            logger.warning('YouTube comment page failed for video %s (%s)', video_id, type(exc).__name__)
            raise YouTubeFetchError('YouTube could not fetch comments. Check your connection and try again.') from exc
        if not isinstance(response, dict):
            raise YouTubeFetchError('YouTube returned an invalid comment response.')
        yield response
        page_token = response.get('nextPageToken')
        if not page_token:
            break
        if not isinstance(page_token, str) or page_token in seen_tokens:
            raise YouTubeFetchError('YouTube returned an invalid pagination token.')
        seen_tokens.add(page_token)


def _read_youtube(request_factory):
    for attempt in range(3):
        try:
            return request_factory().execute()
        except HttpError as error:
            if error.resp.status not in {429, 500, 502, 503, 504} or attempt == 2:
                raise
        except (TimeoutError, ConnectionError):
            if attempt == 2:
                raise
        sleep(0.25 * 2 ** attempt)



def _comment_values(item: dict, video_id: str):
    if not isinstance(item, dict):
        return None
    thread = item.get('snippet')
    top_level = thread.get('topLevelComment') if isinstance(thread, dict) else None
    snippet = top_level.get('snippet') if isinstance(top_level, dict) else None
    if not isinstance(snippet, dict):
        return None
    comment_id = top_level.get('id') if isinstance(top_level, dict) else None
    if not comment_id:
        return None
    comment_id = str(comment_id)[:100]
    if not comment_id:
        return None
    text = snippet.get('textOriginal') or snippet.get('textDisplay') or ''
    author = snippet.get('authorDisplayName') or 'Unknown author'
    like_count = snippet.get('likeCount', 0)
    try:
        like_count = int(like_count)
    except (TypeError, ValueError):
        like_count = 0
    return {
        'comment_id': comment_id,
        'video_id': video_id,
        'author': str(author)[:255],
        'text': str(text),
        'like_count': max(like_count, 0),
        'published_at': parse_published_at(snippet.get('publishedAt')),
    }


def record_action(comment, action: str, *, user=None, success=None, reason='', details='', result=None):
    return ModerationAction.objects.create(
        comment=comment,
        video_id=comment.video_id,
        action=action,
        user=user,
        classification=comment.classification,
        reason=reason or '',
        success=success,
        details=details or '',
        result=result or {},
    )


def prediction_snapshot(comment):
    return {
        'text_sha256': sha256(comment.text.encode()).hexdigest(),
        'classification': comment.classification,
        'category': comment.classification_category,
        'reason': comment.classification_reason,
        'bert_score': comment.bert_score,
        'domain_score': comment.domain_score,
        'language': comment.language,
        'disagreement': comment.model_disagreement,
    }


def _apply_removal(comment, youtube, action_name, *, user=None, reason=''):
    try:
        with transaction.atomic():
            current = Comment.objects.select_for_update().get(pk=comment.pk)
            if current.moderation_status == 'deleted':
                return True, 'This comment is already marked deleted.'
            if (current.text, current.classification, current.classification_reason) != (
                comment.text, comment.classification, comment.classification_reason
            ):
                return False, 'The comment changed. Refresh the page and review it again.'
            action = record_action(current, action_name, user=user, reason=reason)
    except IntegrityError:
        if ModerationAction.objects.filter(
            comment=comment, action__in=['delete_requested', 'auto_moderated'], success__isnull=True
        ).exists():
            return False, 'A YouTube moderation request is already in progress.'
        raise

    try:
        result = reject_toxic_comment(youtube, comment.pk)
        success, details = True, result.get('details', '')
    except HttpError as exc:
        success, details = False, f'YouTube returned HTTP {exc.resp.status} during moderation.'
    except Exception as exc:
        success, details = False, str(exc)

    with transaction.atomic():
        action.success = success
        action.details = details
        action.save(update_fields=['success', 'details'])
        locked_comment = Comment.objects.filter(pk=comment.pk)
        if not success:
            locked_comment = locked_comment.exclude(moderation_status='deleted')
        locked_comment.update(moderation_status='deleted' if success else 'failed')
    comment.refresh_from_db(fields=['moderation_status'])
    return success, details


def apply_auto_deletion(comment, youtube, reason=''):
    return _apply_removal(
        comment, youtube, 'auto_moderated',
        reason=reason or comment.classification_reason or 'Automatically identified as toxic.',
    )


def apply_human_deletion(comment, youtube, user, reason=''):
    return _apply_removal(comment, youtube, 'delete_requested', user=user, reason=reason)


@dataclass
class SyncResult:
    fetched: int = 0
    created: int = 0
    updated: int = 0
    skipped: int = 0
    neutral: int = 0
    review: int = 0
    toxic: int = 0
    moderation_failures: int = 0
    classification_failures: int = 0


def classify_comments(comments, *, youtube=None, result=None):
    """Classify stored text in bounded batches and audit each committed decision."""
    result = SyncResult() if result is None else result
    pending = iter(comments)
    while batch := list(islice(pending, CLASSIFICATION_BATCH_SIZE)):
        try:
            classifications = hybrid_classify([comment.text for comment in batch])
            if len(classifications) != len(batch):
                raise ValueError("Classifier returned an unexpected result count.")
        except Exception:
            logger.exception("Comment classification failed")
            classifications = [None] * len(batch)

        for comment, prediction in zip(batch, classifications):
            if comment.moderation_status == 'deleted' or comment.classification_reason.startswith(HUMAN_DECISION):
                continue
            previous = {
                'text': comment.text,
                'classification': comment.classification,
                'classification_reason': comment.classification_reason,
                'moderation_status': comment.moderation_status,
            }
            if prediction is None:
                prediction = {
                    'moderation_status': 'review',
                    'decision_reason': f'{CLASSIFICATION_FAILED} Model unavailable. Sync again to retry.',
                }
                succeeded = False
            else:
                succeeded = True
            decision = prediction.get('moderation_status')
            if decision not in {'neutral', 'review', 'toxic'}:
                decision = 'review'
            comment.classification = decision
            comment.classification_category = prediction.get('toxicity_category') or ''
            comment.classification_reason = prediction.get('decision_reason') or ''
            comment.moderation_status = 'kept' if decision == 'neutral' else 'pending'
            comment.bert_score = prediction.get('bert_probability')
            comment.domain_score = prediction.get('domain_score')
            comment.language = prediction.get('language') or 'Unconfirmed'
            comment.model_disagreement = bool(prediction.get('model_disagreement'))
            with transaction.atomic():
                updated = Comment.objects.filter(pk=comment.pk, **previous).update(
                    classification=decision,
                    classification_category=comment.classification_category,
                    classification_reason=comment.classification_reason,
                    moderation_status=comment.moderation_status,
                    bert_score=comment.bert_score,
                    domain_score=comment.domain_score,
                    language=comment.language,
                    model_disagreement=comment.model_disagreement,
                )
                if not updated:
                    continue
                record_action(comment, 'classified', success=succeeded, reason=comment.classification_reason,
                              result=prediction_snapshot(comment))
            setattr(result, decision, getattr(result, decision) + 1)
            if not succeeded:
                result.classification_failures += 1

            if youtube is not None and decision == 'toxic' and prediction.get('auto_moderate', False):
                success, _ = apply_auto_deletion(comment, youtube)
                if not success:
                    result.moderation_failures += 1
    return result


def sync_video_comments(youtube, video_id: str, *, page_size: int = 100, apply_youtube_moderation: bool | None = None) -> SyncResult:
    """Refresh top-level comments and classify new, edited, and retryable text."""
    video_id = validate_video_id(video_id)
    video = ChannelVideo.objects.filter(video_id=video_id)
    try:
        result = _sync_video_comments(youtube, video_id, page_size, apply_youtube_moderation)
    except YouTubeFetchError:
        video.update(sync_status='failed')
        raise
    status = 'needs_attention' if result.classification_failures or result.moderation_failures else 'complete'
    video.update(last_sync_at=timezone.now(), sync_status=status)
    return result


def _sync_video_comments(youtube, video_id, page_size, apply_youtube_moderation):
    if apply_youtube_moderation is None:
        apply_youtube_moderation = settings.AUTO_MODERATE_TOXIC
    result = SyncResult()
    needs_classification = []
    seen_comment_ids = set()
    malformed = False
    previously_visible = set(
        Comment.objects.filter(video_id=video_id).exclude(moderation_status='deleted')
        .values_list('pk', flat=True)
    )

    for page in iter_comment_pages(youtube, video_id, page_size=page_size):
        items = page.get('items', [])
        if not isinstance(items, list):
            raise YouTubeFetchError('YouTube returned malformed comment items.')
        result.fetched += len(items)
        for item in items:
            values = _comment_values(item, video_id)
            malformed = malformed or values is None
            if not values or values['comment_id'] in seen_comment_ids:
                result.skipped += 1
                continue
            seen_comment_ids.add(values['comment_id'])
            with transaction.atomic():
                comment, created = Comment.objects.select_for_update().get_or_create(
                    comment_id=values['comment_id'], defaults=values
                )
                if comment.video_id != video_id:
                    result.skipped += 1
                    continue
                if created:
                    result.created += 1
                else:
                    changed = []
                    for field in ('author', 'text', 'like_count', 'published_at'):
                        if getattr(comment, field) != values[field]:
                            setattr(comment, field, values[field])
                            changed.append(field)
                    if 'text' in changed or comment.moderation_status == 'deleted':
                        comment.classification = 'unclassified'
                        comment.classification_category = ''
                        comment.classification_reason = ''
                        comment.moderation_status = 'pending'
                        comment.bert_score = None
                        comment.domain_score = None
                        comment.language = ''
                        comment.model_disagreement = False
                        changed.extend((
                            'classification', 'classification_category',
                            'classification_reason', 'moderation_status',
                            'bert_score', 'domain_score', 'language', 'model_disagreement',
                        ))
                    if changed:
                        comment.save(update_fields=changed)
                        result.updated += 1
                if comment.classification == 'unclassified' or comment.classification_reason.startswith(CLASSIFICATION_FAILED):
                    needs_classification.append(comment)

    # A failed or incomplete YouTube listing never marks missing rows as deleted.
    missing = iter(()) if malformed else iter(previously_visible - seen_comment_ids)
    while batch := list(islice(missing, CLASSIFICATION_BATCH_SIZE)):
        Comment.objects.filter(video_id=video_id, pk__in=batch).update(moderation_status='deleted')

    return classify_comments(
        needs_classification, youtube=youtube if apply_youtube_moderation else None, result=result
    )
