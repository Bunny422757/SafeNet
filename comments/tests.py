import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.test import Client, TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from comments.models import ChannelVideo, Comment, ModerationAction, TrainingFeedback, YouTubeChannel
from comments.services import YouTubeFetchError, apply_auto_deletion, apply_human_deletion, sync_video_comments
from comments.youtube_service import get_youtube_service_for_user, sync_channel_videos, OAuthAuthorizationRequired
from comments.moderation import get_retrained_model
from toxicity_models.retrain_model import TrainingError, train_and_promote, validate_staged_artifacts


def comment_item(comment_id, text='Hello', **snippet_values):
    snippet = {
        'textDisplay': text, 'authorDisplayName': 'Author', 'likeCount': 2,
        'publishedAt': '2026-01-01T12:00:00Z',
    }
    snippet.update(snippet_values)
    return {'snippet': {'topLevelComment': {'id': comment_id, 'snippet': snippet}}}


class FakeRequest:
    def __init__(self, response=None, error=None):
        self.response, self.error = response, error

    def execute(self):
        if self.error:
            raise self.error
        return self.response


class FakeThreads:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def list(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        return FakeRequest(error=response) if isinstance(response, Exception) else FakeRequest(response=response)


class FakeYouTube:
    def __init__(self, responses):
        self.threads = FakeThreads(responses)

    def commentThreads(self):
        return self.threads


class AuthenticationAndHttpTests(TestCase):
    def setUp(self):
        self.staff = get_user_model().objects.create_user('staff', password='pass', is_staff=True)
        self.user = get_user_model().objects.create_user('member', password='pass')
        self.comment = Comment.objects.create(
            comment_id='comment-1', video_id='aBcDeFgHiJ1', author='Author', text='Text', published_at=timezone.now()
        )

    def test_anonymous_dashboard_redirects_to_login(self):
        response = self.client.get(reverse('dashboard'))
        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse('login'), response.url)

    def test_login_form_authenticates_user(self):
        response = self.client.post(reverse('login'), {'username': 'member', 'password': 'pass'}, follow=True)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.wsgi_request.user.is_authenticated)

    def test_authenticated_user_can_view_dashboard_but_not_modify(self):
        self.client.force_login(self.user)
        self.assertEqual(self.client.get(reverse('dashboard')).status_code, 200)
        self.assertEqual(self.client.get(reverse('home')).status_code, 200)
        self.assertEqual(self.client.get(reverse('log_analytics')).status_code, 200)
        self.assertEqual(self.client.get(reverse('model_performance')).status_code, 200)
        response = self.client.post(reverse('add_video'), {'video_id': 'aBcDeFgHiJ1'})
        self.assertEqual(response.status_code, 403)

    def test_staff_actions_are_post_only_and_csrf_protected(self):
        self.client.force_login(self.staff)
        self.assertEqual(self.client.get(reverse('add_video')).status_code, 405)
        self.assertEqual(self.client.get(reverse('delete_comment', args=[self.comment.comment_id])).status_code, 405)
        for name in ('fetch_comments', 'fetch_all_comments', 'neutral_and_queue', 'reclassify_and_delete', 'retrain_model'):
            self.assertEqual(self.client.get(reverse(name)).status_code, 405)
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.staff)
        response = csrf_client.post(reverse('add_video'), {'video_id': 'aBcDeFgHiJ1'})
        self.assertEqual(response.status_code, 403)

    def test_staff_can_add_valid_video_and_invalid_ids_are_rejected(self):
        self.client.force_login(self.staff)
        valid = self.client.post(reverse('add_video'), {'video_id': 'aBcDeFgHiJ1'})
        self.assertEqual(valid.status_code, 200)
        self.assertEqual(valid.json()['video_id'], 'aBcDeFgHiJ1')
        invalid = self.client.post(reverse('add_video'), {'video_id': 'not-valid'})
        self.assertEqual(invalid.status_code, 400)


class YouTubeSynchronizationTests(TestCase):
    @patch('comments.services.hybrid_classify')
    def test_multiple_pages_multiple_videos_and_duplicates(self, classify):
        classify.side_effect = [
            [
                {'moderation_status': 'neutral', 'toxicity_category': 'Neutral', 'decision_reason': 'safe'},
                {'moderation_status': 'review', 'toxicity_category': 'Review', 'decision_reason': 'borderline'},
                {'moderation_status': 'toxic', 'toxicity_category': 'Abusive / Insult', 'decision_reason': 'toxic'},
            ],
            [{'moderation_status': 'toxic', 'toxicity_category': 'Abusive / Insult', 'decision_reason': 'toxic'}],
        ]
        youtube = FakeYouTube([
            {'items': [comment_item('one'), comment_item('two')], 'nextPageToken': 'next'},
            {'items': [comment_item('one'), comment_item('three')]},
        ])
        first = sync_video_comments(youtube, 'aBcDeFgHiJ1', apply_youtube_moderation=False)
        self.assertEqual(first.fetched, 4)
        self.assertEqual(first.created, 3)
        self.assertEqual(first.skipped, 1)
        self.assertEqual(len(youtube.threads.calls), 2)
        self.assertEqual(youtube.threads.calls[1]['pageToken'], 'next')
        self.assertEqual(Comment.objects.filter(video_id='aBcDeFgHiJ1').count(), 3)
        self.assertEqual(Comment.objects.get(comment_id='three').classification, 'toxic')

        other = FakeYouTube([{'items': [comment_item('four')]}])
        second = sync_video_comments(other, 'zYxWvUtSrQ0', apply_youtube_moderation=False)
        self.assertEqual(second.created, 1)
        self.assertEqual(Comment.objects.filter(video_id='zYxWvUtSrQ0').count(), 1)

    @patch('comments.services.hybrid_classify', return_value=[{
        'moderation_status': 'neutral', 'toxicity_category': 'Neutral', 'decision_reason': 'safe'
    }])
    def test_missing_fields_are_safe(self, classify):
        youtube = FakeYouTube([{'items': [
            comment_item('safe', authorDisplayName=None, textDisplay=None, publishedAt='bad-date', likeCount='bad'),
            {'snippet': {'topLevelComment': {'snippet': {}}}},
        ]}])
        result = sync_video_comments(youtube, 'aBcDeFgHiJ1', apply_youtube_moderation=False)
        comment = Comment.objects.get(comment_id='safe')
        self.assertEqual(result.created, 1)
        self.assertEqual(result.skipped, 1)
        self.assertEqual(comment.author, 'Unknown author')
        self.assertEqual(comment.like_count, 0)
        self.assertTrue(comment.published_at)

    @patch('comments.services.hybrid_classify')
    def test_edited_text_is_reclassified_and_failed_inference_is_retryable(self, classify):
        video_id = 'aBcDeFgHiJ1'
        comment = Comment.objects.create(
            comment_id='edited', video_id=video_id, text='Original',
            classification='neutral', moderation_status='kept',
        )
        classify.side_effect = [
            RuntimeError('BERT unavailable'),
            [{'moderation_status': 'toxic', 'auto_moderate': False}],
        ]
        def youtube():
            return FakeYouTube([{'items': [comment_item('edited', text='Edited')]}])

        with self.assertLogs('comments.services', level='ERROR'):
            sync_video_comments(youtube(), video_id, apply_youtube_moderation=True)
        comment.refresh_from_db()
        self.assertEqual((comment.text, comment.classification), ('Edited', 'review'))
        with patch('comments.services.reject_toxic_comment') as reject:
            sync_video_comments(youtube(), video_id, apply_youtube_moderation=True)
            reject.assert_not_called()
        comment.refresh_from_db()
        self.assertEqual((comment.classification, comment.moderation_status), ('toxic', 'pending'))
        self.assertEqual([call.args[0] for call in classify.call_args_list], [['Edited'], ['Edited']])

    def test_api_failure_and_invalid_response_are_reported(self):
        with self.assertRaises(YouTubeFetchError):
            sync_video_comments(FakeYouTube([RuntimeError('quota')]), 'aBcDeFgHiJ1')
        with self.assertRaises(YouTubeFetchError):
            sync_video_comments(FakeYouTube([{'items': 'not-a-list'}]), 'aBcDeFgHiJ1')


class ModerationTests(TestCase):
    def setUp(self):
        self.staff = get_user_model().objects.create_user('staff', password='pass', is_staff=True)
        self.comment = Comment.objects.create(
            comment_id='delete-me', video_id='aBcDeFgHiJ1', author='Author', text='Bad text', published_at=timezone.now(),
            classification='review', moderation_status='pending',
        )

    @patch('comments.moderation.get_retrained_model', return_value=None)
    def test_model_agreement_boundaries(self, _model):
        from comments.moderation import hybrid_classify
        result = hybrid_classify(
            ['x'] * 5, bert_scores=[0.25, 0.2999, 0.30, 0.70, 0.70],
            domain_scores=[0.35, 0.36, 0.30, 0.69, 0.70],
        )
        self.assertEqual([row['moderation_status'] for row in result],
                         ['neutral', 'review', 'review', 'review', 'toxic'])
        self.assertFalse(any(row['auto_moderate'] for row in result))

    @patch('comments.moderation.get_retrained_model')
    def test_category_model_cannot_escalate_borderline_review(self, get_model):
        class Vectorizer:
            def transform(self, texts):
                return texts
        class Classifier:
            def predict_proba(self, features):
                return [[0.9, 0.1]]
        class Encoder:
            def inverse_transform(self, values):
                return ['Hate Speech']
        get_model.return_value = (Classifier(), Vectorizer(), Encoder())
        from comments.moderation import hybrid_classify
        result = hybrid_classify(['x'], bert_scores=[0.30], domain_scores=[0.90])[0]
        self.assertEqual(result['moderation_status'], 'review')
        self.assertEqual(result['toxicity_category'], 'Hate Speech')

    @patch('comments.services.reject_toxic_comment', return_value={'details': 'verified'})
    def test_successful_deletion_creates_audit_record(self, _delete):
        success, _ = apply_human_deletion(self.comment, object(), self.staff, 'reviewed')
        self.comment.refresh_from_db()
        self.assertTrue(success)
        self.assertEqual(self.comment.moderation_status, 'deleted')
        self.assertTrue(ModerationAction.objects.get(comment=self.comment).success)

    @patch('comments.services.reject_toxic_comment', side_effect=RuntimeError('verification failed'))
    def test_failed_deletion_is_not_marked_successful(self, _delete):
        success, _ = apply_human_deletion(self.comment, object(), self.staff, 'reviewed')
        self.comment.refresh_from_db()
        action = ModerationAction.objects.get(comment=self.comment)
        self.assertFalse(success)
        self.assertEqual(self.comment.moderation_status, 'failed')
        self.assertFalse(action.success)

    @patch('comments.services.reject_toxic_comment', return_value={'details': 'verified'})
    @patch('comments.youtube_service.get_youtube_service', return_value=object())
    def test_reclassification_creates_feedback_only_after_verified_deletion(self, _youtube, _delete):
        self.client.force_login(self.staff)
        response = self.client.post(reverse('reclassify_and_delete'), {
            'comment_id': self.comment.comment_id,
            'language_type': 'English',
            'toxic_word': 'bad',
            'toxicity_category': 'Abusive / Insult',
        })
        self.assertEqual(response.status_code, 200)
        self.assertTrue(TrainingFeedback.objects.filter(comment=self.comment).exists())

    @patch('comments.services.reject_toxic_comment', side_effect=RuntimeError('verification failed'))
    @patch('comments.youtube_service.get_youtube_service', return_value=object())
    def test_reclassification_failure_does_not_create_feedback(self, _youtube, _delete):
        self.client.force_login(self.staff)
        response = self.client.post(reverse('reclassify_and_delete'), {
            'comment_id': self.comment.comment_id,
            'language_type': 'English',
            'toxic_word': 'bad',
            'toxicity_category': 'Abusive / Insult',
        })
        self.assertEqual(response.status_code, 502)
        self.assertFalse(TrainingFeedback.objects.filter(comment=self.comment).exists())


@override_settings(AUTO_MODERATE_TOXIC=True)
class AutomaticModerationFlowTests(TestCase):
    """Verifies that newly fetched toxic comments are automatically deleted from YouTube."""

    def setUp(self):
        self.staff = get_user_model().objects.create_user('staff-auto', password='safe-pass', is_staff=True)
        self.client = Client()
        self.client.force_login(self.staff)

    @patch('comments.services.reject_toxic_comment')
    @patch('comments.services.hybrid_classify')
    def test_sync_auto_moderates_toxic_and_preserves_neutral_and_review(self, mock_classify, mock_reject):
        """1. Neutral remains kept, 2. Review remains pending, 3. Toxic is automatically deleted with audit log."""
        mock_classify.return_value = [
            {'moderation_status': 'neutral', 'toxicity_category': 'Neutral', 'decision_reason': 'Safe comment'},
            {'moderation_status': 'review', 'toxicity_category': 'Review', 'decision_reason': 'Borderline text'},
            {'moderation_status': 'toxic', 'auto_moderate': True, 'toxicity_category': 'Hate Speech', 'decision_reason': 'Toxic content'},
        ]
        mock_reject.return_value = {'details': 'YouTube API delete verified'}

        youtube = FakeYouTube([{'items': [
            comment_item('comm-neutral-101', text='great video'),
            comment_item('comm-review-102', text='maybe borderline'),
            comment_item('comm-toxic-103', text='offensive hate speech'),
        ]}])

        video_id = 'xYz12345678'
        result = sync_video_comments(youtube, video_id)

        # Neutral comment: kept
        neutral_c = Comment.objects.get(comment_id='comm-neutral-101')
        self.assertEqual(neutral_c.classification, 'neutral')
        self.assertEqual(neutral_c.moderation_status, 'kept')

        # Review comment: pending (NOT deleted)
        review_c = Comment.objects.get(comment_id='comm-review-102')
        self.assertEqual(review_c.classification, 'review')
        self.assertEqual(review_c.moderation_status, 'pending')

        # Toxic comment: automatically deleted from YouTube and DB updated
        toxic_c = Comment.objects.get(comment_id='comm-toxic-103')
        self.assertEqual(toxic_c.classification, 'toxic')
        self.assertEqual(toxic_c.moderation_status, 'deleted')

        # reject_toxic_comment must be called ONLY for the toxic comment ID, without any manual button click
        mock_reject.assert_called_once_with(youtube, 'comm-toxic-103')

        # Audit action record check
        auto_action = ModerationAction.objects.get(comment=toxic_c, action='auto_moderated')
        self.assertTrue(auto_action.success)
        self.assertIsNone(auto_action.user)
        self.assertEqual(auto_action.video_id, video_id)
        self.assertIn('Toxic content', auto_action.reason)

        # No deletion audit actions should exist for neutral or review comments
        self.assertFalse(ModerationAction.objects.filter(comment=neutral_c, action='auto_moderated').exists())
        self.assertFalse(ModerationAction.objects.filter(comment=review_c, action='auto_moderated').exists())

    @patch('comments.services.reject_toxic_comment', side_effect=RuntimeError('YouTube API 403 quota or permission error'))
    @patch('comments.services.hybrid_classify')
    def test_failed_youtube_deletion_records_failure_state(self, mock_classify, mock_reject):
        """4. Failed YouTube deletion stores failed moderation status and error details."""
        mock_classify.return_value = [
            {'moderation_status': 'toxic', 'auto_moderate': True, 'toxicity_category': 'Abusive / Insult', 'decision_reason': 'Insulting text'},
        ]
        youtube = FakeYouTube([{'items': [
            comment_item('comm-toxic-failed', text='abusive insult'),
        ]}])
        video_id = 'fAiL9876543'
        result = sync_video_comments(youtube, video_id)

        self.assertEqual(result.moderation_failures, 1)
        toxic_c = Comment.objects.get(comment_id='comm-toxic-failed')
        self.assertEqual(toxic_c.classification, 'toxic')
        self.assertEqual(toxic_c.moderation_status, 'failed')

        action = ModerationAction.objects.get(comment=toxic_c, action='auto_moderated')
        self.assertFalse(action.success)
        self.assertIn('YouTube API 403', action.details)

    @patch('comments.services.reject_toxic_comment')
    @patch('comments.services.hybrid_classify')
    def test_web_fetch_comments_flow_on_new_video_triggers_auto_deletion(self, mock_classify, mock_reject):
        """6. Automatic behavior works on any newly added/different YouTube video via the web fetch view."""
        mock_classify.return_value = [
            {'moderation_status': 'neutral', 'toxicity_category': 'Neutral', 'decision_reason': 'Safe'},
            {'moderation_status': 'review', 'toxicity_category': 'Review', 'decision_reason': 'Borderline'},
            {'moderation_status': 'toxic', 'auto_moderate': True, 'toxicity_category': 'Hate Speech', 'decision_reason': 'Hate speech detected'},
        ]
        mock_reject.return_value = {'details': 'Deleted from YouTube'}

        new_video_id = 'NeWVidE0099'
        youtube = FakeYouTube([{'items': [
            comment_item('yt-auto-neutral', text='Nice video!'),
            comment_item('yt-auto-review', text='Debatable video content'),
            comment_item('yt-auto-toxic', text='Extremely hateful comment'),
        ]}])

        with patch('comments.youtube_service.get_youtube_service', return_value=youtube):
            response = self.client.post(reverse('fetch_comments'), {'video_id': new_video_id})

        self.assertEqual(response.status_code, 302)
        mock_reject.assert_called_once_with(youtube, 'yt-auto-toxic')

        # Verify DB records
        toxic = Comment.objects.get(comment_id='yt-auto-toxic')
        self.assertEqual(toxic.moderation_status, 'deleted')
        self.assertEqual(toxic.video_id, new_video_id)

        neutral = Comment.objects.get(comment_id='yt-auto-neutral')
        self.assertEqual(neutral.moderation_status, 'kept')

        review = Comment.objects.get(comment_id='yt-auto-review')
        self.assertEqual(review.moderation_status, 'pending')

        # Check dashboard metrics for this new video
        dash_response = self.client.get(reverse('dashboard_video', args=[new_video_id]))
        self.assertEqual(dash_response.status_code, 200)
        self.assertEqual(dash_response.context['stats']['deleted'], 1)
        self.assertEqual(dash_response.context['stats']['neutral'], 1)
        self.assertEqual(dash_response.context['stats']['review'], 1)
        self.assertEqual(dash_response.context['stats']['total'], 3)

    @patch('comments.services.reject_toxic_comment', return_value={'details': 'manual delete verified'})
    @patch('comments.youtube_service.get_youtube_service', return_value=object())
    def test_manual_delete_button_flow_still_works(self, _mock_yt, mock_reject):
        """5. Existing manual delete from dashboard still works and logs delete_requested."""
        comment = Comment.objects.create(
            comment_id='manual-del-1', video_id='mAnUaL00001', author='User1',
            text='Pending review comment', published_at=timezone.now(),
            classification='review', moderation_status='pending',
        )
        response = self.client.post(reverse('delete_comment', args=[comment.comment_id]), {'reason': 'Staff manual delete'})
        self.assertEqual(response.status_code, 302)

        comment.refresh_from_db()
        self.assertEqual(comment.moderation_status, 'deleted')
        mock_reject.assert_called_once_with(_mock_yt.return_value, 'manual-del-1')

        action = ModerationAction.objects.get(comment=comment, action='delete_requested')
        self.assertTrue(action.success)
        self.assertEqual(action.user, self.staff)
        self.assertIn('Staff manual delete', action.reason)


class TrainingTests(TestCase):
    def test_one_class_feedback_does_not_promote_artifacts(self):
        with TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / 'toxicity_classifier.joblib'
            target.write_text('existing', encoding='utf-8')
            with self.assertRaises(TrainingError):
                train_and_promote([
                    {'comment_id': '1', 'context': 'same', 'toxicity_category': 'Neutral'},
                    {'comment_id': '2', 'context': 'also same', 'toxicity_category': 'Neutral'},
                ], temp_dir)
            self.assertEqual(target.read_text(encoding='utf-8'), 'existing')


class FinalMockedEndToEndWorkflowTests(TestCase):
    """One isolated, no-network verification of the complete staff workflow."""

    original_video_id = 'oRiGiNaL001'
    new_video_id = 'nEwViDeO_42'

    def setUp(self):
        self.staff = get_user_model().objects.create_user('flow-staff', password='safe-pass', is_staff=True)
        self.member = get_user_model().objects.create_user('flow-member', password='safe-pass')
        ChannelVideo.objects.create(video_id=self.original_video_id, name='Original video')
        Comment.objects.create(
            comment_id='original-comment', video_id=self.original_video_id, author='Original author',
            text='Original comment', published_at=timezone.now(), classification='neutral', moderation_status='kept',
        )
        self.client = Client(enforce_csrf_checks=True)

    def csrf_token(self):
        return self.client.cookies['csrftoken'].value

    def post_as_staff(self, url, data):
        return self.client.post(url, data, HTTP_X_CSRFTOKEN=self.csrf_token())

    @patch('comments.moderation.get_retrained_model', return_value=None)
    def test_complete_staff_flow_with_paginated_mocked_youtube(self, _retrained_model):
        # 1. Real login form plus CSRF, never force-login.
        self.assertEqual(self.client.get(reverse('login')).status_code, 200)
        login = self.client.post(reverse('login'), {
            'username': 'flow-staff', 'password': 'safe-pass', 'csrfmiddlewaretoken': self.csrf_token(),
        })
        self.assertEqual(login.status_code, 302)

        # 2. Add a different valid video ID, not the original database video.
        added = self.post_as_staff(reverse('add_video'), {'video_id': self.new_video_id, 'name': 'New video'})
        self.assertEqual(added.status_code, 200)
        self.assertTrue(ChannelVideo.objects.filter(video_id=self.new_video_id).exists())

        # 3-7. Fetch every mocked page, preserve association, and leave risky content for review.
        youtube = FakeYouTube([
            {'items': [comment_item('new-neutral'), comment_item('new-review')], 'nextPageToken': 'page-2'},
            {'items': [comment_item('new-toxic')]},
        ])
        classifications = [
            {'moderation_status': 'neutral', 'toxicity_category': 'Neutral', 'decision_reason': 'below threshold'},
            {'moderation_status': 'review', 'toxicity_category': 'Review', 'decision_reason': 'borderline'},
            {'moderation_status': 'toxic', 'toxicity_category': 'Abusive / Insult', 'decision_reason': 'above threshold'},
        ]
        with patch('comments.services.hybrid_classify', return_value=classifications), \
             patch('comments.views._fetch_one_video', side_effect=lambda video_id, *args, **kwargs: sync_video_comments(
                 youtube, video_id, apply_youtube_moderation=False
             )):
            fetched = self.post_as_staff(reverse('fetch_comments'), {'video_id': self.new_video_id})
        self.assertEqual(fetched.status_code, 302)
        self.assertEqual(len(youtube.threads.calls), 2)
        self.assertEqual(youtube.threads.calls[1]['pageToken'], 'page-2')
        self.assertEqual(Comment.objects.filter(video_id=self.new_video_id).count(), 3)
        self.assertEqual(Comment.objects.filter(video_id=self.original_video_id).count(), 1)
        self.assertEqual(Comment.objects.get(comment_id='new-neutral').moderation_status, 'kept')
        self.assertEqual(Comment.objects.get(comment_id='new-review').moderation_status, 'pending')
        self.assertEqual(Comment.objects.get(comment_id='new-toxic').moderation_status, 'pending')

        from comments.moderation import hybrid_classify
        threshold_results = hybrid_classify(
            ['x'] * 5, bert_scores=[0.25, 0.2999, 0.30, 0.45, 0.90],
            domain_scores=[0.2, 0.3, 0.9, 0.2, 0.9],
        )
        self.assertEqual([result['moderation_status'] for result in threshold_results],
                         ['neutral', 'neutral', 'review', 'review', 'toxic'])

        # 8. Anonymous/non-staff/GET requests cannot delete; staff needs a CSRF-protected POST.
        anonymous = Client()
        self.assertEqual(anonymous.post(reverse('delete_comment', args=['new-toxic'])).status_code, 302)
        member = Client()
        member.force_login(self.member)
        self.assertEqual(member.post(reverse('delete_comment', args=['new-toxic'])).status_code, 403)
        self.assertEqual(self.client.get(reverse('delete_comment', args=['new-toxic'])).status_code, 405)
        missing_csrf = Client(enforce_csrf_checks=True)
        missing_csrf.force_login(self.staff)
        self.assertEqual(missing_csrf.post(reverse('delete_comment', args=['new-toxic'])).status_code, 403)

        # 9-10. Verified deletion creates success/audit/feedback; failure creates failure audit and no feedback.
        deletion_payload = {
            'comment_id': 'new-toxic', 'language_type': 'English', 'toxic_word': 'abuse',
            'toxicity_category': 'Abusive / Insult',
        }
        with patch('comments.youtube_service.get_youtube_service', return_value=object()), \
             patch('comments.services.reject_toxic_comment', return_value={'details': 'mock verified'}):
            deleted = self.post_as_staff(reverse('reclassify_and_delete'), deletion_payload)
        self.assertEqual(deleted.status_code, 200)
        toxic = Comment.objects.get(comment_id='new-toxic')
        self.assertEqual(toxic.moderation_status, 'deleted')
        self.assertTrue(TrainingFeedback.objects.filter(comment=toxic, labelled_by=self.staff).exists())
        success_action = ModerationAction.objects.get(comment=toxic, action='delete_requested')
        self.assertTrue(success_action.success)
        self.assertEqual(success_action.video_id, self.new_video_id)

        failed_payload = {
            'comment_id': 'new-review', 'language_type': 'English', 'toxic_word': 'abuse',
            'toxicity_category': 'Abusive / Insult',
        }
        with patch('comments.youtube_service.get_youtube_service', return_value=object()), \
             patch('comments.services.reject_toxic_comment', side_effect=RuntimeError('mock verification failure')):
            failed = self.post_as_staff(reverse('reclassify_and_delete'), failed_payload)
        self.assertEqual(failed.status_code, 502)
        review = Comment.objects.get(comment_id='new-review')
        self.assertEqual(review.moderation_status, 'failed')
        self.assertFalse(TrainingFeedback.objects.filter(comment=review).exists())
        self.assertFalse(ModerationAction.objects.get(comment=review, action='delete_requested').success)

        # 11. Authenticated staff can render all final pages.
        for url in (
            reverse('dashboard'), reverse('dashboard_video', args=[self.new_video_id]),
            reverse('log_analytics') + f'?video_id={self.new_video_id}', reverse('model_performance'),
        ):
            self.assertEqual(self.client.get(url).status_code, 200)

        # 12. The original and future video records remain independent.
        self.assertEqual(Comment.objects.filter(video_id=self.original_video_id).count(), 1)
        self.assertEqual(Comment.objects.filter(video_id=self.new_video_id).count(), 3)

class TrainingPromotionTests(TestCase):
    def test_valid_feedback_uses_held_out_evaluation_and_promotes(self):
        records = [
            {'comment_id': '1', 'context': 'nice video', 'toxicity_category': 'Neutral'},
            {'comment_id': '2', 'context': 'great work', 'toxicity_category': 'Neutral'},
            {'comment_id': '3', 'context': 'bad insult', 'toxicity_category': 'Abusive / Insult'},
            {'comment_id': '4', 'context': 'very bad insult', 'toxicity_category': 'Abusive / Insult'},
        ]
        with TemporaryDirectory() as temp_dir:
            metrics = train_and_promote(records, temp_dir)
            self.assertEqual(metrics['evaluation_method'], 'stratified held-out test set (random_state=42)')
            self.assertIsNotNone(metrics['accuracy'])
            self.assertTrue((Path(temp_dir) / 'toxicity_classifier.joblib').exists())
            self.assertTrue((Path(temp_dir) / 'performance_metrics.json').exists())

    def test_training_exception_does_not_replace_existing_artifact(self):
        records = [
            {'comment_id': '1', 'context': 'nice video', 'toxicity_category': 'Neutral'},
            {'comment_id': '2', 'context': 'great work', 'toxicity_category': 'Neutral'},
            {'comment_id': '3', 'context': 'bad insult', 'toxicity_category': 'Abusive / Insult'},
            {'comment_id': '4', 'context': 'very bad insult', 'toxicity_category': 'Abusive / Insult'},
        ]
        with TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / 'toxicity_classifier.joblib'
            target.write_text('existing', encoding='utf-8')
            with patch('toxicity_models.retrain_model.LogisticRegression.fit', side_effect=RuntimeError('fit failed')):
                with self.assertRaises(RuntimeError):
                    train_and_promote(records, temp_dir)
            self.assertEqual(target.read_text(encoding='utf-8'), 'existing')

    def test_backup_failure_aborts_promotion_and_preserves_production(self):
        records = [
            {'comment_id': '1', 'context': 'nice video', 'toxicity_category': 'Neutral'},
            {'comment_id': '2', 'context': 'great work', 'toxicity_category': 'Neutral'},
            {'comment_id': '3', 'context': 'bad insult', 'toxicity_category': 'Abusive / Insult'},
            {'comment_id': '4', 'context': 'very bad insult', 'toxicity_category': 'Abusive / Insult'},
        ]
        with TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / 'toxicity_classifier.joblib'
            target.write_text('existing', encoding='utf-8')
            with patch('shutil.copy2', side_effect=OSError('Permission denied for backup')):
                with self.assertRaises(TrainingError) as ctx:
                    train_and_promote(records, temp_dir)
            self.assertIn("failed to create safety backup", str(ctx.exception))
            self.assertTrue(target.exists())
            self.assertEqual(target.read_text(encoding='utf-8'), 'existing')

    def test_staff_retrain_view_executes_and_redirects_with_message(self):
        user = get_user_model().objects.create_superuser(username='staffadmin', password='password123')
        self.client.force_login(user)
        with patch('comments.views.call_command') as mock_call:
            response = self.client.post(reverse('retrain_model'), follow=True)
            mock_call.assert_called_once_with('retrain_model')
            self.assertEqual(response.status_code, 200)
            self.assertContains(response, 'Retraining completed. Review the model performance page for validation details.')
            self.assertTemplateUsed(response, 'comments/model_performance.html')

    def test_insufficient_data_evaluation_promotes_model_and_records_insufficient_classes(self):
        records = [
            {'comment_id': '1', 'context': 'nice video', 'toxicity_category': 'Neutral'},
            {'comment_id': '2', 'context': 'great work', 'toxicity_category': 'Neutral'},
            {'comment_id': '3', 'context': 'bad insult', 'toxicity_category': 'Abusive / Insult'},
            {'comment_id': '4', 'context': 'very bad insult', 'toxicity_category': 'Abusive / Insult'},
            {'comment_id': '5', 'context': 'rare other category', 'toxicity_category': 'Other'},
        ]
        with TemporaryDirectory() as temp_dir:
            metrics = train_and_promote(records, temp_dir)
            self.assertIsNone(metrics['accuracy'])
            self.assertIsNone(metrics['precision'])
            self.assertIsNone(metrics['recall'])
            self.assertIsNone(metrics['f1'])
            self.assertIsNone(metrics['confusion_matrix'])
            self.assertEqual(metrics['insufficient_classes'], {'Other': 1})
            self.assertIn('Other (1 sample)', metrics['evaluation_reason'])
            self.assertTrue(bool(metrics['top_features']))
            self.assertTrue((Path(temp_dir) / 'toxicity_classifier.joblib').exists())
            self.assertTrue((Path(temp_dir) / 'performance_metrics.json').exists())

    def test_sufficient_data_evaluation_calculates_all_metrics(self):
        records = [
            {'comment_id': '1', 'context': 'nice video', 'toxicity_category': 'Neutral'},
            {'comment_id': '2', 'context': 'great work', 'toxicity_category': 'Neutral'},
            {'comment_id': '3', 'context': 'lovely tutorial', 'toxicity_category': 'Neutral'},
            {'comment_id': '4', 'context': 'bad insult', 'toxicity_category': 'Abusive / Insult'},
            {'comment_id': '5', 'context': 'very bad insult', 'toxicity_category': 'Abusive / Insult'},
            {'comment_id': '6', 'context': 'terrible abuse', 'toxicity_category': 'Abusive / Insult'},
            {'comment_id': '7', 'context': 'hate speech target', 'toxicity_category': 'Hate Speech'},
            {'comment_id': '8', 'context': 'pure hate word', 'toxicity_category': 'Hate Speech'},
            {'comment_id': '9', 'context': 'vicious hate attack', 'toxicity_category': 'Hate Speech'},
        ]
        with TemporaryDirectory() as temp_dir:
            metrics = train_and_promote(records, temp_dir)
            self.assertEqual(metrics['evaluation_method'], 'stratified held-out test set (random_state=42)')
            self.assertIsNotNone(metrics['accuracy'])
            self.assertIsNotNone(metrics['precision'])
            self.assertIsNotNone(metrics['recall'])
            self.assertIsNotNone(metrics['f1'])
            self.assertIsInstance(metrics['confusion_matrix'], list)
            self.assertEqual(len(metrics['confusion_matrix']), 3)
            self.assertEqual(metrics['insufficient_classes'], {})
            self.assertTrue(bool(metrics['top_features']))
            self.assertIsNotNone(metrics['cv_accuracy'])
            self.assertIn('cross-validation', metrics['cv_method'])

    def test_model_performance_view_renders_insufficient_alert(self):
        user = get_user_model().objects.create_user('member_perf', password='password123')
        self.client.force_login(user)
        insufficient_metrics = {
            'dataset_size': 40,
            'class_distribution': {'Neutral': 13, 'Other': 1},
            'evaluation_method': 'not available: insufficient samples per class for stratified evaluation',
            'evaluation_reason': 'Stratified evaluation requires at least 2 samples in every category. Category with insufficient samples: Other (1 sample).',
            'insufficient_classes': {'Other': 1},
            'accuracy': None, 'precision': None, 'recall': None, 'f1': None,
            'confusion_matrix': None, 'roc_auc': None, 'cv_accuracy': None, 'cv_method': None,
            'top_features': {'Neutral': ['nice', 'great']},
        }
        with patch('comments.views.Path.exists', return_value=True), \
             patch('comments.views.Path.read_text', return_value=json.dumps(insufficient_metrics)):
            response = self.client.get(reverse('model_performance'))
            self.assertEqual(response.status_code, 200)
            self.assertContains(response, 'Evaluation Metrics Unavailable')
            self.assertContains(response, 'Other: 1 sample')
            self.assertContains(response, 'Evaluation data unavailable')

    def test_model_performance_view_renders_sufficient_metrics(self):
        user = get_user_model().objects.create_user('member_perf2', password='password123')
        self.client.force_login(user)
        sufficient_metrics = {
            'dataset_size': 50,
            'class_distribution': {'Abusive / Insult': 25, 'Neutral': 25},
            'evaluation_method': 'stratified held-out test set (random_state=42)',
            'evaluation_reason': None,
            'insufficient_classes': {},
            'train_size': 40, 'test_size': 10,
            'accuracy': 0.85, 'precision': 0.86, 'recall': 0.85, 'f1': 0.855,
            'confusion_matrix': [[4, 1], [1, 4]],
            'roc_auc': 0.90, 'cv_accuracy': 0.83, 'cv_method': '5-fold stratified cross-validation',
            'top_features': {'Neutral': ['nice', 'great'], 'Abusive / Insult': ['idiot', 'stupid']},
        }
        with patch('comments.views.Path.exists', return_value=True), \
             patch('comments.views.Path.read_text', return_value=json.dumps(sufficient_metrics)):
            response = self.client.get(reverse('model_performance'))
            self.assertEqual(response.status_code, 200)
            self.assertContains(response, '0.850')
            self.assertContains(response, '0.860')
            self.assertContains(response, '0.830')
            self.assertContains(response, '5-fold stratified cross-validation')
            self.assertContains(response, 'Model evaluated via stratified held-out test set')

    def test_staff_retrain_view_displays_error_message_on_failure(self):
        user = get_user_model().objects.create_superuser(username='staffadmin2', password='password123')
        self.client.force_login(user)
        with patch('comments.views.call_command', side_effect=RuntimeError('simulated training failure')):
            response = self.client.post(reverse('retrain_model'), follow=True)
            self.assertEqual(response.status_code, 200)
            self.assertContains(response, 'Retraining did not complete: simulated training failure')
            self.assertTemplateUsed(response, 'comments/model_performance.html')

    def test_staged_classifier_corruption_aborts_promotion(self):
        with TemporaryDirectory() as temp_dir:
            staging_dir = Path(temp_dir) / "staging"
            staging_dir.mkdir()
            (staging_dir / "toxicity_classifier.joblib").write_text("corrupt data", encoding="utf-8")
            (staging_dir / "tfidf_vectorizer.joblib").write_text("data", encoding="utf-8")
            (staging_dir / "label_encoder.joblib").write_text("data", encoding="utf-8")
            (staging_dir / "performance_metrics.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(TrainingError) as ctx:
                validate_staged_artifacts(staging_dir)
            self.assertIn("unable to load classifier", str(ctx.exception))

    def test_staged_vectorizer_corruption_aborts_promotion(self):
        import joblib
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression()
        clf.coef_ = [[0.1, 0.2]]
        clf.classes_ = ["A", "B"]
        with TemporaryDirectory() as temp_dir:
            staging_dir = Path(temp_dir) / "staging"
            staging_dir.mkdir()
            joblib.dump(clf, staging_dir / "toxicity_classifier.joblib")
            (staging_dir / "tfidf_vectorizer.joblib").write_text("corrupt vectorizer", encoding="utf-8")
            (staging_dir / "label_encoder.joblib").write_text("data", encoding="utf-8")
            (staging_dir / "performance_metrics.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(TrainingError) as ctx:
                validate_staged_artifacts(staging_dir)
            self.assertIn("unable to load vectorizer", str(ctx.exception))

    def test_staged_label_encoder_corruption_aborts_promotion(self):
        import joblib
        from sklearn.linear_model import LogisticRegression
        from sklearn.feature_extraction.text import TfidfVectorizer
        clf = LogisticRegression()
        clf.coef_ = [[0.1, 0.2]]
        clf.classes_ = ["A", "B"]
        vec = TfidfVectorizer()
        vec.vocabulary_ = {"word1": 0, "word2": 1}
        with TemporaryDirectory() as temp_dir:
            staging_dir = Path(temp_dir) / "staging"
            staging_dir.mkdir()
            joblib.dump(clf, staging_dir / "toxicity_classifier.joblib")
            joblib.dump(vec, staging_dir / "tfidf_vectorizer.joblib")
            (staging_dir / "label_encoder.joblib").write_text("corrupt encoder", encoding="utf-8")
            (staging_dir / "performance_metrics.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(TrainingError) as ctx:
                validate_staged_artifacts(staging_dir)
            self.assertIn("unable to load label encoder", str(ctx.exception))

    def test_dimension_mismatch_in_staging_aborts_promotion(self):
        import joblib
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import LabelEncoder
        clf = LogisticRegression()
        clf.coef_ = np.array([[0.1, 0.2, 0.3]])  # 3 features
        clf.classes_ = np.array(["A", "B"])
        vec = TfidfVectorizer()
        vec.vocabulary_ = {"word1": 0, "word2": 1}  # 2 features
        le = LabelEncoder()
        le.classes_ = np.array(["A", "B"])
        with TemporaryDirectory() as temp_dir:
            staging_dir = Path(temp_dir) / "staging"
            staging_dir.mkdir()
            joblib.dump(clf, staging_dir / "toxicity_classifier.joblib")
            joblib.dump(vec, staging_dir / "tfidf_vectorizer.joblib")
            joblib.dump(le, staging_dir / "label_encoder.joblib")
            (staging_dir / "performance_metrics.json").write_text(json.dumps({
                "dataset_size": 10,
                "class_distribution": {"A": 5, "B": 5},
                "scikit_learn_version": "1.0",
            }), encoding="utf-8")
            with self.assertRaises(TrainingError) as ctx:
                validate_staged_artifacts(staging_dir)
            self.assertIn("dimension mismatch", str(ctx.exception))

    def test_invalid_performance_metrics_json_aborts_promotion(self):
        import joblib
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import LabelEncoder
        clf = LogisticRegression()
        clf.coef_ = np.array([[0.1, 0.2]])
        clf.classes_ = np.array(["A", "B"])
        vec = TfidfVectorizer()
        vec.vocabulary_ = {"word1": 0, "word2": 1}
        le = LabelEncoder()
        le.classes_ = np.array(["A", "B"])
        with TemporaryDirectory() as temp_dir:
            staging_dir = Path(temp_dir) / "staging"
            staging_dir.mkdir()
            joblib.dump(clf, staging_dir / "toxicity_classifier.joblib")
            joblib.dump(vec, staging_dir / "tfidf_vectorizer.joblib")
            joblib.dump(le, staging_dir / "label_encoder.joblib")
            # Invalid JSON syntax
            (staging_dir / "performance_metrics.json").write_text("{broken json", encoding="utf-8")
            with self.assertRaises(TrainingError) as ctx:
                validate_staged_artifacts(staging_dir)
            self.assertIn("invalid performance_metrics.json", str(ctx.exception))

            # Missing required key
            (staging_dir / "performance_metrics.json").write_text(json.dumps({
                "dataset_size": 10,
            }), encoding="utf-8")
            with self.assertRaises(TrainingError) as ctx:
                validate_staged_artifacts(staging_dir)
            self.assertIn("missing required keys", str(ctx.exception))

    def test_promotion_failure_triggers_rollback(self):
        import os
        records = [
            {'comment_id': '1', 'context': 'nice video', 'toxicity_category': 'Neutral'},
            {'comment_id': '2', 'context': 'great work', 'toxicity_category': 'Neutral'},
            {'comment_id': '3', 'context': 'bad insult', 'toxicity_category': 'Abusive / Insult'},
            {'comment_id': '4', 'context': 'very bad insult', 'toxicity_category': 'Abusive / Insult'},
        ]
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            # Create original production files
            (temp_path / "toxicity_classifier.joblib").write_text("original_clf", encoding="utf-8")
            (temp_path / "tfidf_vectorizer.joblib").write_text("original_vec", encoding="utf-8")
            (temp_path / "label_encoder.joblib").write_text("original_le", encoding="utf-8")
            (temp_path / "performance_metrics.json").write_text("original_metrics", encoding="utf-8")

            real_replace = os.replace
            replace_calls = []

            def flaky_replace(src, dst):
                replace_calls.append(dst)
                # Fail on the second file
                if len(replace_calls) == 2:
                    raise OSError("Simulated replacement failure")
                return real_replace(src, dst)

            with patch("os.replace", side_effect=flaky_replace):
                with self.assertRaises(TrainingError) as ctx:
                    train_and_promote(records, temp_dir)
            self.assertIn("rolled back", str(ctx.exception))

            # Confirm all original files were restored
            self.assertEqual((temp_path / "toxicity_classifier.joblib").read_text(encoding="utf-8"), "original_clf")
            self.assertEqual((temp_path / "tfidf_vectorizer.joblib").read_text(encoding="utf-8"), "original_vec")
            self.assertEqual((temp_path / "label_encoder.joblib").read_text(encoding="utf-8"), "original_le")
            self.assertEqual((temp_path / "performance_metrics.json").read_text(encoding="utf-8"), "original_metrics")

    def test_runtime_loader_rejects_corrupted_or_incomplete_bundle(self):
        # Missing file causes get_retrained_model to return None
        with patch("pathlib.Path.is_file", return_value=False):
            self.assertIsNone(get_retrained_model())

    def test_non_staff_user_cannot_trigger_retrain(self):
        creator = get_user_model().objects.create_user(username='normal_creator', password='password123')
        self.client.force_login(creator)
        with patch('comments.views.call_command') as mock_call:
            response = self.client.post(reverse('retrain_model'))
            mock_call.assert_not_called()
            # staff_required raises PermissionDenied (HTTP 403) for non-staff authenticated users
            self.assertEqual(response.status_code, 403)

    def test_unauthenticated_user_cannot_trigger_retrain(self):
        with patch('comments.views.call_command') as mock_call:
            response = self.client.post(reverse('retrain_model'))
            mock_call.assert_not_called()
            # Unauthenticated users are redirected to login
            self.assertEqual(response.status_code, 302)

    def test_get_method_rejected_for_retrain(self):
        staff = get_user_model().objects.create_superuser(username='staff_get', password='password123')
        self.client.force_login(staff)
        with patch('comments.views.call_command') as mock_call:
            response = self.client.get(reverse('retrain_model'))
            mock_call.assert_not_called()
            self.assertEqual(response.status_code, 405)

    def test_model_performance_renders_retrain_button_for_staff(self):
        staff = get_user_model().objects.create_superuser(username='staff_ui', password='password123')
        self.client.force_login(staff)
        response = self.client.get(reverse('model_performance'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'id="btnRetrainModel"')
        self.assertContains(response, 'Retrain category model')

        non_staff = get_user_model().objects.create_user(username='non_staff_ui', password='password123')
        self.client.force_login(non_staff)
        response = self.client.get(reverse('model_performance'))
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, 'id="btnRetrainModel"')

        # Verified creator with connected channel gets the retrain button
        creator_user = get_user_model().objects.create_user(username='verified_creator_ui', password='password123')
        YouTubeChannel.objects.create(
            user=creator_user,
            channel_id='UC_VERIFIED_123',
            title='Verified Creator',
            is_verified=True,
        )
        self.client.force_login(creator_user)
        response = self.client.get(reverse('model_performance'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'id="btnRetrainModel"')

    def test_verified_creator_can_trigger_retrain(self):
        creator = get_user_model().objects.create_user(username='verified_creator_action', password='password123')
        YouTubeChannel.objects.create(
            user=creator,
            channel_id='UC_VERIFIED_456',
            title='Verified Creator Action',
            is_verified=True,
        )
        self.client.force_login(creator)
        with patch('comments.views.call_command') as mock_call:
            response = self.client.post(reverse('retrain_model'), follow=True)
            mock_call.assert_called_once_with('retrain_model')
            self.assertContains(response, 'Retraining completed. Review the model performance page for validation details.')


class OAuthAndCreatorRegistrationTests(TestCase):
    def setUp(self):
        self.client = Client()
        self.creator = get_user_model().objects.create_user(
            username='test_creator',
            email='creator@test.com',
            password='secure_password_123',
        )

    def test_creator_registration_view(self):
        response = self.client.post(reverse('register'), {
            'username': 'new_creator',
            'email': 'new_creator@test.com',
            'password1': 'StrongPassword!123',
            'password2': 'StrongPassword!123',
        }, follow=True)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(get_user_model().objects.filter(username='new_creator').exists())
        self.assertTrue(response.wsgi_request.user.is_authenticated)
        self.assertEqual(response.wsgi_request.user.username, 'new_creator')

    def test_creator_registration_duplicate_email(self):
        response = self.client.post(reverse('register'), {
            'username': 'another_creator',
            'email': 'creator@test.com',  # duplicate email
            'password1': 'StrongPassword!123',
            'password2': 'StrongPassword!123',
        })
        self.assertEqual(response.status_code, 200)
        self.assertFalse(get_user_model().objects.filter(username='another_creator').exists())

    def test_oauth_connect_unauthenticated_redirects_to_login(self):
        response = self.client.get(reverse('oauth_connect'))
        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse('login'), response.url)

    def test_oauth_connect_authenticated_renders_page(self):
        self.client.force_login(self.creator)
        response = self.client.get(reverse('oauth_connect'))
        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, 'comments/connect_channel.html')

    @patch('comments.views.create_oauth_flow')
    def test_oauth_initiate_redirects_to_google_and_saves_pkce_verifier(self, mock_flow_factory):
        self.client.force_login(self.creator)
        class MockFlow:
            code_verifier = 'test_pkce_verifier_abc123'
            def authorization_url(self, **kwargs):
                return 'https://accounts.google.com/o/oauth2/auth?test=1', 'mock_state_12345'
        mock_flow_factory.return_value = MockFlow()

        response = self.client.get(reverse('oauth_initiate'))
        self.assertEqual(response.status_code, 302)
        self.assertTrue(response.url.startswith('https://accounts.google.com/o/oauth2/auth'))
        self.assertEqual(self.client.session.get('oauth_state'), 'mock_state_12345')
        # Verify PKCE code_verifier is persisted in the session
        self.assertEqual(self.client.session.get('oauth_code_verifier'), 'test_pkce_verifier_abc123')

    def test_oauth_callback_state_mismatch_fails_securely(self):
        self.client.force_login(self.creator)
        session = self.client.session
        session['oauth_state'] = 'correct_state'
        session['oauth_code_verifier'] = 'verifier_xyz'
        session.save()

        response = self.client.get(reverse('oauth_callback') + '?state=wrong_state&code=test_code', follow=True)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Invalid OAuth state')
        self.assertFalse(YouTubeChannel.objects.filter(user=self.creator).exists())

    def test_oauth_callback_missing_code_verifier_fails_safely(self):
        """If the PKCE code_verifier is missing from the session the callback must reject."""
        self.client.force_login(self.creator)
        session = self.client.session
        session['oauth_state'] = 'valid_state'
        # Deliberately NOT setting oauth_code_verifier
        session.save()

        response = self.client.get(reverse('oauth_callback') + '?state=valid_state&code=auth_code', follow=True)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'PKCE verifier is missing')
        self.assertFalse(YouTubeChannel.objects.filter(user=self.creator).exists())

    def test_oauth_callback_user_cancelled(self):
        self.client.force_login(self.creator)
        response = self.client.get(reverse('oauth_callback') + '?error=access_denied', follow=True)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'cancelled or denied')

    @patch('comments.views.extract_channel_details')
    @patch('comments.views.create_oauth_flow')
    @patch('googleapiclient.discovery.build')
    def test_oauth_callback_success_stores_tokens_and_verifies_channel(
        self, mock_build, mock_flow_factory, mock_extract
    ):
        self.client.force_login(self.creator)
        session = self.client.session
        session['oauth_state'] = 'valid_state_123'
        session['oauth_code_verifier'] = 'pkce_verifier_for_success_test'
        session.save()

        class MockCredentials:
            token = 'access_token_abc'
            refresh_token = 'refresh_token_xyz'
            token_uri = 'https://oauth2.googleapis.com/token'
            client_id = 'client_123'
            client_secret = 'secret_456'
            scopes = ['https://www.googleapis.com/auth/youtube.force-ssl']
            expiry = None

        class MockFlow:
            credentials = MockCredentials()
            code_verifier = None  # will be set by the view
            def fetch_token(self, code):
                return None

        mock_flow_factory.return_value = MockFlow()
        mock_extract.return_value = {
            'channel_id': 'UC_PRANAV_VERIFIED_999',
            'title': 'Pranav Tech Hub',
            'custom_url': '@pranavtech',
            'thumbnail_url': 'https://example.com/pranav.jpg',
        }

        response = self.client.get(reverse('oauth_callback') + '?state=valid_state_123&code=google_auth_code', follow=True)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Successfully verified and linked YouTube channel')

        channel = YouTubeChannel.objects.get(user=self.creator)
        self.assertEqual(channel.channel_id, 'UC_PRANAV_VERIFIED_999')
        self.assertEqual(channel.title, 'Pranav Tech Hub')
        self.assertEqual(channel.access_token, 'access_token_abc')
        self.assertEqual(channel.refresh_token, 'refresh_token_xyz')
        self.assertTrue(channel.is_verified)

        # Verify the PKCE code_verifier was set on the flow before fetch_token
        flow_instance = mock_flow_factory.return_value
        self.assertEqual(flow_instance.code_verifier, 'pkce_verifier_for_success_test')

        # Verify session cleanup: both oauth_state and oauth_code_verifier removed
        self.assertNotIn('oauth_state', self.client.session)
        self.assertNotIn('oauth_code_verifier', self.client.session)

    @patch('comments.views.extract_channel_details')
    @patch('comments.views.create_oauth_flow')
    @patch('googleapiclient.discovery.build')
    def test_oauth_callback_reclaims_channel_from_previous_account(
        self, mock_build, mock_flow_factory, mock_extract
    ):
        other_user = get_user_model().objects.create_user('other_user', password='pass')
        claimed = YouTubeChannel.objects.create(
            user=other_user,
            channel_id='UC_ALREADY_CLAIMED_111',
            title='Claimed Channel',
            is_verified=True,
        )

        self.client.force_login(self.creator)
        session = self.client.session
        session['oauth_state'] = 'state_conflict'
        session['oauth_code_verifier'] = 'pkce_verifier_conflict'
        session.save()

        class MockCredentials:
            token = 'token'
            refresh_token = 'refresh'
            token_uri = 'https://oauth2.googleapis.com/token'
            client_id = 'id'
            client_secret = 'secret'
            scopes = ['https://www.googleapis.com/auth/youtube.force-ssl']
            expiry = None

        class MockFlow:
            credentials = MockCredentials()
            code_verifier = None
            def fetch_token(self, code):
                return None

        mock_flow_factory.return_value = MockFlow()
        mock_extract.return_value = {
            'channel_id': 'UC_ALREADY_CLAIMED_111',
            'title': 'Claimed Channel',
        }

        response = self.client.get(reverse('oauth_callback') + '?state=state_conflict&code=google_code', follow=True)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Successfully verified and linked YouTube channel')
        claimed.refresh_from_db()
        self.assertEqual(claimed.user, self.creator)
        self.assertTrue(claimed.is_verified)

    def test_oauth_disconnect_view(self):
        self.client.force_login(self.creator)
        ch = YouTubeChannel.objects.create(
            user=self.creator,
            channel_id='UC_TO_DISCONNECT',
            title='Channel To Disconnect',
            access_token='token123',
            refresh_token='refresh123',
            is_verified=True,
        )
        response = self.client.post(reverse('oauth_disconnect'), follow=True)
        self.assertEqual(response.status_code, 200)
        ch.refresh_from_db()
        self.assertFalse(ch.is_verified)
        self.assertEqual(ch.access_token, '')
        self.assertEqual(ch.refresh_token, '')
        self.assertContains(response, 'Disconnected YouTube channel')

    @patch('comments.youtube_service.Credentials.refresh')
    @patch('googleapiclient.discovery.build')
    def test_get_youtube_service_for_user_refreshes_expired_token(self, mock_build, mock_refresh):
        ch = YouTubeChannel.objects.create(
            user=self.creator,
            channel_id='UC_EXPIRING_CHAN',
            title='Expiring Channel',
            access_token='old_access_token',
            refresh_token='valid_refresh_token',
            is_verified=True,
        )
        client = get_youtube_service_for_user(self.creator)
        self.assertIsNotNone(client)
        mock_build.assert_called_once()


class CreatorIsolationAndBrandingTests(TestCase):
    """Test creator-specific data isolation and dynamic branding."""

    def setUp(self):
        User = get_user_model()
        self.creator_a = User.objects.create_user('creator_a', password='pass_a')
        self.creator_b = User.objects.create_user('creator_b', password='pass_b')

        self.channel_a = YouTubeChannel.objects.create(
            user=self.creator_a, channel_id='UC_CHANNEL_A',
            title='Alpha Channel', is_verified=True,
        )
        self.channel_b = YouTubeChannel.objects.create(
            user=self.creator_b, channel_id='UC_CHANNEL_B',
            title='Beta Channel', is_verified=True,
        )

        self.video_a = ChannelVideo.objects.create(
            channel=self.channel_a, video_id='vid_AAA_001',
            link='https://youtube.com/watch?v=vid_AAA_001', name='Video A',
        )
        self.video_b = ChannelVideo.objects.create(
            channel=self.channel_b, video_id='vid_BBB_001',
            link='https://youtube.com/watch?v=vid_BBB_001', name='Video B',
        )

        Comment.objects.create(
            video_id='vid_AAA_001', comment_id='comment_a1',
            author='AuthorA', text='Hello from A', like_count=1,
            classification='neutral', moderation_status='kept',
            published_at=timezone.now(),
        )
        Comment.objects.create(
            video_id='vid_BBB_001', comment_id='comment_b1',
            author='AuthorB', text='Hello from B', like_count=1,
            classification='neutral', moderation_status='kept',
            published_at=timezone.now(),
        )

    def test_creator_a_sees_own_channel_on_home(self):
        self.client.force_login(self.creator_a)
        response = self.client.get(reverse('home'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'vid_AAA_001')
        self.assertNotContains(response, 'vid_BBB_001')

    def test_creator_b_sees_own_channel_on_home(self):
        self.client.force_login(self.creator_b)
        response = self.client.get(reverse('home'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'vid_BBB_001')
        self.assertNotContains(response, 'vid_AAA_001')

    def test_creator_a_dashboard_shows_only_own_channel_videos(self):
        self.client.force_login(self.creator_a)
        response = self.client.get(reverse('dashboard'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Your Channel Videos')
        self.assertContains(response, 'vid_AAA_001')
        self.assertContains(response, 'Video A')
        self.assertNotContains(response, 'vid_BBB_001')
        self.assertNotContains(response, 'Video B')

    def test_creator_a_video_dashboard_shows_only_own_comments(self):
        self.client.force_login(self.creator_a)
        response = self.client.get(reverse('dashboard_video', args=['vid_AAA_001']))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'comment_a1')
        self.assertContains(response, 'Hello from A')
        self.assertNotContains(response, 'comment_b1')
        self.assertNotContains(response, 'Hello from B')

    def test_creator_a_cannot_access_creator_b_video_dashboard(self):
        self.client.force_login(self.creator_a)
        response = self.client.get(reverse('dashboard_video', args=['vid_BBB_001']), follow=True)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'You do not have access to that video')

    def test_creator_a_calling_fetch_comments_for_creator_b_video_rejected(self):
        self.client.force_login(self.creator_a)
        response = self.client.post(reverse('fetch_comments'), {'video_id': self.video_b.video_id})
        self.assertEqual(response.status_code, 403)

    @patch('comments.views._fetch_one_video')
    def test_creator_a_calling_fetch_comments_for_own_video_allowed(self, mock_fetch):
        from comments.services import SyncResult
        mock_fetch.return_value = SyncResult(created=0, updated=0, fetched=0)
        self.client.force_login(self.creator_a)
        response = self.client.post(reverse('fetch_comments'), {'video_id': self.video_a.video_id})
        self.assertEqual(response.status_code, 302)
        self.assertRedirects(response, reverse('dashboard_video', args=[self.video_a.video_id]))
        mock_fetch.assert_called_once_with(self.video_a.video_id, user=self.creator_a)

    def test_creator_a_requesting_analytics_for_creator_b_video_rejected(self):
        self.client.force_login(self.creator_a)
        response = self.client.get(reverse('log_analytics'), {'video_id': self.video_b.video_id})
        self.assertEqual(response.status_code, 403)

    def test_creator_a_analytics_contain_only_creator_a_videos(self):
        comment_a = Comment.objects.get(comment_id='comment_a1')
        comment_b = Comment.objects.get(comment_id='comment_b1')
        ModerationAction.objects.create(
            comment=comment_a, video_id=self.video_a.video_id,
            action='marked_neutral', user=self.creator_a, success=True,
            reason='Verified safe comment A', details='Clean'
        )
        ModerationAction.objects.create(
            comment=comment_b, video_id=self.video_b.video_id,
            action='classified', user=self.creator_b, success=True,
            reason='Verified toxic comment B', details='Toxic'
        )
        self.client.force_login(self.creator_a)
        response = self.client.get(reverse('log_analytics'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Verified safe comment A')
        self.assertNotContains(response, 'Verified toxic comment B')

    @patch('comments.views._fetch_one_video')
    def test_staff_can_view_analytics_and_fetch_comments(self, mock_fetch):
        from comments.services import SyncResult
        mock_fetch.return_value = SyncResult(created=0, updated=0, fetched=0)
        staff = get_user_model().objects.create_user('staff_iso', password='pass', is_staff=True)
        self.client.force_login(staff)

        # Staff can fetch comments
        res_fetch = self.client.post(reverse('fetch_comments'), {'video_id': self.video_a.video_id})
        self.assertEqual(res_fetch.status_code, 302)

        # Staff can view analytics for any video
        res_analytics = self.client.get(reverse('log_analytics'), {'video_id': self.video_a.video_id})
        self.assertEqual(res_analytics.status_code, 200)

    def test_unauthenticated_access_to_fetch_comments_and_analytics_redirects_to_login(self):
        res_fetch = self.client.post(reverse('fetch_comments'), {'video_id': self.video_a.video_id})
        self.assertEqual(res_fetch.status_code, 302)
        self.assertIn('/accounts/login/', res_fetch.url)

        res_analytics = self.client.get(reverse('log_analytics'))
        self.assertEqual(res_analytics.status_code, 302)
        self.assertIn('/accounts/login/', res_analytics.url)

    def test_dashboard_video_cards_display_publication_info(self):
        self.client.force_login(self.creator_a)
        response = self.client.get(reverse('dashboard'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Synchronized on')
        formatted_date = self.video_a.created_at.strftime('%b %d, %Y')
        self.assertContains(response, formatted_date)

    def test_dashboard_comments_display_ai_classification_and_moderation_status(self):
        Comment.objects.create(
            video_id=self.video_a.video_id, comment_id='comm_toxic_1',
            author='BadActor', text='Abusive toxic remark', like_count=0,
            classification='toxic', classification_category='Harassment / Bullying',
            classification_reason='Multilingual BERT toxicity: 0.94',
            moderation_status='deleted', published_at=timezone.now(),
        )
        Comment.objects.create(
            video_id=self.video_a.video_id, comment_id='comm_review_1',
            author='Questionable', text='Borderline review remark', like_count=2,
            classification='review', classification_category='Abusive / Insult',
            classification_reason='Borderline insult trigger',
            moderation_status='pending', published_at=timezone.now(),
        )
        self.client.force_login(self.creator_a)
        response = self.client.get(reverse('dashboard_video', args=[self.video_a.video_id]))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'AI Classification')
        self.assertContains(response, 'Borderline / Review')
        self.assertContains(response, 'Abusive / Insult')
        self.assertContains(response, 'Borderline insult trigger')
        self.assertContains(response, 'Toxic')
        self.assertContains(response, 'Harassment / Bullying')
        self.assertContains(response, 'Multilingual BERT toxicity')

    def test_dashboard_handles_unclassified_comment_gracefully(self):
        Comment.objects.create(
            video_id=self.video_a.video_id, comment_id='comm_unclass_1',
            author='Unknown', text='Unclassified remark', like_count=0,
            classification='unclassified', classification_category='',
            classification_reason='', moderation_status='pending',
            published_at=timezone.now(),
        )
        self.client.force_login(self.creator_a)
        response = self.client.get(reverse('dashboard_video', args=[self.video_a.video_id]))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Unclassified')

    def test_navbar_contains_dashboard_link_for_authenticated_creator(self):
        self.client.force_login(self.creator_a)
        response = self.client.get(reverse('home'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'href="/dashboard/"')
        self.assertContains(response, 'Dashboard')

    def test_unverified_creator_sees_connect_channel_message(self):
        User = get_user_model()
        unverified = User.objects.create_user('unverified_creator', password='pass')
        self.client.force_login(unverified)

        response = self.client.get(reverse('home'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Connect Your YouTube Channel')
        self.assertNotContains(response, 'vid_AAA_001')
        self.assertNotContains(response, 'vid_BBB_001')

        response = self.client.get(reverse('dashboard'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Connect Your YouTube Channel')
        self.assertNotContains(response, 'vid_AAA_001')
        self.assertNotContains(response, 'vid_BBB_001')

    def test_dashboard_shows_dynamic_channel_name_not_rk(self):
        self.client.force_login(self.creator_a)
        response = self.client.get(reverse('dashboard'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Alpha Channel Dashboard')
        self.assertNotContains(response, "RK's Channel")
        self.assertNotContains(response, 'AiGuardian')

    def test_home_shows_dynamic_channel_name_not_rk(self):
        self.client.force_login(self.creator_a)
        response = self.client.get(reverse('home'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Alpha Channel')
        self.assertNotContains(response, "RK's Channel")
        self.assertNotContains(response, 'AiGuardian')

    def test_base_template_brand_is_safenet_ai(self):
        self.client.force_login(self.creator_a)
        response = self.client.get(reverse('home'))
        self.assertContains(response, 'SafeNet AI')


class YouTubeVideoSyncAndChannelIsolationTests(TestCase):
    """Verifies YouTube channel uploads playlist synchronization, Shorts support, deduplication, and isolation."""

    def setUp(self):
        User = get_user_model()
        self.creator = User.objects.create_user('creator_sync', password='pass_sync')
        self.channel = YouTubeChannel.objects.create(
            user=self.creator,
            channel_id='UC_SYNC_CHANNEL_123',
            title='Sync Channel',
            refresh_token='valid_refresh_token',
            is_verified=True,
        )

    def test_sync_channel_videos_uses_uploads_playlist_and_discovers_videos_including_shorts(self):
        class MockChannelsResource:
            def list(self, **kwargs):
                class Req:
                    def execute(self):
                        return {
                            'items': [{
                                'id': 'UC_SYNC_CHANNEL_123',
                                'contentDetails': {
                                    'relatedPlaylists': {'uploads': 'UU_SYNC_CHANNEL_123'}
                                }
                            }]
                        }
                return Req()

        class MockPlaylistItemsResource:
            def list(self, **kwargs):
                class Req:
                    def execute(self):
                        return {
                            'items': [
                                {
                                    'contentDetails': {'videoId': 'vid_norm_01'},
                                    'snippet': {'title': 'Full Length Video 1', 'resourceId': {'videoId': 'vid_norm_01'}},
                                },
                                {
                                    'contentDetails': {'videoId': 'vid_short_02'},
                                    'snippet': {'title': 'Exciting YouTube Short #shorts', 'resourceId': {'videoId': 'vid_short_02'}},
                                },
                            ]
                        }
                return Req()

        class MockYouTube:
            def channels(self):
                return MockChannelsResource()
            def playlistItems(self):
                return MockPlaylistItemsResource()

        synced = sync_channel_videos(MockYouTube(), self.channel)
        self.assertEqual(len(synced), 2)
        self.assertEqual(ChannelVideo.objects.filter(channel=self.channel).count(), 2)

        norm = ChannelVideo.objects.get(video_id='vid_norm_01')
        self.assertEqual(norm.channel, self.channel)
        self.assertEqual(norm.name, 'Full Length Video 1')

        short = ChannelVideo.objects.get(video_id='vid_short_02')
        self.assertEqual(short.channel, self.channel)
        self.assertEqual(short.name, 'Exciting YouTube Short #shorts')

    def test_sync_channel_videos_pagination(self):
        class MockChannelsResource:
            def list(self, **kwargs):
                class Req:
                    def execute(self):
                        return {'items': [{'contentDetails': {'relatedPlaylists': {'uploads': 'UU_PAGE_CHAN'}}}]}
                return Req()

        class MockPlaylistItemsResource:
            def list(self, **kwargs):
                page_token = kwargs.get('pageToken')
                class Req:
                    def __init__(self, token):
                        self.token = token
                    def execute(self):
                        if not self.token:
                            return {
                                'nextPageToken': 'page2_token',
                                'items': [{'contentDetails': {'videoId': 'vid_page1'}, 'snippet': {'title': 'Page 1 Vid'}}]
                            }
                        else:
                            return {
                                'items': [{'contentDetails': {'videoId': 'vid_page2'}, 'snippet': {'title': 'Page 2 Vid'}}]
                            }
                return Req(page_token)

        class MockYouTube:
            def channels(self):
                return MockChannelsResource()
            def playlistItems(self):
                return MockPlaylistItemsResource()

        synced = sync_channel_videos(MockYouTube(), self.channel)
        self.assertEqual(len(synced), 2)
        self.assertTrue(ChannelVideo.objects.filter(video_id='vid_page1', channel=self.channel).exists())
        self.assertTrue(ChannelVideo.objects.filter(video_id='vid_page2', channel=self.channel).exists())

    def test_sync_channel_videos_rerun_does_not_duplicate_and_updates_metadata(self):
        ChannelVideo.objects.create(
            video_id='vid_repeat_01',
            name='Old Title',
            link='https://youtube.com/watch?v=vid_repeat_01',
            channel=None,
        )

        class MockChannelsResource:
            def list(self, **kwargs):
                class Req:
                    def execute(self):
                        return {'items': [{'contentDetails': {'relatedPlaylists': {'uploads': 'UU_RERUN'}}}]}
                return Req()

        class MockPlaylistItemsResource:
            def list(self, **kwargs):
                class Req:
                    def execute(self):
                        return {
                            'items': [{
                                'contentDetails': {'videoId': 'vid_repeat_01'},
                                'snippet': {'title': 'Updated Title from YouTube'},
                            }]
                        }
                return Req()

        class MockYouTube:
            def channels(self):
                return MockChannelsResource()
            def playlistItems(self):
                return MockPlaylistItemsResource()

        sync_channel_videos(MockYouTube(), self.channel)
        self.assertEqual(ChannelVideo.objects.filter(video_id='vid_repeat_01').count(), 1)
        video = ChannelVideo.objects.get(video_id='vid_repeat_01')
        self.assertEqual(video.channel, self.channel)
        self.assertEqual(video.name, 'Updated Title from YouTube')

        sync_channel_videos(MockYouTube(), self.channel)
        self.assertEqual(ChannelVideo.objects.filter(video_id='vid_repeat_01').count(), 1)

    def test_sync_channel_videos_preserves_existing_comments(self):
        Comment.objects.create(
            video_id='vid_with_comments',
            comment_id='c_preserve_1',
            author='Viewer',
            text='Existing comment',
            like_count=5,
            classification='neutral',
            moderation_status='kept',
            published_at=timezone.now(),
        )

        class MockChannelsResource:
            def list(self, **kwargs):
                class Req:
                    def execute(self):
                        return {'items': [{'contentDetails': {'relatedPlaylists': {'uploads': 'UU_PRESERVE'}}}]}
                return Req()

        class MockPlaylistItemsResource:
            def list(self, **kwargs):
                class Req:
                    def execute(self):
                        return {
                            'items': [{
                                'contentDetails': {'videoId': 'vid_with_comments'},
                                'snippet': {'title': 'Video With Comments'},
                            }]
                        }
                return Req()

        class MockYouTube:
            def channels(self):
                return MockChannelsResource()
            def playlistItems(self):
                return MockPlaylistItemsResource()

        sync_channel_videos(MockYouTube(), self.channel)
        self.assertEqual(Comment.objects.filter(video_id='vid_with_comments').count(), 1)

        self.client.force_login(self.creator)
        response = self.client.get(reverse('dashboard'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'vid_with_comments')
        self.assertContains(response, 'Video With Comments')

        vid_res = self.client.get(reverse('dashboard_video', args=['vid_with_comments']))
        self.assertEqual(vid_res.status_code, 200)
        self.assertContains(vid_res, 'c_preserve_1')
        self.assertContains(vid_res, 'Existing comment')

    def test_legacy_unverified_channel_cannot_access_dashboard_videos(self):
        User = get_user_model()
        legacy_user = User.objects.create_user('legacy_user', password='pass_legacy')
        YouTubeChannel.objects.create(
            user=legacy_user,
            channel_id='UC_LEGACY_STALE',
            title="Legacy Stale Channel",
            refresh_token='',
            is_verified=True,
        )

        self.client.force_login(legacy_user)
        response = self.client.get(reverse('dashboard'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Connect Your YouTube Channel')
        self.assertNotContains(response, 'Legacy Stale Channel Dashboard')

    def test_creator_with_no_uploads_sees_no_videos_message(self):
        self.client.force_login(self.creator)
        response = self.client.get(reverse('home'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'No videos are currently being monitored')

    def test_oauth_connect_shows_not_connected_for_legacy_or_tokenless_channel(self):
        User = get_user_model()
        stale_user = User.objects.create_user('stale_user_test', password='password123')
        YouTubeChannel.objects.create(
            user=stale_user,
            channel_id='UC_LEGACY_PRANAV',
            title="Pranav's Channel",
            refresh_token='',
            is_verified=True,
        )
        self.client.force_login(stale_user)
        response = self.client.get(reverse('oauth_connect'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Not Connected')
        self.assertContains(response, 'Connect Your YouTube Channel')
        self.assertNotContains(response, 'Connected & Verified')

    def test_oauth_callback_claims_channel_and_cleans_legacy_placeholder(self):
        User = get_user_model()
        creator_user = User.objects.create_user('new_creator_owner', password='password123')
        # Pre-existing legacy placeholder
        YouTubeChannel.objects.create(
            user=creator_user,
            channel_id='UC_LEGACY_TEMP',
            title='Old Temporary Stub',
            refresh_token='',
            is_verified=False,
        )
        # Pre-existing channel row previously on another test account
        old_test_user = User.objects.create_user('old_test_holder', password='password123')
        real_chan = YouTubeChannel.objects.create(
            user=old_test_user,
            channel_id='UC_REAL_DISCOVERED_CHANNEL',
            title='Real Creator Channel',
            refresh_token='old_token',
            is_verified=True,
        )

        session = self.client.session
        session['oauth_state'] = 'test_state_123'
        session['oauth_code_verifier'] = 'test_pkce_verifier'
        session.save()

        class MockCredentials:
            token = 'new_access_token'
            refresh_token = 'new_refresh_token'
            token_uri = 'https://oauth2.googleapis.com/token'
            client_id = 'test_client_id'
            client_secret = 'test_client_secret'
            scopes = ['https://www.googleapis.com/auth/youtube.force-ssl']
            expiry = timezone.now()

        class MockFlow:
            code_verifier = None
            credentials = MockCredentials()
            def fetch_token(self, code):
                pass

        self.client.force_login(creator_user)
        with patch('comments.views.create_oauth_flow', return_value=MockFlow()), \
             patch('comments.views.extract_channel_details', return_value={
                 'channel_id': 'UC_REAL_DISCOVERED_CHANNEL',
                 'title': 'Real Creator Channel',
                 'custom_url': '@realcreator',
                 'thumbnail_url': 'https://example.com/thumb.jpg',
             }), \
             patch('comments.views.sync_channel_videos') as mock_sync:
            response = self.client.get(reverse('oauth_callback'), {'code': 'auth_code_xyz', 'state': 'test_state_123'})

        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.url, reverse('oauth_connect'))
        real_chan.refresh_from_db()
        self.assertEqual(real_chan.user, creator_user)
        self.assertEqual(real_chan.refresh_token, 'new_refresh_token')
        self.assertTrue(real_chan.is_verified)
        self.assertFalse(YouTubeChannel.objects.filter(channel_id='UC_LEGACY_TEMP').exists())
        mock_sync.assert_called_once()

    def test_creator_isolation_for_moderation_actions(self):
        User = get_user_model()
        creator_a = User.objects.create_user('creator_a_user', password='pass')
        chan_a = YouTubeChannel.objects.create(
            user=creator_a, channel_id='UC_CREATOR_A_CHAN', title='Creator A Hub',
            refresh_token='tok_a', is_verified=True
        )
        vid_a = ChannelVideo.objects.create(video_id='vIdCreatorA1', name='Vid A', channel=chan_a)
        comment_a = Comment.objects.create(
            comment_id='comm_a_100', video_id='vIdCreatorA1', author='User A',
            text='Comment on Video A', classification='review', moderation_status='pending'
        )

        creator_b = User.objects.create_user('creator_b_user', password='pass')
        chan_b = YouTubeChannel.objects.create(
            user=creator_b, channel_id='UC_CREATOR_B_CHAN', title='Creator B Hub',
            refresh_token='tok_b', is_verified=True
        )
        vid_b = ChannelVideo.objects.create(video_id='vIdCreatorB1', name='Vid B', channel=chan_b)
        comment_b = Comment.objects.create(
            comment_id='comm_b_200', video_id='vIdCreatorB1', author='User B',
            text='Comment on Video B', classification='review', moderation_status='pending'
        )

        # Creator B attempts to moderate Creator A's comment -> 403 Forbidden
        self.client.force_login(creator_b)
        res_neutral = self.client.post(reverse('neutral_and_queue'), {
            'comment_id': comment_a.comment_id,
            'language_type': 'English',
        })
        self.assertEqual(res_neutral.status_code, 403)

        res_reclass = self.client.post(reverse('reclassify_and_delete'), {
            'comment_id': comment_a.comment_id,
            'language_type': 'English',
            'toxicity_category': 'Abusive / Insult',
            'toxic_word': 'bad',
        })
        self.assertEqual(res_reclass.status_code, 403)

        res_delete = self.client.post(reverse('delete_comment', args=[comment_a.comment_id]))
        self.assertEqual(res_delete.status_code, 403)

        # Creator A moderates Creator A's own comment -> Success
        self.client.force_login(creator_a)
        res_own_neutral = self.client.post(reverse('neutral_and_queue'), {
            'comment_id': comment_a.comment_id,
            'language_type': 'English',
        })
        self.assertEqual(res_own_neutral.status_code, 200)
        comment_a.refresh_from_db()
        self.assertEqual(comment_a.moderation_status, 'kept')

    def test_context_processor_scopes_videos_strictly_to_creator(self):
        from comments.context_processors import channel_videos
        from django.test import RequestFactory

        User = get_user_model()
        creator_1 = User.objects.create_user('cp_creator_1', password='pass')
        chan_1 = YouTubeChannel.objects.create(
            user=creator_1, channel_id='UC_CP_CHAN_1', title='CP Chan 1',
            refresh_token='tok_cp1', is_verified=True
        )
        ChannelVideo.objects.create(video_id='vIdCpTest01', name='CP Vid 1', channel=chan_1)

        creator_2 = User.objects.create_user('cp_creator_2', password='pass')
        chan_2 = YouTubeChannel.objects.create(
            user=creator_2, channel_id='UC_CP_CHAN_2', title='CP Chan 2',
            refresh_token='tok_cp2', is_verified=True
        )
        ChannelVideo.objects.create(video_id='vIdCpTest02', name='CP Vid 2', channel=chan_2)

        factory = RequestFactory()

        req1 = factory.get('/')
        req1.user = creator_1
        context1 = channel_videos(req1)
        vids1 = [v[0] for v in context1['channel_videos_info']]
        self.assertIn('vIdCpTest01', vids1)
        self.assertNotIn('vIdCpTest02', vids1)

        req2 = factory.get('/')
        req2.user = creator_2
        context2 = channel_videos(req2)
        vids2 = [v[0] for v in context2['channel_videos_info']]
        self.assertIn('vIdCpTest02', vids2)
        self.assertNotIn('vIdCpTest01', vids2)

    def test_login_flow_redirects_to_connected_channel_and_opens_dashboard(self):
        User = get_user_model()
        creator = User.objects.create_user('flow_creator_user', password='secure_password_123')
        chan = YouTubeChannel.objects.create(
            user=creator,
            channel_id='UC_FLOW_VERIFIED_CHAN',
            title='Flow Verified Channel',
            custom_url='@flowchannel',
            refresh_token='valid_refresh_token',
            is_verified=True,
        )
        ChannelVideo.objects.create(
            channel=chan,
            video_id='vIdFlowTest1',
            name='Flow Test Video 1',
            link='https://www.youtube.com/watch?v=vIdFlowTest1',
        )
        Comment.objects.create(
            comment_id='flow_comm_01',
            video_id='vIdFlowTest1',
            author='Viewer 1',
            text='Great video content',
            like_count=3,
            classification='neutral',
            moderation_status='kept',
            published_at=timezone.now(),
        )

        # 1. Login
        login_res = self.client.post(reverse('login'), {
            'username': 'flow_creator_user',
            'password': 'secure_password_123',
        })
        self.assertEqual(login_res.status_code, 302)
        self.assertEqual(login_res.url, reverse('oauth_connect'))

        # 2. Land on Connected Channel page
        connect_res = self.client.get(reverse('oauth_connect'))
        self.assertEqual(connect_res.status_code, 200)
        self.assertContains(connect_res, 'Connected & Verified')
        self.assertContains(connect_res, 'Flow Verified Channel')
        self.assertContains(connect_res, 'UC_FLOW_VERIFIED_CHAN')
        self.assertContains(connect_res, '@flowchannel')
        self.assertContains(connect_res, 'Open Channel Dashboard')
        self.assertNotContains(connect_res, 'Authorize with Google / YouTube')

        # 3. Explicitly navigate via "Open Channel Dashboard" -> Lands on Channel Videos catalog
        dash_res = self.client.get(reverse('dashboard'))
        self.assertEqual(dash_res.status_code, 200)
        self.assertContains(dash_res, 'Flow Verified Channel Dashboard')
        self.assertContains(dash_res, 'Your Channel Videos')
        self.assertContains(dash_res, 'vIdFlowTest1')
        self.assertContains(dash_res, 'Flow Test Video 1')
        self.assertContains(dash_res, 'Manage Comments')

        # 4. Open specific video view -> Shows that video's moderation and comments
        vid_res = self.client.get(reverse('dashboard_video', args=['vIdFlowTest1']))
        self.assertEqual(vid_res.status_code, 200)
        self.assertContains(vid_res, 'Flow Test Video 1')
        self.assertContains(vid_res, 'flow_comm_01')
        self.assertContains(vid_res, 'Great video content')

    def test_login_flow_for_unverified_creator_prompts_connection(self):
        User = get_user_model()
        unverified_creator = User.objects.create_user('unverified_flow_user', password='secure_password_456')

        # 1. Login
        login_res = self.client.post(reverse('login'), {
            'username': 'unverified_flow_user',
            'password': 'secure_password_456',
        })
        self.assertEqual(login_res.status_code, 302)
        self.assertEqual(login_res.url, reverse('oauth_connect'))

        # 2. Land on Connected Channel page
        connect_res = self.client.get(reverse('oauth_connect'))
        self.assertEqual(connect_res.status_code, 200)
        self.assertContains(connect_res, 'Not Connected')
        self.assertContains(connect_res, 'Connect Your YouTube Channel')
        self.assertContains(connect_res, 'Authorize with Google / YouTube')
        self.assertNotContains(connect_res, 'Connected & Verified')
        self.assertNotContains(connect_res, 'Open Channel Dashboard')

    def test_dashboard_displays_all_synchronized_videos_and_shorts_dynamically(self):
        User = get_user_model()
        creator = User.objects.create_user('multi_vid_creator', password='pass')
        chan = YouTubeChannel.objects.create(
            user=creator,
            channel_id='UC_MULTI_VID_CHAN',
            title='Dynamic Creator Studio',
            refresh_token='tok',
            is_verified=True,
        )
        # Regular video
        v1 = ChannelVideo.objects.create(
            channel=chan, video_id='regularVid01', name='Tutorial on Python',
            link='https://www.youtube.com/watch?v=regularVid01',
        )
        # Short
        v2 = ChannelVideo.objects.create(
            channel=chan, video_id='shortVid02', name='Fun Coding Tip #shorts',
            link='https://www.youtube.com/shorts/shortVid02',
        )

        Comment.objects.create(
            comment_id='c_reg_1', video_id='regularVid01', author='A', text='Awesome tutorial',
            like_count=10, classification='neutral', moderation_status='kept', published_at=timezone.now(),
        )
        Comment.objects.create(
            comment_id='c_short_1', video_id='shortVid02', author='B', text='Nice short!',
            like_count=5, classification='neutral', moderation_status='kept', published_at=timezone.now(),
        )

        self.client.force_login(creator)
        res = self.client.get(reverse('dashboard'))
        self.assertEqual(res.status_code, 200)
        self.assertContains(res, 'Dynamic Creator Studio Dashboard')
        self.assertContains(res, 'Your Channel Videos')
        self.assertContains(res, '2 Uploads Monitored')
        self.assertContains(res, 'Tutorial on Python')
        self.assertContains(res, 'Fun Coding Tip #shorts')
        self.assertContains(res, 'Short')
        self.assertContains(res, 'Video')

        # Synchronize a third, newly uploaded video to the same channel
        v3 = ChannelVideo.objects.create(
            channel=chan, video_id='newVid03', name='Brand New Live Stream',
            link='https://www.youtube.com/watch?v=newVid03',
        )
        res2 = self.client.get(reverse('dashboard'))
        self.assertEqual(res2.status_code, 200)
        self.assertContains(res2, '3 Uploads Monitored')
        self.assertContains(res2, 'Brand New Live Stream')
        self.assertContains(res2, 'newVid03')
