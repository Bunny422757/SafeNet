from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from comments.models import ChannelVideo, Comment, ModerationAction, TrainingFeedback
from comments.moderation import hybrid_classify
from comments.services import YouTubeFetchError, apply_human_deletion, sync_video_comments
from comments.tests import FakeYouTube, comment_item
from toxicity_models.benchmark.metrics import binary_metrics, policy_metrics
from toxicity_models.benchmark.prepare_data import deduplicate
from toxicity_models.transformers.bert_infer import normalize_comment


class EvaluationTests(SimpleTestCase):
    def test_metrics_include_class_errors_and_support(self):
        result = binary_metrics([0, 1, 1, 0], [0.05, 0.9, 0.4, 0.8])
        self.assertEqual(result["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(result["false_positive_rate"], 0.5)
        self.assertEqual(result["false_negative_rate"], 0.5)
        self.assertEqual(result["per_class"]["toxic"]["support"], 2)
        self.assertAlmostEqual(result["macro_f1"], 0.5)
        self.assertAlmostEqual(result["roc_auc"], 0.75)
        with self.assertRaises(ValueError):
            binary_metrics([0], [float("nan")])

    def test_policy_reports_coverage_and_unmeasured_precision(self):
        result = policy_metrics([1, 0, 1], ["review", "neutral", "toxic"], [False, False, False])
        self.assertAlmostEqual(result["review_rate"], 1 / 3)
        self.assertEqual(result["direct_accuracy"], 1.0)
        self.assertIsNone(result["automatic_accuracy"])

    def test_deduplication_preserves_holdout_and_removes_label_conflicts(self):
        rows = [
            {"text": "This is the held out benchmark sentence.", "label": 0, "split": "test"},
            {"text": "This is the held out benchmark sentence!", "label": 0, "split": "train"},
            {"text": "These lines have conflicting labels", "label": 0, "split": "train"},
            {"text": "These lines have conflicting labels", "label": 1, "split": "train"},
        ]
        kept, discarded = deduplicate(rows)
        self.assertEqual([row["split"] for row in kept], ["test"])
        self.assertEqual(discarded["conflicting_exact_labels"], 2)

    def test_automation_requires_independent_precision_and_matching_threshold(self):
        from toxicity_models.domain_head import automation_validated
        from toxicity_models.transformers.bert_infer import MODEL_REVISION

        evidence = {"checkpoint": MODEL_REVISION, "threshold": 0.97, "dataset_role": "independent_test"}
        self.assertFalse(automation_validated(None, 0.97))
        self.assertFalse(automation_validated(dict(evidence, eligible=6, correct=4), 0.97))
        self.assertFalse(automation_validated(dict(evidence, eligible=100, correct=100), 0.99))
        self.assertTrue(automation_validated(dict(evidence, eligible=100, correct=100), 0.97))

    @patch("comments.moderation.get_retrained_model", return_value=None)
    def test_preprocessing_empty_disagreement_and_telugu_review(self, _category):
        self.assertEqual(normalize_comment("  Ｆ@k   👨‍👩‍👧  "), "F@k 👨‍👩‍👧")
        results = hybrid_classify(
            ["", "హలో 👍", "A disagreement"], bert_scores=[0.1, 0.99, 0.04],
            domain_scores=[0.1, 0.99, 0.94],
        )
        self.assertEqual([row["moderation_status"] for row in results], ["review"] * 3)
        self.assertEqual(results[1]["language"], "Telugu script")
        self.assertTrue(results[2]["model_disagreement"])
        with self.assertRaises(ValueError):
            hybrid_classify([None], bert_scores=[0.1])
        with self.assertRaises(ValueError):
            hybrid_classify(["x"], bert_scores=[float("inf")])


class ModerationEvidenceTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user("advanced-staff", is_staff=True)
        self.client.force_login(self.user)
        self.video = ChannelVideo.objects.create(video_id="SCopedVid01", name="Review queue")
        self.comment = Comment.objects.create(
            video_id=self.video.video_id, comment_id="example", author="Author", text="A comment",
            classification="review", domain_score=0.81, bert_score=0.07, model_disagreement=True,
            language="Hybrid", published_at=timezone.now(),
        )

    def test_correction_retains_original_model_evidence_and_does_not_call_youtube(self):
        with patch("comments.youtube_service.get_youtube_service") as youtube:
            result = self.client.post(reverse("reclassify_and_delete"), {
                "comment_id": self.comment.pk, "language_type": "Hybrid", "toxicity_category": "Other",
                "toxic_word": "comment", "intent": "label", "context": self.comment.text,
            })
        self.assertEqual(result.status_code, 200)
        youtube.assert_not_called()
        feedback = TrainingFeedback.objects.get(comment=self.comment)
        self.assertEqual(feedback.original_prediction["domain_score"], 0.81)
        self.assertEqual(feedback.original_prediction["classification"], "review")
        self.assertEqual(feedback.toxicity_category, "Other")
        self.assertTrue(ModerationAction.objects.filter(comment=self.comment, action="marked_toxic").exists())

    def test_stale_review_is_rejected(self):
        result = self.client.post(reverse("neutral_and_queue"), {
            "comment_id": self.comment.pk, "language_type": "English", "context": "Previous text",
        })
        self.assertEqual(result.status_code, 409)
        self.assertFalse(TrainingFeedback.objects.filter(comment=self.comment).exists())

    def test_filters_apply_before_pagination(self):
        page = self.client.get(reverse("dashboard_video", args=[self.video.video_id]), {
            "language": "Hybrid", "min_score": "80", "q": "A comment",
        })
        self.assertContains(page, "A comment")
        self.assertContains(page, "Models disagree")
        excluded = self.client.get(reverse("dashboard_video", args=[self.video.video_id]), {"min_score": "90"})
        self.assertNotContains(excluded, "A comment")
        self.assertContains(excluded, "No comments match these filters")

    def test_cyclic_pagination_keeps_existing_comments_and_records_status(self):
        youtube = FakeYouTube([
            {"items": [comment_item("new")], "nextPageToken": "repeat"},
            {"items": [], "nextPageToken": "repeat"},
        ])
        with self.assertRaises(YouTubeFetchError):
            sync_video_comments(youtube, self.video.video_id)
        self.comment.refresh_from_db()
        self.video.refresh_from_db()
        self.assertEqual(self.comment.moderation_status, "pending")
        self.assertEqual(self.video.sync_status, "failed")

    @patch("comments.services.reject_toxic_comment", return_value={"details": "verified"})
    def test_verified_removal_is_idempotent(self, remove):
        self.assertTrue(apply_human_deletion(self.comment, object(), self.user)[0])
        self.assertTrue(apply_human_deletion(self.comment, object(), self.user)[0])
        self.assertEqual(remove.call_count, 1)

    def test_invalid_video_url_does_not_create_a_record(self):
        result = self.client.post(reverse("add_video"), {"video_id": "otherVideo!", "link": "javascript:alert(1)"})
        self.assertEqual(result.status_code, 400)
        result = self.client.post(reverse("add_video"), {"video_id": "aBcDeFgHiJ1", "link": "javascript:alert(1)"})
        self.assertEqual(result.status_code, 400)
        self.assertFalse(ChannelVideo.objects.filter(video_id="aBcDeFgHiJ1").exists())


class OAuthCertificateTests(SimpleTestCase):
    @override_settings(DEBUG=False, GOOGLE_CLIENT_ID="test-client", GOOGLE_CLIENT_SECRET="test-secret")
    def test_oauth_flow_configures_tls_before_creating_token_session(self):
        from comments.youtube_service import create_oauth_flow

        with (
            patch("comments.youtube_service.configure_tls_trust") as configure,
            patch("comments.youtube_service.google_auth_oauthlib.flow.Flow.from_client_config") as factory,
            patch.dict("os.environ"),
        ):
            factory.side_effect = lambda *args, **kwargs: configure.assert_called_once()
            create_oauth_flow("https://safenet.example/oauth/callback/")
        factory.assert_called_once()
