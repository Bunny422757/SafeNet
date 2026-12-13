from django.conf import settings
from django.core.validators import RegexValidator
from django.db import models
from django.utils import timezone


VIDEO_ID_VALIDATOR = RegexValidator(
    regex=r'^[A-Za-z0-9_-]{11}$',
    message='Enter a valid 11-character YouTube video ID.',
)

CLASSIFICATION_CHOICES = [
    ('unclassified', 'Unclassified'),
    ('neutral', 'Neutral'),
    ('review', 'Borderline / Review'),
    ('toxic', 'Toxic'),
]

MODERATION_STATUS_CHOICES = [
    ('pending', 'Pending review'),
    ('kept', 'Kept'),
    ('reviewed', 'Reviewed'),
    ('deleted', 'Deleted from YouTube'),
    ('failed', 'Moderation failed'),
]

TOXICITY_CATEGORY_CHOICES = [
    ('Neutral', 'Neutral'),
    ('Abusive / Insult', 'Abusive / Insult'),
    ('Harassment / Bullying', 'Harassment / Bullying'),
    ('Hate Speech', 'Hate Speech'),
    ('Other', 'Other'),
    ('Sexual / Obscene', 'Sexual / Obscene'),
]

class Comment(models.Model):
    comment_id = models.CharField(max_length=100, primary_key=True)
    video_id = models.CharField(max_length=50)
    author = models.CharField(max_length=255)
    text = models.TextField()
    like_count = models.IntegerField(default=0)
    published_at = models.DateTimeField(default=timezone.now)
    classification = models.CharField(
        max_length=20, choices=CLASSIFICATION_CHOICES, default='unclassified'
    )
    classification_category = models.CharField(max_length=50, blank=True)
    classification_reason = models.TextField(blank=True)
    language = models.CharField(max_length=20, blank=True)
    bert_score = models.FloatField(null=True, blank=True)
    domain_score = models.FloatField(null=True, blank=True)
    model_disagreement = models.BooleanField(default=False)
    moderation_status = models.CharField(
        max_length=20,
        choices=MODERATION_STATUS_CHOICES,
        default='pending',
    )

    class Meta:
        indexes = [
            models.Index(fields=['video_id', '-published_at'], name='comment_video_published'),
            models.Index(fields=['video_id', 'moderation_status'], name='comment_video_status'),
        ]

    def __str__(self):
        return f"{self.comment_id} - {self.text[:30]}"


class YouTubeChannel(models.Model):
    """Represents a verified YouTube Channel associated with a SafeNet AI Creator."""
    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name='youtube_channel',
    )
    channel_id = models.CharField(
        max_length=64,
        unique=True,
        help_text='Unique YouTube Channel ID (e.g., UC...)',
    )
    title = models.CharField(max_length=255, blank=True)
    custom_url = models.CharField(max_length=255, blank=True)
    thumbnail_url = models.URLField(max_length=500, blank=True)
    access_token = models.TextField(blank=True)
    refresh_token = models.TextField(blank=True)
    token_uri = models.CharField(max_length=255, default='https://oauth2.googleapis.com/token')
    client_id = models.CharField(max_length=255, blank=True)
    client_secret = models.CharField(max_length=255, blank=True)
    scopes = models.TextField(default='https://www.googleapis.com/auth/youtube.force-ssl')
    token_expiry = models.DateTimeField(null=True, blank=True)
    is_verified = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.title or self.channel_id} ({self.user.username})"


class ChannelVideo(models.Model):
    """Represents a YouTube channel video to monitor."""
    channel = models.ForeignKey(
        YouTubeChannel,
        on_delete=models.CASCADE,
        related_name='videos',
        null=True,
        blank=True,
    )
    video_id = models.CharField(max_length=11, unique=True, validators=[VIDEO_ID_VALIDATOR])
    link = models.URLField(max_length=500, blank=True)
    name = models.CharField(max_length=255, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    last_sync_at = models.DateTimeField(null=True, blank=True)
    sync_status = models.CharField(max_length=24, blank=True)

    def __str__(self):
        return f"{self.name or self.video_id}"


class ModerationAction(models.Model):
    ACTION_CHOICES = [
        ('classified', 'Classified'),
        ('marked_neutral', 'Marked neutral'),
        ('marked_toxic', 'Marked toxic'),
        ('delete_requested', 'YouTube deletion requested'),
        ('auto_moderated', 'Automatically moderated'),
    ]

    comment = models.ForeignKey(Comment, on_delete=models.CASCADE, related_name='actions')
    video_id = models.CharField(max_length=50)
    action = models.CharField(max_length=30, choices=ACTION_CHOICES)
    user = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL)
    classification = models.CharField(max_length=20, choices=CLASSIFICATION_CHOICES, blank=True)
    reason = models.TextField(blank=True)
    success = models.BooleanField(null=True)
    details = models.TextField(blank=True)
    result = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']
        indexes = [models.Index(fields=['video_id', '-created_at'], name='action_video_created')]
        constraints = [
            models.UniqueConstraint(
                fields=['comment'],
                condition=models.Q(action__in=['delete_requested', 'auto_moderated'], success__isnull=True),
                name='one_inflight_youtube_removal',
            ),
        ]


class TrainingFeedback(models.Model):
    """One human-verified training label per YouTube comment."""

    comment = models.OneToOneField(Comment, on_delete=models.CASCADE, related_name='training_feedback')
    video_id = models.CharField(max_length=50)
    language_type = models.CharField(max_length=20)
    toxic_word = models.CharField(max_length=255, blank=True)
    context = models.TextField()
    toxicity_category = models.CharField(max_length=50, choices=TOXICITY_CATEGORY_CHOICES)
    labelled_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.PROTECT)
    original_prediction = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']
