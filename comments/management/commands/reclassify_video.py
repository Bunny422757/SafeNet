from django.core.management.base import BaseCommand, CommandError

from comments.models import Comment
from comments.services import HUMAN_DECISION, classify_comments


class Command(BaseCommand):
    help = 'Reclassify stored comments. This command does not touch YouTube unless --apply-youtube is supplied.'

    def add_arguments(self, parser):
        parser.add_argument('video_id')
        parser.add_argument('--apply-youtube', action='store_true')

    def handle(self, *args, **options):
        comments = (
            Comment.objects.filter(video_id=options['video_id'])
            .exclude(moderation_status='deleted')
            .exclude(classification_reason__startswith=HUMAN_DECISION)
            .order_by('comment_id')
        )
        if not comments.exists():
            self.stdout.write(self.style.WARNING('No comments eligible for reclassification.'))
            return
        youtube = None
        if options['apply_youtube']:
            try:
                from comments.youtube_service import get_youtube_service
                youtube = get_youtube_service()
            except Exception as exc:
                raise CommandError(f'YouTube service is unavailable: {exc}') from exc
        result = classify_comments(comments.iterator(), youtube=youtube)
        if result.classification_failures:
            raise CommandError(f'Model inference failed for {result.classification_failures} comments. These comments are queued for review.')
        self.stdout.write(
            f'Reclassified {result.neutral + result.review + result.toxic} comments '
            f'({result.neutral} neutral, {result.review} for review, {result.toxic} toxic).'
        )
