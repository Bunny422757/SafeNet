from django.core.management.base import BaseCommand, CommandError

from comments.models import Comment
from comments.services import apply_human_deletion
from comments.youtube_service import get_youtube_service


class Command(BaseCommand):
    help = 'Explicitly remove one comment from YouTube and create an audit record.'

    def add_arguments(self, parser):
        parser.add_argument('comment_id', type=str)
        parser.add_argument('--reason', default='Explicit management command deletion.')

    def handle(self, *args, **options):
        try:
            comment = Comment.objects.get(comment_id=options['comment_id'])
        except Comment.DoesNotExist as exc:
            raise CommandError('Comment does not exist in the local database.') from exc
        try:
            success, details = apply_human_deletion(comment, get_youtube_service(), None, options['reason'])
        except Exception as exc:
            raise CommandError(f'YouTube moderation failed: {exc}') from exc
        if not success:
            raise CommandError(f'YouTube moderation failed: {details}')
        self.stdout.write(self.style.SUCCESS(f'Comment removed and verified: {details}'))
