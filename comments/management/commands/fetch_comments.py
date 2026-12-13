from django.core.management.base import BaseCommand, CommandError

from comments.services import YouTubeFetchError, sync_video_comments, validate_video_id
from comments.youtube_service import get_youtube_service


class Command(BaseCommand):
    help = 'Synchronize every top-level comment for one YouTube video. Automatic moderation follows the local opt-in setting.'

    def add_arguments(self, parser):
        parser.add_argument('video_id', type=str, help='11-character YouTube video ID')
        parser.add_argument('--page-size', type=int, default=100, help='Comments requested per YouTube page (1-100)')
        parser.add_argument('--no-auto-delete', action='store_true',
                            help='Disable automatic moderation for toxic comments.')
        parser.add_argument('--apply-youtube', action='store_true', default=None,
                            help='Explicitly allow configured automatic moderation for toxic comments.')

    def handle(self, *args, **options):
        try:
            video_id = validate_video_id(options['video_id'])
            apply_moderation = False if options.get('no_auto_delete') else options.get('apply_youtube')
            result = sync_video_comments(
                get_youtube_service(),
                video_id,
                page_size=options['page_size'],
                apply_youtube_moderation=apply_moderation,
            )
        except (ValueError, YouTubeFetchError, RuntimeError) as exc:
            raise CommandError(str(exc)) from exc
        self.stdout.write(self.style.SUCCESS(
            f'Fetched={result.fetched}, new={result.created}, updated={result.updated}, '
            f'neutral={result.neutral}, review={result.review}, toxic={result.toxic}, skipped={result.skipped}.'
        ))
