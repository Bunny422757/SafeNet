from django.core.management.base import BaseCommand, CommandError

from comments.models import ChannelVideo
from comments.services import YouTubeFetchError, sync_video_comments
from comments.youtube_service import get_youtube_service


class Command(BaseCommand):
    help = 'Synchronize every monitored video. Only top-level comments are currently supported.'

    def add_arguments(self, parser):
        parser.add_argument('--page-size', type=int, default=100, help='Comments requested per YouTube page (1-100)')
        parser.add_argument('--no-auto-delete', action='store_true',
                            help='Disable automatic moderation for toxic comments.')
        parser.add_argument('--apply-youtube', action='store_true', default=None,
                            help='Explicitly allow automatic moderation for toxic comments (default: True).')

    def handle(self, *args, **options):
        videos = list(ChannelVideo.objects.order_by('created_at').values_list('video_id', flat=True))
        if not videos:
            self.stdout.write(self.style.WARNING('No monitored videos are configured.'))
            return
        try:
            youtube = get_youtube_service()
        except Exception as exc:
            raise CommandError(f'YouTube service is unavailable: {exc}') from exc
        failures = []
        totals = {'fetched': 0, 'created': 0, 'updated': 0}
        apply_moderation = False if options.get('no_auto_delete') else None
        for video_id in videos:
            try:
                result = sync_video_comments(
                    youtube, video_id, page_size=options['page_size'],
                    apply_youtube_moderation=apply_moderation,
                )
                for key in totals:
                    totals[key] += getattr(result, key)
                self.stdout.write(self.style.SUCCESS(
                    f'{video_id}: fetched={result.fetched}, new={result.created}, updated={result.updated}'
                ))
            except YouTubeFetchError as exc:
                failures.append(f'{video_id}: {exc}')
                self.stderr.write(self.style.ERROR(failures[-1]))
        if failures:
            raise CommandError('Some videos failed to synchronize.')
        self.stdout.write(self.style.SUCCESS(
            f'Finished: fetched={totals["fetched"]}, new={totals["created"]}, updated={totals["updated"]}.'
        ))
