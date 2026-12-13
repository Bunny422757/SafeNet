from . import video_config
from .models import ChannelVideo


def channel_videos(request):
    """Make channel_videos_info available to all templates.

    Prefers DB-backed ChannelVideo entries for the authenticated creator,
    or unassigned videos for staff, avoiding leaking another creator's videos.
    """
    try:
        user = getattr(request, 'user', None)
        if user and user.is_authenticated:
            from .views import _get_creator_channel
            channel = _get_creator_channel(user)
            if channel:
                videos = list(ChannelVideo.objects.filter(channel=channel).order_by('-created_at').values_list('video_id', 'link'))
                return {"channel_videos_info": videos}
            elif user.is_staff:
                videos = list(ChannelVideo.objects.filter(channel__isnull=True).order_by('-created_at').values_list('video_id', 'link'))
                return {"channel_videos_info": videos}
            else:
                return {"channel_videos_info": []}
    except Exception:
        pass
    return {"channel_videos_info": list(zip(video_config.CHANNEL_VIDEOS, video_config.CHANNEL_VIDEO_LINKS))}
