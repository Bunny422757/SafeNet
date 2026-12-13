from django.db import migrations


def populate_legacy_channel_ownership(apps, schema_editor):
    User = apps.get_model('auth', 'User')
    YouTubeChannel = apps.get_model('comments', 'YouTubeChannel')
    ChannelVideo = apps.get_model('comments', 'ChannelVideo')

    # Check if there are any unassigned videos
    unassigned_videos = ChannelVideo.objects.filter(channel__isnull=True)
    if not unassigned_videos.exists() and not ChannelVideo.objects.exists():
        return

    # Find the primary user (e.g. existing superuser/staff or first user)
    user = User.objects.filter(is_superuser=True).first() or User.objects.first()
    if not user:
        user = User.objects.create(
            username='creator',
            is_staff=True,
            is_superuser=True,
        )

    # Check if a YouTubeChannel already exists for this user
    channel = YouTubeChannel.objects.filter(user=user).first()
    if not channel:
        channel_id = f"UC_LEGACY_{user.username.upper()}"
        # Ensure channel_id uniqueness if multiple runs occur
        if YouTubeChannel.objects.filter(channel_id=channel_id).exists():
            channel_id = f"UC_LEGACY_{user.username.upper()}_{user.id}"
        channel = YouTubeChannel.objects.create(
            user=user,
            channel_id=channel_id,
            title=f"{user.username}'s Channel",
            is_verified=True,
        )

    # Link all existing unassigned videos to this channel
    unassigned_videos.update(channel=channel)


def reverse_legacy_channel_ownership(apps, schema_editor):
    ChannelVideo = apps.get_model('comments', 'ChannelVideo')
    ChannelVideo.objects.all().update(channel=None)


class Migration(migrations.Migration):

    dependencies = [
        ('comments', '0005_youtubechannel_channelvideo_channel'),
    ]

    operations = [
        migrations.RunPython(populate_legacy_channel_ownership, reverse_legacy_channel_ownership),
    ]
