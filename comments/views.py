import json
from functools import wraps
from pathlib import Path
from ssl import SSLError as TLSError
import httplib2
import google_auth_httplib2
import googleapiclient.discovery
from requests.exceptions import SSLError as RequestsTLSError

from django.contrib import messages
from django.contrib.auth import login as auth_login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.views import redirect_to_login
from django.core.paginator import Paginator
from django.db import transaction
from django.db.models import Count, Exists, OuterRef, Q
from django.core.management import call_command
from django.core.exceptions import PermissionDenied, ValidationError
from django.core.validators import URLValidator
from django.http import HttpResponseNotAllowed, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_POST

from .forms import CommentFilterForm, CreatorRegistrationForm
from .models import ChannelVideo, Comment, ModerationAction, TrainingFeedback, YouTubeChannel, TOXICITY_CATEGORY_CHOICES
from .services import YouTubeFetchError, apply_human_deletion, prediction_snapshot, record_action, sync_video_comments, validate_video_id
from .youtube_service import (
    OAuthAuthorizationRequired,
    create_oauth_flow,
    extract_channel_details,
    get_youtube_service,
    get_youtube_service_for_user,
    is_youtube_short,
    sync_channel_videos,
)


def register(request):
    """Handle SafeNet AI Creator sign-up."""
    if request.user.is_authenticated:
        return redirect('oauth_connect')
    if request.method == 'POST':
        form = CreatorRegistrationForm(request.POST)
        if form.is_valid():
            user = form.save()
            auth_login(request, user)
            messages.success(request, f"Welcome to SafeNet AI, {user.username}! Connect your YouTube channel below.")
            return redirect('oauth_connect')
    else:
        form = CreatorRegistrationForm()
    return render(request, 'registration/register.html', {'form': form})


@login_required
def oauth_connect(request):
    """Display the YouTube channel connection dashboard."""
    channel = _get_creator_channel(request.user)
    return render(request, 'comments/connect_channel.html', {
        'channel': channel,
    })


@login_required
def oauth_initiate(request):
    """Start Google OAuth 2.0 Web flow with PKCE."""
    try:
        redirect_uri = request.build_absolute_uri(reverse('oauth_callback'))
        flow = create_oauth_flow(redirect_uri)
        auth_url, state = flow.authorization_url(
            access_type='offline',
            prompt='consent',
            include_granted_scopes='true',
        )
        # Persist both OAuth state and PKCE code_verifier in the session.
        # The Flow object generates a code_verifier internally during
        # authorization_url(); we must save it so the callback can provide
        # it back to Google during the token exchange.
        request.session['oauth_state'] = state
        request.session['oauth_code_verifier'] = flow.code_verifier
        return redirect(auth_url)
    except Exception as exc:
        messages.error(request, f"Unable to initiate YouTube authorization: {exc}")
        return redirect('oauth_connect')


@login_required
def oauth_callback(request):
    """Handle Google OAuth 2.0 authorization code response."""
    error = request.GET.get('error')
    if error:
        messages.warning(request, f"YouTube authorization was cancelled or denied: {error}")
        return redirect('oauth_connect')

    state = request.session.get('oauth_state')
    returned_state = request.GET.get('state')
    if not state or returned_state != state:
        messages.error(request, "Invalid OAuth state parameter (possible CSRF or expired session). Please try again.")
        return redirect('oauth_connect')

    code = request.GET.get('code')
    if not code:
        messages.error(request, "Authorization code was missing in Google callback.")
        return redirect('oauth_connect')

    # Retrieve the PKCE code_verifier that was saved during oauth_initiate.
    code_verifier = request.session.get('oauth_code_verifier')
    if not code_verifier:
        messages.error(request, "OAuth session expired or PKCE verifier is missing. Please try connecting again.")
        return redirect('oauth_connect')

    try:
        redirect_uri = request.build_absolute_uri(reverse('oauth_callback'))
        flow = create_oauth_flow(redirect_uri)
        # Restore the PKCE code_verifier onto the new Flow instance so that
        # fetch_token() can include it in the token exchange request.
        flow.code_verifier = code_verifier
        flow.fetch_token(code=code)
        creds = flow.credentials

        http = httplib2.Http(timeout=60)
        authorized_http = google_auth_httplib2.AuthorizedHttp(creds, http=http)
        youtube = googleapiclient.discovery.build('youtube', 'v3', http=authorized_http)

        channel_data = extract_channel_details(youtube)
        if not channel_data or not channel_data.get('channel_id'):
            messages.error(request, "No active YouTube channel was found under this Google account.")
            return redirect('oauth_connect')

        channel_id = channel_data['channel_id']
        title = channel_data['title']

        scopes_str = ','.join(creds.scopes) if creds.scopes else 'https://www.googleapis.com/auth/youtube.force-ssl'

        # If current user already has a different stale/legacy YouTubeChannel, remove it safely
        user_existing_channel = YouTubeChannel.objects.filter(user=request.user).first()
        if user_existing_channel and user_existing_channel.channel_id != channel_id:
            if user_existing_channel.channel_id.startswith('UC_LEGACY_') or user_existing_channel.videos.count() == 0:
                user_existing_channel.delete()
            else:
                user_existing_channel.is_verified = False
                user_existing_channel.access_token = ''
                user_existing_channel.refresh_token = ''
                user_existing_channel.save(update_fields=['is_verified', 'access_token', 'refresh_token'])

        # Claim or update the YouTubeChannel record for this channel_id
        existing_channel = YouTubeChannel.objects.filter(channel_id=channel_id).first()
        if existing_channel:
            channel = existing_channel
            channel.user = request.user
            channel.title = title
            channel.custom_url = channel_data.get('custom_url', '')
            channel.thumbnail_url = channel_data.get('thumbnail_url', '')
            channel.access_token = creds.token or ''
            channel.refresh_token = creds.refresh_token or channel.refresh_token or ''
            channel.token_uri = creds.token_uri or 'https://oauth2.googleapis.com/token'
            channel.client_id = creds.client_id or ''
            channel.client_secret = creds.client_secret or ''
            channel.scopes = scopes_str
            channel.token_expiry = creds.expiry
            channel.is_verified = True
            channel.save()
        else:
            channel = YouTubeChannel.objects.create(
                user=request.user,
                channel_id=channel_id,
                title=title,
                custom_url=channel_data.get('custom_url', ''),
                thumbnail_url=channel_data.get('thumbnail_url', ''),
                access_token=creds.token or '',
                refresh_token=creds.refresh_token or '',
                token_uri=creds.token_uri or 'https://oauth2.googleapis.com/token',
                client_id=creds.client_id or '',
                client_secret=creds.client_secret or '',
                scopes=scopes_str,
                token_expiry=creds.expiry,
                is_verified=True,
            )

        # Synchronize channel uploaded videos (including Shorts) from YouTube
        try:
            sync_channel_videos(youtube, channel)
        except Exception as sync_exc:
            pass

        request.session.pop('oauth_state', None)
        request.session.pop('oauth_code_verifier', None)
        messages.success(request, f"Successfully verified and linked YouTube channel '{title}' ({channel_id})!")
        return redirect('oauth_connect')

    except (RequestsTLSError, TLSError):
        messages.error(request, "SafeNet could not verify Google's HTTPS certificate. Please try authorizing again.")
        return redirect('oauth_connect')
    except Exception as exc:
        messages.error(request, f"YouTube authorization failed: {exc}")
        return redirect('oauth_connect')


@login_required
@require_POST
def oauth_disconnect(request):
    """Disconnect currently verified YouTube channel."""
    if hasattr(request.user, 'youtube_channel'):
        ch = request.user.youtube_channel
        ch.access_token = ''
        ch.refresh_token = ''
        ch.is_verified = False
        ch.save(update_fields=['access_token', 'refresh_token', 'is_verified'])
        messages.success(request, f"Disconnected YouTube channel '{ch.title or ch.channel_id}'.")
    return redirect('oauth_connect')


def staff_required(view):
    @wraps(view)
    def wrapped(request, *args, **kwargs):
        if not request.user.is_authenticated:
            return redirect_to_login(request.get_full_path())
        if not request.user.is_staff:
            raise PermissionDenied
        return view(request, *args, **kwargs)
    return wrapped


def _get_creator_channel(user):
    """Return the user's verified YouTubeChannel, or None."""
    if not user or not user.is_authenticated:
        return None
    channel = getattr(user, 'youtube_channel', None)
    if channel and channel.is_verified and not channel.channel_id.startswith('UC_LEGACY_'):
        return channel
    return None


def _user_can_access_video(user, video_id):
    """Check if user is staff or verified creator owning the video."""
    if not user.is_authenticated:
        return False
    if user.is_staff:
        return True
    channel = _get_creator_channel(user)
    if channel and ChannelVideo.objects.filter(channel=channel, video_id=video_id).exists():
        return True
    return False


def _user_can_manage(user):
    """Check if user is staff or has a verified YouTube channel."""
    if not user.is_authenticated:
        return False
    if user.is_staff:
        return True
    return _get_creator_channel(user) is not None


def _channel_display_name(user):
    """Return verified channel title, e.g. creator's channel name."""
    channel = _get_creator_channel(user)
    if channel and channel.title:
        return f"{channel.title}"
    if channel:
        return f"{user.username}'s Channel"
    return "SafeNet AI"


@login_required
def home(request):
    channel = _get_creator_channel(request.user)
    if channel:
        if channel.videos.count() == 0:
            try:
                user_yt = get_youtube_service_for_user(request.user)
                sync_channel_videos(user_yt, channel)
            except Exception:
                pass
        videos_qs = ChannelVideo.objects.filter(channel=channel).order_by('-created_at')
    elif request.user.is_staff:
        videos_qs = ChannelVideo.objects.filter(channel__isnull=True).order_by('-created_at')
    else:
        videos_qs = ChannelVideo.objects.none()

    videos = list(videos_qs)
    stats_by_video = _video_comment_stats([video.video_id for video in videos])
    channel_videos_info = [
        (video.video_id, video.link, stats_by_video.get(video.video_id, EMPTY_STATS))
        for video in videos
    ]
    return render(request, 'comments/home.html', {
        'channel_videos_info': channel_videos_info,
        'channel_display_name': _channel_display_name(request.user),
        'no_verified_channel': channel is None and not request.user.is_staff,
    })


REVIEW_COMMENTS = Q(moderation_status__in=['pending', 'failed'])
NEUTRAL_COMMENTS = Q(classification='neutral', moderation_status__in=['kept', 'reviewed'])
DELETED_COMMENTS = Q(moderation_status='deleted')
EMPTY_STATS = dict.fromkeys(('total', 'analyzed', 'review', 'neutral', 'deleted', 'toxic'), 0)


def _video_comment_stats(video_ids):
    rows = Comment.objects.filter(video_id__in=video_ids).values('video_id').annotate(
        total=Count('pk'),
        analyzed=Count('pk', filter=~Q(classification='unclassified') & ~Q(classification_reason__startswith='Classification failed:')),
        review=Count('pk', filter=REVIEW_COMMENTS),
        neutral=Count('pk', filter=NEUTRAL_COMMENTS),
        deleted=Count('pk', filter=DELETED_COMMENTS),
        toxic=Count('pk', filter=Q(classification='toxic')),
    )
    return {row['video_id']: row for row in rows}


def _filter_comments(comments, filters):
    if not filters.is_valid():
        return comments
    values = filters.cleaned_data
    search = values['q']
    if search:
        comments = comments.filter(Q(text__icontains=search) | Q(author__icontains=search) | Q(pk__icontains=search))
    if values['language'] == 'Unconfirmed':
        comments = comments.filter(language__in=['', 'Unconfirmed'])
    elif values['language']:
        comments = comments.filter(language=values['language'])
    reviewed = Exists(TrainingFeedback.objects.filter(comment_id=OuterRef('pk'), context=OuterRef('text')))
    if values['review_status'] == 'completed':
        comments = comments.filter(reviewed)
    elif values['review_status'] == 'pending':
        comments = comments.filter(REVIEW_COMMENTS, ~reviewed)
    for field, lookup in (
        ('category', 'classification_category'), ('status', 'moderation_status'),
        ('from_date', 'published_at__date__gte'), ('to_date', 'published_at__date__lte'),
        ('min_score', 'domain_score__gte'), ('max_score', 'domain_score__lte'),
    ):
        value = values[field]
        if value not in ('', None):
            comments = comments.filter(**{lookup: float(value) / 100 if field.endswith('_score') else value})
    return comments


@login_required
def dashboard(request, video_id=None):
    channel = _get_creator_channel(request.user)
    if channel:
        videos = channel.videos.order_by('-created_at')
        if not video_id and not videos.exists():
            try:
                sync_channel_videos(get_youtube_service_for_user(request.user), channel)
            except Exception:
                pass
    elif request.user.is_staff:
        videos = ChannelVideo.objects.filter(channel__isnull=True).order_by('-created_at')
    else:
        videos = ChannelVideo.objects.none()

    context = {
        'channel_display_name': _channel_display_name(request.user),
        'no_verified_channel': channel is None and not request.user.is_staff,
    }
    if video_id:
        video = videos.filter(video_id=video_id).first()
        if video is None:
            messages.error(request, 'You do not have access to that video.')
            return redirect('dashboard')
        comments = Comment.objects.filter(video_id=video_id).order_by('-published_at', 'pk')
        stats = _video_comment_stats([video_id]).get(video_id, EMPTY_STATS)
        filters = CommentFilterForm(request.GET)
        languages = list(comments.order_by().values('language').annotate(count=Count('pk')).order_by('-count'))
        actions = ModerationAction.objects.filter(video_id=video_id).select_related('user')[:8]
        comments = _filter_comments(comments, filters)
        active_tab = request.GET.get('tab')
        if active_tab not in {'review', 'neutral', 'deleted'}:
            active_tab = 'review'
        tabs = []
        for key, label, condition in (
            ('review', 'Needs review', REVIEW_COMMENTS),
            ('neutral', 'Neutral', NEUTRAL_COMMENTS),
            ('deleted', 'Deleted', DELETED_COMMENTS),
        ):
            page_number = request.GET.get('page') if key == active_tab else 1
            page = Paginator(comments.filter(condition), 25).get_page(page_number)
            tabs.append({'key': key, 'label': label, 'page': page, 'count': stats[key]})
        context.update(
            current_video_id=video_id,
            current_video_obj=video,
            current_video_name=video.name or video_id,
            current_video_is_short=is_youtube_short(video_id, video.name, video.link),
            stats=stats,
            tabs=tabs,
            active_tab=active_tab,
            filters=filters,
            filtered=any(request.GET.get(name) for name in filters.fields),
            languages=languages,
            recent_actions=actions,
        )
    else:
        videos = list(videos)
        stats_by_video = _video_comment_stats([video.video_id for video in videos])
        videos_data = []
        for video in videos:
            is_short = is_youtube_short(video.video_id, video.name, video.link)
            default_link = (
                f'https://www.youtube.com/shorts/{video.video_id}' if is_short
                else f'https://www.youtube.com/watch?v={video.video_id}'
            )
            videos_data.append({
                'video_id': video.video_id,
                'name': video.name or video.video_id,
                'link': video.link or default_link,
                'thumbnail_url': f'https://img.youtube.com/vi/{video.video_id}/hqdefault.jpg',
                'created_at': video.created_at,
                'is_short': is_short,
                'stats': stats_by_video.get(video.video_id, EMPTY_STATS),
            })
        context.update(videos_data=videos_data, channel_videos_count=len(videos_data))
    return render(request, 'comments/dashboard.html', context)


@login_required
@require_POST
def add_video(request):
    if not _user_can_manage(request.user):
        return JsonResponse({'error': 'Permission denied.'}, status=403)
    try:
        video_id = validate_video_id(request.POST.get('video_id'))
    except ValueError as exc:
        return JsonResponse({'error': str(exc)}, status=400)
    link = (request.POST.get('link') or f'https://www.youtube.com/watch?v={video_id}').strip()
    name = (request.POST.get('name') or '').strip()
    channel = _get_creator_channel(request.user)
    try:
        if len(link) > 500 or len(name) > 255:
            raise ValidationError('The video name or link exceeds its permitted length.')
        URLValidator(schemes=['https', 'http'])(link)
    except ValidationError:
        return JsonResponse({'error': 'Provide a valid HTTP video link and a name of up to 255 characters.'}, status=400)
    if not request.user.is_staff and not ChannelVideo.objects.filter(video_id=video_id, channel=channel).exists():
        try:
            youtube = get_youtube_service_for_user(request.user)
            response = youtube.videos().list(part='snippet', id=video_id).execute()
            owner = next(
                (item.get('snippet', {}).get('channelId') for item in response.get('items', [])
                 if item.get('id') == video_id),
                None,
            )
        except Exception:
            return JsonResponse({'error': 'Could not verify the video with YouTube.'}, status=502)
        if owner != channel.channel_id:
            return JsonResponse({'error': 'The video is not owned by your verified channel.'}, status=403)
    with transaction.atomic():
        video, created = ChannelVideo.objects.select_for_update().get_or_create(
            video_id=video_id, defaults={'link': link, 'name': name, 'channel': channel}
        )
        if not created:
            if not request.user.is_staff and video.channel_id != channel.pk:
                return JsonResponse({'error': 'This video is already registered to a different channel.'}, status=403)
            if channel and not video.channel_id:
                video.channel = channel
            video.link = link
            video.name = name or video.name
            video.save(update_fields=['link', 'name', 'channel'])
    return JsonResponse({'success': True, 'video_id': video.video_id,
                         'dashboard_url': reverse('dashboard_video', args=[video.video_id])})


def _fetch_one_video(video_id, user=None):
    from .youtube_service import get_youtube_service
    return sync_video_comments(get_youtube_service(user=user), video_id)


@login_required
@require_POST
def fetch_comments(request):
    if not _user_can_manage(request.user):
        raise PermissionDenied
    raw_video_id = request.POST.get('video_id')
    try:
        video_id = validate_video_id(raw_video_id)
        if not _user_can_access_video(request.user, video_id):
            raise PermissionDenied
        channel = _get_creator_channel(request.user)
        if request.user.is_staff and not ChannelVideo.objects.filter(video_id=video_id).exists():
            ChannelVideo.objects.create(
                video_id=video_id,
                link=f'https://www.youtube.com/watch?v={video_id}',
                channel=channel,
            )
        result = _fetch_one_video(video_id, user=request.user)
        messages.success(request, f'Fetched {result.fetched} top-level comments; {result.created} were new.')
    except PermissionDenied:
        raise
    except (ValueError, YouTubeFetchError, RuntimeError) as exc:
        messages.error(request, str(exc))
        return redirect('dashboard')
    except Exception as exc:
        messages.error(request, f'Unable to fetch comments: {exc}')
        return redirect('dashboard')
    return redirect('dashboard_video', video_id=video_id)


@login_required
@require_POST
def fetch_all_comments(request):
    if not _user_can_manage(request.user):
        raise PermissionDenied
    channel = _get_creator_channel(request.user)
    if channel:
        try:
            user_yt = get_youtube_service_for_user(request.user)
            sync_channel_videos(user_yt, channel)
        except Exception:
            pass
        videos = list(ChannelVideo.objects.filter(channel=channel).order_by('created_at').values_list('video_id', flat=True))
    elif request.user.is_staff:
        videos = list(ChannelVideo.objects.filter(channel__isnull=True).order_by('created_at').values_list('video_id', flat=True))
    else:
        videos = []

    if not videos:
        messages.warning(request, 'No YouTube videos found for your channel. Upload a video or add one first.')
        return redirect('dashboard')
    try:
        from .youtube_service import get_youtube_service
        youtube = get_youtube_service(user=request.user)
        created = fetched = 0
        failures = []
        for video_id in videos:
            try:
                result = sync_video_comments(youtube, video_id)
                created += result.created
                fetched += result.fetched
            except YouTubeFetchError as exc:
                failures.append(f'{video_id}: {exc}')
        messages.success(request, f'Fetched {fetched} top-level comments; {created} were new.')
        if failures:
            messages.warning(request, 'Some videos could not be fetched: ' + '; '.join(failures))
    except Exception as exc:
        messages.error(request, f'Unable to fetch comments: {exc}')
    return redirect('dashboard')


def _feedback_values(comment, language, category, toxic_word, user):
    snapshot = prediction_snapshot(comment)
    model_snapshot = (
        comment.actions.filter(action='classified', success=True, result__text_sha256=snapshot['text_sha256'])
        .values_list('result', flat=True).first()
    )
    previous_feedback = TrainingFeedback.objects.filter(
        comment=comment, context=comment.text
    ).values_list('original_prediction', flat=True).first()
    return {
        'video_id': comment.video_id, 'language_type': language, 'toxic_word': toxic_word,
        'context': comment.text, 'toxicity_category': category, 'labelled_by': user,
        'original_prediction': model_snapshot or previous_feedback or snapshot,
    }


def _feedback_stale(request, comment):
    expected_text = request.POST.get('context')
    return expected_text is not None and expected_text.replace('\r\n', '\n').replace('\r', '\n') != (
        comment.text.replace('\r\n', '\n').replace('\r', '\n')
    )


@login_required
@require_POST
def neutral_and_queue(request):
    language = request.POST.get('language_type')
    with transaction.atomic():
        comment = get_object_or_404(Comment.objects.select_for_update(), comment_id=request.POST.get('comment_id'))
        if not _user_can_access_video(request.user, comment.video_id):
            return JsonResponse({'error': 'Permission denied.'}, status=403)
        if language not in {'English', 'Telugu', 'Hybrid'}:
            return JsonResponse({'error': 'Choose English, Telugu, or Hybrid.'}, status=400)
        if comment.moderation_status == 'deleted' or _feedback_stale(request, comment):
            return JsonResponse({'error': 'The comment changed. Refresh the page and review it again.'}, status=409)
        values = _feedback_values(comment, language, 'Neutral', 'NULL', request.user)
        _, created = TrainingFeedback.objects.update_or_create(comment=comment, defaults=values)
        comment.classification = 'neutral'
        comment.classification_category = 'Neutral'
        comment.classification_reason = 'Human reviewer marked this comment neutral.'
        comment.moderation_status = 'kept'
        comment.language = language
        comment.save(update_fields=['classification', 'classification_category', 'classification_reason',
                                    'moderation_status', 'language'])
        record_action(comment, 'marked_neutral', user=request.user, success=True, reason=comment.classification_reason)
    return JsonResponse({'success': True, 'feedback_created': created})


@login_required
@require_POST
def reclassify_and_delete(request):
    language, category = request.POST.get('language_type'), request.POST.get('toxicity_category')
    toxic_word = (request.POST.get('toxic_word') or '').strip()
    review_only = request.POST.get('intent') == 'label'
    with transaction.atomic():
        comment = get_object_or_404(Comment.objects.select_for_update(), comment_id=request.POST.get('comment_id'))
        if not _user_can_access_video(request.user, comment.video_id):
            return JsonResponse({'error': 'Permission denied.'}, status=403)
        valid_categories = {value for value, _ in TOXICITY_CATEGORY_CHOICES if value != 'Neutral'}
        if language not in {'English', 'Telugu', 'Hybrid'} or category not in valid_categories or not 1 <= len(toxic_word) <= 255:
            return JsonResponse({'error': 'Provide a valid language, category, and toxic word (up to 255 characters).'}, status=400)
        if comment.moderation_status == 'deleted' or _feedback_stale(request, comment):
            return JsonResponse({'error': 'The comment changed. Refresh the page and review it again.'}, status=409)
        values = _feedback_values(comment, language, category, toxic_word, request.user)
        comment.classification = 'toxic'
        comment.classification_category = category
        comment.classification_reason = f'Human reviewer selected {category}.'
        comment.language = language
        comment.save(update_fields=['classification', 'classification_category', 'classification_reason', 'language'])
        if review_only:
            if comment.moderation_status != 'pending':
                comment.moderation_status = 'pending'
                comment.save(update_fields=['moderation_status'])
            TrainingFeedback.objects.update_or_create(comment=comment, defaults=values)
            record_action(comment, 'marked_toxic', user=request.user, success=True, reason=comment.classification_reason)
            return JsonResponse({'success': True})
    try:
        from .youtube_service import get_youtube_service
        success, details = apply_human_deletion(
            comment, get_youtube_service(user=request.user), request.user, comment.classification_reason
        )
    except Exception:
        Comment.objects.filter(pk=comment.pk).exclude(moderation_status='deleted').update(moderation_status='failed')
        record_action(comment, 'delete_requested', user=request.user, success=False,
                      reason=comment.classification_reason, details='Unable to connect to YouTube.')
        return JsonResponse({'error': 'Unable to connect to YouTube. Check your connection and try again.'}, status=502)
    if not success:
        return JsonResponse({'error': f'YouTube moderation failed: {details}'}, status=502)
    with transaction.atomic():
        current = Comment.objects.select_for_update().get(pk=comment.pk)
        if (current.text, current.classification_reason) == (comment.text, comment.classification_reason):
            TrainingFeedback.objects.update_or_create(comment=current, defaults=values)
    return JsonResponse({'success': True})


@login_required
@require_POST
def delete_comment(request, comment_id):
    comment = get_object_or_404(Comment, comment_id=comment_id)
    if not _user_can_access_video(request.user, comment.video_id):
        raise PermissionDenied
    try:
        from .youtube_service import get_youtube_service
        success, details = apply_human_deletion(comment, get_youtube_service(user=request.user), request.user, request.POST.get('reason', ''))
    except Exception as exc:
        success, details = False, str(exc)
    if success:
        messages.success(request, 'Comment was removed from YouTube and recorded in the audit log.')
    else:
        messages.error(request, f'YouTube moderation failed: {details}')
    return redirect('dashboard_video', video_id=comment.video_id)


@login_required
@require_POST
def retrain_model(request):
    if not _user_can_manage(request.user):
        raise PermissionDenied
    try:
        call_command('retrain_model')
        messages.success(request, 'Retraining completed. Review the model performance page for validation details.')
    except Exception as exc:
        messages.error(request, f'Retraining did not complete: {exc}')
    return redirect('model_performance')


@login_required
def log_analytics(request):
    video_id = request.GET.get('video_id')
    channel = _get_creator_channel(request.user)

    if request.user.is_staff:
        actions = ModerationAction.objects.select_related('comment', 'user')
        if video_id:
            actions = actions.filter(video_id=video_id)
    else:
        if not channel:
            if video_id:
                raise PermissionDenied
            actions = ModerationAction.objects.none()
        else:
            creator_video_ids = list(
                ChannelVideo.objects.filter(channel=channel).values_list('video_id', flat=True)
            )
            if video_id:
                if video_id not in creator_video_ids:
                    raise PermissionDenied
                actions = ModerationAction.objects.filter(video_id=video_id).select_related('comment', 'user')
            else:
                actions = ModerationAction.objects.filter(video_id__in=creator_video_ids).select_related('comment', 'user')

    logs_by_date = {}
    for action in actions:
        date_key = action.created_at.astimezone().date().isoformat()
        logs_by_date.setdefault(date_key, []).append({
            'comment_id': action.comment.comment_id,
            'author': action.user.get_username() if action.user else 'System',
            'published_at_ist': action.created_at.astimezone().strftime('%Y-%m-%d %H:%M:%S'),
            'operation': action.get_action_display(),
            'text': action.reason or action.details or action.comment.text,
        })
    video_name = ChannelVideo.objects.filter(video_id=video_id).values_list('name', flat=True).first() or video_id or ''
    return render(request, 'comments/log_analytics.html', {
        'timeline_logs_by_date': logs_by_date,
        'timeline_logs_by_date_json': json.dumps(logs_by_date),
        'sorted_dates': sorted(logs_by_date, reverse=True),
        'current_video_id': video_id,
        'current_video_name': video_name,
        'is_moderation_history': True,
    })


def _read_model_report(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None


@login_required
def model_performance(request):
    model_dir = Path(__file__).resolve().parents[1] / 'toxicity_models'
    metrics = _read_model_report(model_dir / 'models' / 'performance_metrics.json')
    benchmark = _read_model_report(model_dir / 'benchmark' / 'domain_results.json')
    independent = _read_model_report(model_dir / 'benchmark' / 'independent_results.json')
    category_candidate = _read_model_report(model_dir / 'benchmark' / 'local_runs' / 'category_candidate' / 'performance_metrics.json')
    can_retrain = _user_can_manage(request.user)
    return render(request, 'comments/model_performance.html', {
        'metrics': metrics,
        'benchmark': benchmark,
        'independent': independent,
        'category_candidate': category_candidate,
        'partial_trial': _read_model_report(model_dir / 'benchmark' / 'partial_trial.json'),
        'can_retrain': can_retrain,
    })


def move_to_neutral(request, comment_id):
    return HttpResponseNotAllowed(['POST'])
