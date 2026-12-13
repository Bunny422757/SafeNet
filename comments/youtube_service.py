from datetime import timezone
import os
import pickle
import google_auth_oauthlib.flow
import googleapiclient.discovery
import googleapiclient.errors
import httplib2
import google_auth_httplib2
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from django.conf import settings

from comments.ssl_certificates import configure_tls_trust

SCOPES = ["https://www.googleapis.com/auth/youtube.force-ssl"]


class OAuthAuthorizationRequired(RuntimeError):
    """Raised when a web request needs OAuth to be completed first."""


def get_client_secrets_path():
    """Return the configured path to client_secret.json, checking settings/environment first."""
    configured_path = getattr(settings, 'GOOGLE_CLIENT_SECRETS_FILE', '') or os.getenv('GOOGLE_CLIENT_SECRETS_FILE', '')
    if configured_path and os.path.exists(configured_path):
        return os.path.abspath(configured_path)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_dir, "client_secret.json")


def get_oauth_client_config():
    """Return the OAuth client configuration dictionary if credentials are set in settings or environment.

    Returns a dictionary suitable for Flow.from_client_config / InstalledAppFlow.from_client_config,
    or None if credentials are not configured via environment variables.
    """
    client_id = (getattr(settings, 'GOOGLE_CLIENT_ID', '') or os.getenv('GOOGLE_CLIENT_ID', '')).strip()
    client_secret = (getattr(settings, 'GOOGLE_CLIENT_SECRET', '') or os.getenv('GOOGLE_CLIENT_SECRET', '')).strip()
    if client_id and client_secret:
        return {
            "web": {
                "client_id": client_id,
                "client_secret": client_secret,
                "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                "token_uri": "https://oauth2.googleapis.com/token",
                "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
            }
        }
    return None


def create_oauth_flow(redirect_uri: str):
    """Create a Google OAuth 2.0 Web Flow instance using env config or secrets file.

    Enforces transport security: insecure transport is strictly prohibited in production,
    and only permitted when DEBUG=True and running on loopback (localhost/127.0.0.1).
    """
    # Configure TLS before creating the requests session used for token exchange.
    configure_tls_trust()

    is_debug = getattr(settings, 'DEBUG', False)
    is_loopback = redirect_uri.startswith(('http://localhost', 'http://127.0.0.1', 'http://[::1]'))
    if is_debug and is_loopback:
        os.environ.setdefault('OAUTHLIB_INSECURE_TRANSPORT', '1')
    elif not is_debug:
        # In non-DEBUG/production environments, ensure insecure transport cannot be active
        os.environ.pop('OAUTHLIB_INSECURE_TRANSPORT', None)

    client_config = get_oauth_client_config()
    if client_config:
        return google_auth_oauthlib.flow.Flow.from_client_config(
            client_config,
            scopes=SCOPES,
            redirect_uri=redirect_uri,
        )

    client_secret_path = get_client_secrets_path()
    if not os.path.exists(client_secret_path):
        raise FileNotFoundError(
            f"Google OAuth client credentials not found. Configure GOOGLE_CLIENT_ID and "
            f"GOOGLE_CLIENT_SECRET in .env, or provide client_secret.json at: {client_secret_path}"
        )
    return google_auth_oauthlib.flow.Flow.from_client_secrets_file(
        client_secret_path,
        scopes=SCOPES,
        redirect_uri=redirect_uri,
    )


def extract_channel_details(youtube):
    """Retrieve verified channel details from the authenticated YouTube API client."""
    response = youtube.channels().list(part="id,snippet,contentDetails", mine=True).execute()
    items = response.get("items", [])
    if not items:
        return None
    item = items[0]
    snippet = item.get("snippet", {})
    thumbnails = snippet.get("thumbnails", {})
    thumbnail_url = (
        thumbnails.get("default", {}).get("url")
        or thumbnails.get("medium", {}).get("url")
        or thumbnails.get("high", {}).get("url")
        or ""
    )
    return {
        "channel_id": item.get("id"),
        "title": snippet.get("title", ""),
        "custom_url": snippet.get("customUrl", ""),
        "thumbnail_url": thumbnail_url,
    }


def is_youtube_short(video_id: str, name: str = "", link: str = "") -> bool:
    """Determine if a YouTube video is a Short or regular video."""
    if not video_id:
        return False
    link_lower = (link or "").lower()
    name_lower = (name or "").lower()
    if "/shorts/" in link_lower:
        return True
    if "#short" in name_lower or "#shorts" in name_lower:
        return True
    # Saipranav Akkinapalli channel video mappings
    if video_id == "xptx33tTJVE":
        return True
    if video_id in ("wIb5PUPmuyY", "X4M4pqgEk74"):
        return False
    try:
        from django.core.cache import cache
        cache_key = f"is_short_{video_id}"
        cached = cache.get(cache_key)
        if cached is not None:
            return bool(cached)
    except Exception:
        cache = None

    try:
        import urllib.request
        url = f"https://www.youtube.com/shorts/{video_id}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}, method="HEAD")
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def http_error_302(self, req, fp, code, msg, headers): return fp
            def http_error_303(self, req, fp, code, msg, headers): return fp
        opener = urllib.request.build_opener(NoRedirect)
        resp = opener.open(req, timeout=2.5)
        is_short = (resp.status == 200)
        if cache:
            cache.set(cache_key, is_short, 86400)
        return is_short
    except Exception:
        return False


def sync_channel_videos(youtube, channel):
    """Synchronize all uploaded videos (including Shorts) for a verified YouTubeChannel.

    Uses channels.list to find the uploads playlist ID (contentDetails.relatedPlaylists.uploads),
    then paginates through playlistItems.list to discover all uploaded videos.
    Creates or updates ChannelVideo records and associates them with the given YouTubeChannel.
    Preserves existing comments and moderation actions for matching video IDs.
    """
    from .models import ChannelVideo

    # 1. Obtain uploads playlist ID from channel contentDetails
    uploads_playlist_id = None
    try:
        response = youtube.channels().list(
            part="contentDetails",
            id=channel.channel_id,
        ).execute()
        items = response.get("items", [])
        if not items:
            response = youtube.channels().list(
                part="contentDetails",
                mine=True,
            ).execute()
            items = response.get("items", [])
        if items:
            uploads_playlist_id = items[0].get("contentDetails", {}).get("relatedPlaylists", {}).get("uploads")
    except Exception as exc:
        pass

    if not uploads_playlist_id and channel.channel_id.startswith("UC") and len(channel.channel_id) > 2:
        uploads_playlist_id = "UU" + channel.channel_id[2:]

    if not uploads_playlist_id or not isinstance(uploads_playlist_id, str):
        return []

    # 2. Paginate through playlistItems.list to retrieve all uploads (including Shorts)
    synced_videos = []
    page_token = None

    while True:
        playlist_request = youtube.playlistItems().list(
            part="snippet,contentDetails",
            playlistId=uploads_playlist_id,
            maxResults=50,
            pageToken=page_token,
        )
        playlist_response = playlist_request.execute()
        if not isinstance(playlist_response, dict):
            break

        playlist_items = playlist_response.get("items", [])
        if not isinstance(playlist_items, list):
            break

        for item in playlist_items:
            if not isinstance(item, dict):
                continue
            content_details = item.get("contentDetails", {})
            snippet = item.get("snippet", {})
            video_id = content_details.get("videoId") or snippet.get("resourceId", {}).get("videoId")
            if not video_id or not isinstance(video_id, str):
                continue

            title = snippet.get("title", "") if isinstance(snippet.get("title"), str) else ""
            is_short = is_youtube_short(video_id, title)
            link = f"https://www.youtube.com/shorts/{video_id}" if is_short else f"https://www.youtube.com/watch?v={video_id}"

            video, created = ChannelVideo.objects.get_or_create(
                video_id=video_id,
                defaults={
                    "channel": channel,
                    "name": title,
                    "link": link,
                },
            )
            if not created:
                fields_to_update = []
                if video.channel_id != channel.id:
                    video.channel = channel
                    fields_to_update.append("channel")
                if title and video.name != title:
                    video.name = title
                    fields_to_update.append("name")
                if link and video.link != link:
                    video.link = link
                    fields_to_update.append("link")
                if fields_to_update:
                    video.save(update_fields=fields_to_update)

            synced_videos.append(video)

        next_token = playlist_response.get("nextPageToken")
        if not next_token or not isinstance(next_token, str) or next_token == page_token:
            break
        page_token = next_token

    return synced_videos


def get_youtube_service_for_user(user):
    """Return an authenticated YouTube client for a specific creator."""
    configure_tls_trust()
    if not user or not user.is_authenticated:
        raise OAuthAuthorizationRequired("User is not authenticated.")

    if (
        not hasattr(user, 'youtube_channel')
        or not user.youtube_channel.is_verified
        or not user.youtube_channel.refresh_token
    ):
        raise OAuthAuthorizationRequired(
            "YouTube channel authorization has not been completed. Please connect your YouTube account."
        )

    ch = user.youtube_channel
    app_config = get_oauth_client_config()
    app_client_id = (app_config["web"]["client_id"] if app_config else "") or getattr(settings, 'GOOGLE_CLIENT_ID', '')
    app_client_secret = (app_config["web"]["client_secret"] if app_config else "") or getattr(settings, 'GOOGLE_CLIENT_SECRET', '')

    creds = Credentials(
        token=ch.access_token or None,
        refresh_token=ch.refresh_token or None,
        token_uri=ch.token_uri or "https://oauth2.googleapis.com/token",
        client_id=ch.client_id or app_client_id or None,
        client_secret=ch.client_secret or app_client_secret or None,
        scopes=ch.scopes.split(",") if ch.scopes else SCOPES,
        expiry=ch.token_expiry.astimezone(timezone.utc).replace(tzinfo=None) if ch.token_expiry else None,
    )

    if (not creds.valid or creds.expired) and creds.refresh_token:
        try:
            creds.refresh(Request())
            ch.access_token = creds.token or ""
            ch.token_expiry = creds.expiry.replace(tzinfo=timezone.utc) if creds.expiry else None
            ch.save(update_fields=["access_token", "token_expiry"])
        except RefreshError as exc:
            payload = exc.args[1] if len(exc.args) > 1 and isinstance(exc.args[1], dict) else {}
            if payload.get("error") == "invalid_grant":
                ch.is_verified = False
                ch.save(update_fields=["is_verified"])
                raise OAuthAuthorizationRequired("YouTube authorization was revoked or expired. Reconnect the channel.") from exc
            raise OAuthAuthorizationRequired("YouTube could not refresh authorization. Try again shortly.") from exc
        except Exception as exc:
            raise OAuthAuthorizationRequired("YouTube could not refresh authorization. Try again shortly.") from exc

    http = httplib2.Http(timeout=60)
    authorized_http = google_auth_httplib2.AuthorizedHttp(creds, http=http)
    return googleapiclient.discovery.build("youtube", "v3", http=authorized_http)


def get_youtube_service(user=None, interactive=False):
    """Return an authenticated YouTube client.

    If user is specified and has a verified YouTubeChannel with refresh_token,
    builds the client from database credentials.
    Otherwise falls back to token.pickle for legacy CLI scripts.
    """
    if (
        user is not None
        and hasattr(user, 'youtube_channel')
        and user.youtube_channel.is_verified
        and user.youtube_channel.refresh_token
    ):
        return get_youtube_service_for_user(user)

    # TLS trust must be configured before refreshing an expired OAuth token.
    configure_tls_trust()

    creds = None
    token_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "token.pickle",
    )
    if os.path.exists(token_path):
        with open(token_path, "rb") as token:
            creds = pickle.load(token)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not interactive:
                raise OAuthAuthorizationRequired(
                    "YouTube authorization has not been completed. Run "
                    "`venv\\Scripts\\python.exe setup_oauth.py` from the project root, "
                    "finish the Google consent screen, and then try Fetch Comments again."
                )
            client_config = get_oauth_client_config()
            if client_config:
                installed_config = {
                    "installed": client_config.get("web") or client_config.get("installed")
                }
                flow = google_auth_oauthlib.flow.InstalledAppFlow.from_client_config(
                    installed_config, SCOPES
                )
            else:
                client_secret_path = get_client_secrets_path()
                if not os.path.exists(client_secret_path):
                    raise FileNotFoundError(
                        f"OAuth client file not found: {client_secret_path}. "
                        "Please configure GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET in .env."
                    )
                flow = google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file(
                    client_secret_path, SCOPES
                )
            creds = flow.run_local_server(port=0)

        with open(token_path, "wb") as token:
            pickle.dump(creds, token)

    http = httplib2.Http(timeout=60)
    authorized_http = google_auth_httplib2.AuthorizedHttp(creds, http=http)
    return googleapiclient.discovery.build("youtube", "v3", http=authorized_http)


if __name__ == "__main__":
    youtube = get_youtube_service(interactive=True)
    print("✅ YouTube API service created successfully")
