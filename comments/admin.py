from django.contrib import admin
from .models import Comment, ChannelVideo, ModerationAction, TrainingFeedback, YouTubeChannel


@admin.register(YouTubeChannel)
class YouTubeChannelAdmin(admin.ModelAdmin):
	exclude = ('access_token', 'refresh_token', 'client_secret')
	list_display = ('title', 'channel_id', 'user', 'is_verified', 'created_at')
	search_fields = ('title', 'channel_id', 'user__username')
	list_filter = ('is_verified',)


class ChannelVideoAdmin(admin.ModelAdmin):
	list_display = ('video_id', 'name', 'channel', 'link', 'created_at')
	search_fields = ('video_id', 'name')
	list_filter = ('channel',)


@admin.register(Comment)
class CommentAdmin(admin.ModelAdmin):
	list_display = ('comment_id', 'video_id', 'classification', 'moderation_status', 'published_at')
	list_filter = ('classification', 'moderation_status')
	search_fields = ('comment_id', 'video_id', 'author', 'text')


@admin.register(ModerationAction)
class ModerationActionAdmin(admin.ModelAdmin):
	list_display = ('comment', 'action', 'user', 'success', 'created_at')
	list_filter = ('action', 'success')
	search_fields = ('comment__comment_id', 'video_id', 'reason')


@admin.register(TrainingFeedback)
class TrainingFeedbackAdmin(admin.ModelAdmin):
	list_display = ('comment', 'toxicity_category', 'labelled_by', 'created_at')
	list_filter = ('toxicity_category', 'language_type')

admin.site.register(ChannelVideo, ChannelVideoAdmin)
