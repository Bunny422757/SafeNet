from django.db import migrations


def normalize_legacy_statuses(apps, schema_editor):
    Comment = apps.get_model('comments', 'Comment')
    mappings = {
        'neutral': ('neutral', 'kept'),
        'review': ('review', 'pending'),
        'toxic': ('toxic', 'pending'),
        'deleted': ('toxic', 'deleted'),
        'unclassified': ('unclassified', 'pending'),
    }
    for old_status, (classification, moderation_status) in mappings.items():
        Comment.objects.filter(moderation_status=old_status).update(
            classification=classification,
            moderation_status=moderation_status,
        )


def reverse_normalize_legacy_statuses(apps, schema_editor):
    Comment = apps.get_model('comments', 'Comment')
    Comment.objects.filter(moderation_status='kept').update(moderation_status='neutral')
    Comment.objects.filter(moderation_status='deleted').update(moderation_status='deleted')
    Comment.objects.filter(classification='toxic', moderation_status='pending').update(moderation_status='toxic')
    Comment.objects.filter(classification='review', moderation_status='pending').update(moderation_status='review')
    Comment.objects.filter(classification='unclassified', moderation_status='pending').update(moderation_status='unclassified')


class Migration(migrations.Migration):

    dependencies = [
        ('comments', '0003_comment_classification_and_more'),
    ]

    operations = [
        migrations.RunPython(normalize_legacy_statuses, reverse_normalize_legacy_statuses),
    ]
