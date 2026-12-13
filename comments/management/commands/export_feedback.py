import json
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError
from django.db.models import F

from comments.models import TrainingFeedback


class Command(BaseCommand):
    help = "Export current moderator-reviewed examples to a new local JSONL file."

    def add_arguments(self, parser):
        parser.add_argument("output", type=Path)

    def handle(self, *args, **options):
        rows = TrainingFeedback.objects.filter(context=F("comment__text")).order_by("pk").values(
            "language_type", "context", "toxicity_category", "original_prediction"
        )
        count = 0
        try:
            with options["output"].open("x", encoding="utf-8") as file:
                for row in rows.iterator():
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    count += 1
        except OSError as exc:
            raise CommandError(str(exc)) from exc
        self.stdout.write(self.style.SUCCESS(f"Exported {count} current reviewed examples."))
