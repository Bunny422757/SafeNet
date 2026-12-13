from django.core.management.base import BaseCommand, CommandError
from toxicity_models.retrain_model import TrainingError, restore_category_backup


class Command(BaseCommand):
    help = "Restore the previously saved local toxicity category checkpoint."

    def handle(self, *args, **options):
        try:
            restore_category_backup()
        except (TrainingError, OSError) as exc:
            raise CommandError(str(exc)) from exc
        self.stdout.write(self.style.SUCCESS("Restored the previous category checkpoint."))
