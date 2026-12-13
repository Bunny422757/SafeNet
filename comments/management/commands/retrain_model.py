from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from toxicity_models.retrain_model import TrainingError, database_feedback_records, train_and_promote


class Command(BaseCommand):
    help = "Train and evaluate a local category candidate from verified moderator feedback."

    def add_arguments(self, parser):
        parser.add_argument(
            "--output", type=Path,
            default=Path(__file__).resolve().parents[3] / "toxicity_models" / "benchmark" / "local_runs" / "category_candidate",
        )

    def handle(self, *args, **options):
        from toxicity_models.retrain_model import DEFAULT_MODELS_DIR

        output = options["output"].resolve()
        if output == DEFAULT_MODELS_DIR.resolve():
            raise CommandError("Choose a candidate directory outside the active model directory.")
        try:
            metrics = train_and_promote(database_feedback_records(), models_dir=output)
        except TrainingError as exc:
            raise CommandError(str(exc)) from exc
        self.stdout.write(self.style.SUCCESS(
            f'Staged a category candidate from {metrics["dataset_size"]} unique labelled comments. '
            f'Evaluation: {metrics["evaluation_method"]}.'
        ))
