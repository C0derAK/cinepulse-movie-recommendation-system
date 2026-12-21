from django.core.management.base import BaseCommand
from recommendations.ml_engine import train_hybrid_model
from recommendations.views import _ensure_seed_movies


class Command(BaseCommand):
    help = "Trains and saves the hybrid TF-IDF + TruncatedSVD movie recommendation model"

    def handle(self, *args, **options):
        _ensure_seed_movies()
        result = train_hybrid_model()
        self.stdout.write(self.style.SUCCESS(f"Model training result: {result}"))
