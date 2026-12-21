from django.core.management.base import BaseCommand
from recommendations.tmdb_service import import_tmdb_movies


class Command(BaseCommand):
    help = "Import trending, popular, top rated, or now playing movies with HD posters/backdrops directly from TMDB"

    def add_arguments(self, parser):
        parser.add_argument(
            "--category",
            type=str,
            default="all",
            choices=["trending", "popular", "top_rated", "now_playing", "all"],
            help="TMDB list to import (default: all)",
        )
        parser.add_argument("--pages", type=int, default=2, help="Pages per category (20 movies/page, default: 2)")
        parser.add_argument("--api-key", type=str, default="", help="Optional TMDB API key override (else reads TMDB_API_KEY from .env)")

    def handle(self, *args, **options):
        try:
            result = import_tmdb_movies(
                api_key=options["api_key"] or None,
                category=options["category"],
                pages=options["pages"],
                retrain=True,
            )
            self.stdout.write(
                self.style.SUCCESS(
                    f"TMDB import complete! Created: {result['created']} | "
                    f"Updated: {result['updated']} | Total Movies: {result['total_movies']}"
                )
            )
        except Exception as exc:
            self.stdout.write(self.style.ERROR(f"TMDB import failed: {exc}"))
