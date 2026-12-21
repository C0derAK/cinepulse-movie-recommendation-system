import json
import os
import urllib.parse
import urllib.request
from django.core.management.base import BaseCommand
from recommendations.models import Movie

TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"
TMDB_IMG_BASE = "https://image.tmdb.org/t/p/w342"


class Command(BaseCommand):
    help = "Fetches poster URLs and overviews from TMDB for movies missing cover art"

    def add_arguments(self, parser):
        parser.add_argument("--limit", type=int, default=100, help="Max movies to fetch per run")

    def handle(self, *args, **options):
        api_key = os.getenv("TMDB_API_KEY", "").strip()
        if not api_key:
            self.stdout.write(self.style.WARNING("TMDB_API_KEY not set. Skipping poster fetch."))
            return

        movies = Movie.objects.filter(poster_url="")[: options["limit"]]
        updated = 0

        for movie in movies:
            params = {"api_key": api_key, "query": movie.title}
            if movie.release_year:
                params["year"] = movie.release_year
            url = f"{TMDB_SEARCH_URL}?{urllib.parse.urlencode(params)}"

            try:
                with urllib.request.urlopen(url, timeout=8) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                results = data.get("results") or []
                if results:
                    top = results[0]
                    poster_path = top.get("poster_path")
                    if poster_path:
                        movie.poster_url = f"{TMDB_IMG_BASE}{poster_path}"
                    if not movie.overview and top.get("overview"):
                        movie.overview = top["overview"]
                    movie.save(update_fields=["poster_url", "overview"])
                    updated += 1
            except Exception as exc:
                self.stdout.write(f"Skipped '{movie.title}': {exc}")

        self.stdout.write(self.style.SUCCESS(f"Updated {updated} movie posters from TMDB."))
