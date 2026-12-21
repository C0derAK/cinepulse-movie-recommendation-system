import csv
import re
from pathlib import Path
from django.core.management.base import BaseCommand
from django.db import transaction
from recommendations.models import AppUser, Movie, Rating
from recommendations.ml_engine import train_hybrid_model


class Command(BaseCommand):
    help = "Import MovieLens movies.csv and ratings.csv into Django and train the ML model"

    def add_arguments(self, parser):
        parser.add_argument("--movies", type=str, required=True, help="Path to movies.csv")
        parser.add_argument("--ratings", type=str, required=True, help="Path to ratings.csv")
        parser.add_argument("--max-ratings", type=int, default=25000, help="Cap ratings for fast training")

    @transaction.atomic
    def handle(self, *args, **options):
        movies_path = Path(options["movies"])
        ratings_path = Path(options["ratings"])
        max_ratings = options["max_ratings"]

        movie_map = {}
        new_movies = []
        existing_ext_ids = set(
            Movie.objects.exclude(external_id__isnull=True).values_list("external_id", flat=True)
        )

        with open(movies_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ext_id = int(row["movieId"])
                if ext_id in existing_ext_ids:
                    continue
                raw_title = row["title"].strip()
                year_match = re.search(r"\((\d{4})\)$", raw_title)
                release_year = int(year_match.group(1)) if year_match else None
                clean_title = re.sub(r"\s*\(\d{4}\)$", "", raw_title)
                genres = row["genres"].replace("|", ",") if row["genres"] != "(no genres listed)" else ""

                new_movies.append(
                    Movie(
                        external_id=ext_id,
                        title=clean_title[:255],
                        genres=genres[:255],
                        release_year=release_year,
                    )
                )

        Movie.objects.bulk_create(new_movies, batch_size=1000)
        for m in Movie.objects.exclude(external_id__isnull=True):
            movie_map[m.external_id] = m.id

        self.stdout.write(f"Imported {len(new_movies)} new movies (Total: {Movie.objects.count()}).")

        user_cache = {u.username: u.id for u in AppUser.objects.filter(username__startswith="ml_user_")}
        ratings_to_create = []
        seen_pairs = set()

        with open(ratings_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if i >= max_ratings:
                    break
                ext_movie_id = int(row["movieId"])
                movie_uuid = movie_map.get(ext_movie_id)
                if not movie_uuid:
                    continue

                ml_username = f"ml_user_{row['userId']}"
                if ml_username not in user_cache:
                    u = AppUser(username=ml_username, email=f"{ml_username}@movielens.local", password_hash="!")
                    u.save()
                    user_cache[ml_username] = u.id

                user_uuid = user_cache[ml_username]
                pair = (user_uuid, movie_uuid)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                ratings_to_create.append(
                    Rating(
                        user_id=user_uuid,
                        movie_id=movie_uuid,
                        rating=float(row["rating"]),
                        watched=True,
                    )
                )

        Rating.objects.bulk_create(ratings_to_create, ignore_conflicts=True, batch_size=2000)
        self.stdout.write(f"Imported {len(ratings_to_create)} ratings.")

        stats = train_hybrid_model()
        self.stdout.write(self.style.SUCCESS(f"Training complete: {stats}"))
