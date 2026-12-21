import uuid
from django.db import models
from django.contrib.auth.hashers import make_password, check_password


class AppUser(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    username = models.CharField(max_length=150, unique=True)
    email = models.EmailField(unique=True)
    password_hash = models.CharField(max_length=255)
    created_at = models.DateTimeField(auto_now_add=True)

    def set_password(self, raw_password: str):
        self.password_hash = make_password(raw_password)

    def check_password(self, raw_password: str) -> bool:
        return check_password(raw_password, self.password_hash)

    def __str__(self):
        return self.username


class Movie(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    external_id = models.IntegerField(null=True, blank=True, unique=True, db_index=True)
    tmdb_id = models.IntegerField(null=True, blank=True, unique=True, db_index=True)
    title = models.CharField(max_length=255)
    genres = models.CharField(max_length=255, blank=True, default="")
    overview = models.TextField(blank=True, default="")
    poster_url = models.URLField(max_length=500, blank=True, default="")
    backdrop_url = models.URLField(max_length=500, blank=True, default="")
    release_year = models.PositiveIntegerField(null=True, blank=True)
    vote_average = models.FloatField(default=0.0)
    vote_count = models.PositiveIntegerField(default=0)
    popularity = models.FloatField(default=0.0)
    original_language = models.CharField(max_length=12, blank=True, default="en")

    def __str__(self):
        return f"{self.title} ({self.release_year})"


class Rating(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    user = models.ForeignKey(AppUser, on_delete=models.CASCADE, related_name="ratings")
    movie = models.ForeignKey(Movie, on_delete=models.CASCADE, related_name="ratings")
    rating = models.FloatField(null=True, blank=True)
    watched = models.BooleanField(default=False)
    in_watchlist = models.BooleanField(default=False)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ("user", "movie")
