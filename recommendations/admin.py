from django.contrib import admin
from .models import AppUser, Movie, Rating


@admin.register(AppUser)
class AppUserAdmin(admin.ModelAdmin):
    list_display = ("username", "email", "created_at")
    search_fields = ("username", "email")


@admin.register(Movie)
class MovieAdmin(admin.ModelAdmin):
    list_display = ("title", "genres", "release_year", "vote_average", "popularity", "tmdb_id")
    search_fields = ("title", "genres")
    list_filter = ("original_language",)


@admin.register(Rating)
class RatingAdmin(admin.ModelAdmin):
    list_display = ("user", "movie", "rating", "watched", "in_watchlist", "updated_at")
    list_filter = ("watched", "in_watchlist", "rating")
