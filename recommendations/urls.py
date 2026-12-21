from django.urls import path
from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("api/status/", views.api_status, name="api_status"),
    path("api/register/", views.register_user, name="register_user"),
    path("api/login/", views.login_user, name="login_user"),
    path("api/guest/", views.guest_login, name="guest_login"),
    path("api/home/", views.home_feed, name="home_feed"),
    path("api/movies/", views.list_movies, name="list_movies"),
    path("api/movies/<uuid:movie_id>/", views.movie_detail, name="movie_detail"),
    path("api/rate/", views.rate_movie, name="rate_movie"),
    path("api/watchlist/", views.toggle_watchlist, name="toggle_watchlist"),
    path("api/recommendations/", views.get_recommendations, name="get_recommendations"),
    path("api/train/", views.retrain_model_view, name="retrain_model"),
    path("api/tmdb/import/", views.import_tmdb_view, name="import_tmdb"),
]
