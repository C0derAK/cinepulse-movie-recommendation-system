import json
import os
from django.core.cache import cache
from django.core.paginator import Paginator
from django.db.models import Q
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST

from .models import AppUser, Movie, Rating
from .ml_engine import get_similar_movies, predict_hybrid, serialize_movie, train_hybrid_model
from .tmdb_service import import_tmdb_movies

SEED_MOVIES = [
    ("Inception", "Sci-Fi,Action,Thriller", 2010, 8.4, 35200, 145.0, "en", "A thief who steals corporate secrets through dream-sharing technology is given the inverse task of planting an idea into the mind of a CEO."),
    ("Interstellar", "Sci-Fi,Drama,Adventure", 2014, 8.4, 34100, 162.0, "en", "When Earth becomes uninhabitable in the future, a farmer and ex-NASA pilot is tasked to pilot a spacecraft through a wormhole to find a new home for humanity."),
    ("The Dark Knight", "Action,Crime,Drama", 2008, 8.5, 31800, 138.0, "en", "Batman raises the stakes in his war on crime against the Joker, a criminal mastermind who plunges Gotham City into anarchy."),
    ("Dune: Part Two", "Sci-Fi,Adventure,Drama", 2024, 8.2, 4800, 210.0, "en", "Follow the mythic journey of Paul Atreides as he unites with Chani and the Fremen while on a warpath of revenge against the conspirators who destroyed his family."),
    ("Parasite", "Thriller,Drama,Comedy", 2019, 8.5, 17200, 118.0, "ko", "All unemployed, Ki-taek's family takes peculiar interest in the wealthy and glamorous Parks for their livelihood until they get entangled in an unexpected incident."),
    ("Spider-Man: Into the Spider-Verse", "Animation,Action,Adventure", 2018, 8.4, 15100, 132.0, "en", "Teen Miles Morales becomes the Spider-Man of his universe and must join with five spider-powered individuals from other dimensions to stop a threat for all realities."),
    ("The Shawshank Redemption", "Drama,Crime", 1994, 8.7, 26000, 129.0, "en", "Over the course of several years, two convicts form a friendship, seeking consolation and eventual redemption through basic compassion."),
    ("Arrival", "Sci-Fi,Drama,Mystery", 2016, 7.6, 17000, 96.0, "en", "A linguist works with the military to communicate with alien lifeforms after twelve mysterious spacecraft appear around the world."),
    ("Knives Out", "Mystery,Comedy,Crime", 2019, 7.9, 11800, 102.0, "en", "A detective investigates the death of a patriarch of an eccentric, combative family where everyone has a motive."),
    ("Whiplash", "Drama,Music", 2014, 8.4, 14600, 108.0, "en", "A promising young drummer enrolls at a cut-throat music conservatory where his dreams of greatness are mentored by an abusive instructor."),
    ("The Matrix", "Sci-Fi,Action", 1999, 8.2, 24800, 124.0, "en", "Set in the 22nd century, The Matrix tells the story of a computer hacker who joins a group of underground insurgents fighting the vast and powerful computers who now rule the earth."),
    ("Mad Max: Fury Road", "Action,Adventure,Sci-Fi", 2015, 7.6, 21700, 112.0, "en", "An apocalyptic story set in the furthest reaches of our planet, in a stark desert landscape where humanity is broken, and most everyone is crazed fighting for the necessities of life."),
]


def _ensure_seed_movies():
    if Movie.objects.count() == 0:
        Movie.objects.bulk_create([
            Movie(
                title=title,
                genres=genres,
                release_year=year,
                vote_average=va,
                vote_count=vc,
                popularity=pop,
                original_language=lang,
                overview=overview,
            )
            for title, genres, year, va, vc, pop, lang, overview in SEED_MOVIES
        ])


def _get_user_rating_map(user_id):
    return {
        str(r.movie_id): r
        for r in Rating.objects.filter(user_id=user_id).select_related("movie")
    }


def index(request):
    _ensure_seed_movies()
    return render(request, "recommendations/index.html")


@require_GET
def api_status(request):
    _ensure_seed_movies()
    return JsonResponse({
        "movies_count": Movie.objects.count(),
        "ratings_count": Rating.objects.count(),
        "tmdb_configured": bool(os.getenv("TMDB_API_KEY", "").strip()),
        "has_posters": Movie.objects.exclude(poster_url="").count(),
    })


@csrf_exempt
@require_POST
def register_user(request):
    _ensure_seed_movies()
    data = json.loads(request.body or "{}")
    username = (data.get("username") or "").strip()
    email = (data.get("email") or "").strip()
    password = data.get("password") or ""

    if not username or not email or not password:
        return JsonResponse({"error": "Username, email, and password are required."}, status=400)

    if AppUser.objects.filter(username=username).exists() or AppUser.objects.filter(email=email).exists():
        return JsonResponse({"error": "Username or email already registered."}, status=400)

    user = AppUser(username=username, email=email)
    user.set_password(password)
    user.save()
    request.session["user_id"] = str(user.id)

    return JsonResponse({"user_id": str(user.id), "username": user.username})


@csrf_exempt
@require_POST
def login_user(request):
    _ensure_seed_movies()
    data = json.loads(request.body or "{}")
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""

    try:
        user = AppUser.objects.get(username=username)
    except AppUser.DoesNotExist:
        return JsonResponse({"error": "Invalid credentials."}, status=401)

    if not user.check_password(password):
        return JsonResponse({"error": "Invalid credentials."}, status=401)

    request.session["user_id"] = str(user.id)
    return JsonResponse({"user_id": str(user.id), "username": user.username})


@csrf_exempt
@require_POST
def guest_login(request):
    _ensure_seed_movies()
    user, created = AppUser.objects.get_or_create(
        username="guest_viewer",
        defaults={"email": "guest@cinepulse.local"},
    )
    if created:
        user.set_password("guest_demo_pass_2026")
        user.save()
    request.session["user_id"] = str(user.id)
    return JsonResponse({"user_id": str(user.id), "username": user.username})


@require_GET
def home_feed(request):
    _ensure_seed_movies()
    user_id = request.user_id
    rating_map = _get_user_rating_map(user_id)
    user_ratings = list(rating_map.values())

    def ser(qs_list):
        out = []
        for m in qs_list:
            ur = rating_map.get(str(m.id))
            out.append(serialize_movie(
                m,
                user_rating=ur.rating if ur else None,
                watched=ur.watched if ur else False,
                in_watchlist=ur.in_watchlist if ur else False,
            ))
        return out

    recommended = predict_hybrid(user_ratings, top_n=12)
    trending = ser(Movie.objects.all().order_by("-popularity", "-vote_average", "-release_year")[:14])
    top_rated = ser(Movie.objects.all().order_by("-vote_average", "-vote_count")[:14])
    new_releases = ser(Movie.objects.all().order_by("-release_year", "-popularity")[:14])
    watchlist = [
        serialize_movie(
            r.movie,
            user_rating=r.rating,
            watched=r.watched,
            in_watchlist=True,
        )
        for r in user_ratings if r.in_watchlist
    ]

    # Pick the best widescreen hero movie (prefers movies with backdrop_url)
    hero_candidates = list(Movie.objects.exclude(backdrop_url="").order_by("-popularity", "-vote_average")[:5])
    if hero_candidates:
        hero_movie = hero_candidates[0]
        hr = rating_map.get(str(hero_movie.id))
        hero = serialize_movie(
            hero_movie,
            user_rating=hr.rating if hr else None,
            watched=hr.watched if hr else False,
            in_watchlist=hr.in_watchlist if hr else False,
        )
    else:
        hero = recommended[0] if recommended else (trending[0] if trending else None)

    # Extract distinct genres for filter chips and rows
    all_genres = set()
    for g_str in Movie.objects.values_list("genres", flat=True):
        if g_str:
            for g in g_str.split(","):
                clean = g.strip()
                if clean:
                    all_genres.add(clean)

    genre_rows = []
    for target_genre in ["Sci-Fi", "Science Fiction", "Action", "Drama", "Thriller", "Comedy", "Animation", "Mystery"]:
        if target_genre in all_genres:
            matches = list(Movie.objects.filter(genres__icontains=target_genre).order_by("-popularity", "-vote_average")[:12])
            if len(matches) >= 3:
                genre_rows.append({"genre": target_genre, "movies": ser(matches)})

    return JsonResponse({
        "hero": hero,
        "recommended": recommended,
        "trending": trending,
        "top_rated": top_rated,
        "new_releases": new_releases,
        "watchlist": watchlist,
        "genre_rows": genre_rows[:4],
        "genres": sorted(all_genres),
        "stats": {
            "total_movies": Movie.objects.count(),
            "rated_count": sum(1 for r in user_ratings if r.rating is not None),
            "watchlist_count": len(watchlist),
            "tmdb_configured": bool(os.getenv("TMDB_API_KEY", "").strip()),
        },
    })


@require_GET
def list_movies(request):
    _ensure_seed_movies()
    query = (request.GET.get("q") or "").strip()
    genre = (request.GET.get("genre") or "").strip()
    sort_by = (request.GET.get("sort") or "popular").strip()
    page_num = int(request.GET.get("page") or 1)

    qs = Movie.objects.all()
    if query:
        qs = qs.filter(Q(title__icontains=query) | Q(genres__icontains=query) | Q(overview__icontains=query))
    if genre and genre.lower() != "all":
        qs = qs.filter(genres__icontains=genre)

    sort_map = {
        "popular": ("-popularity", "-vote_average", "-release_year"),
        "rating": ("-vote_average", "-vote_count"),
        "year": ("-release_year", "-popularity"),
        "title": ("title",),
    }
    qs = qs.order_by(*sort_map.get(sort_by, sort_map["popular"]))

    paginator = Paginator(qs, 24)
    page_obj = paginator.get_page(page_num)

    page_movie_ids = [m.id for m in page_obj.object_list]
    user_ratings = {
        r.movie_id: r
        for r in Rating.objects.filter(user_id=request.user_id, movie_id__in=page_movie_ids)
    }

    movies_data = []
    for m in page_obj.object_list:
        r = user_ratings.get(m.id)
        movies_data.append(
            serialize_movie(
                m,
                user_rating=r.rating if r else None,
                watched=r.watched if r else False,
                in_watchlist=r.in_watchlist if r else False,
            )
        )

    return JsonResponse({
        "movies": movies_data,
        "page": page_obj.number,
        "total_pages": paginator.num_pages,
        "total_movies": paginator.count,
        "has_next": page_obj.has_next(),
        "has_prev": page_obj.has_previous(),
    })


@require_GET
def movie_detail(request, movie_id):
    try:
        movie = Movie.objects.get(id=movie_id)
    except Movie.DoesNotExist:
        return JsonResponse({"error": "Movie not found."}, status=404)

    rating_map = _get_user_rating_map(request.user_id)
    ur = rating_map.get(str(movie.id))
    similar = get_similar_movies(str(movie.id), top_n=8, rating_map=rating_map)

    return JsonResponse({
        "movie": serialize_movie(
            movie,
            user_rating=ur.rating if ur else None,
            watched=ur.watched if ur else False,
            in_watchlist=ur.in_watchlist if ur else False,
        ),
        "similar": similar,
    })


@csrf_exempt
@require_POST
def rate_movie(request):
    data = json.loads(request.body or "{}")
    movie_id = data.get("movie_id")
    rating_val = data.get("rating")
    watched = bool(data.get("watched", True))

    try:
        movie = Movie.objects.get(id=movie_id)
    except Movie.DoesNotExist:
        return JsonResponse({"error": "Movie not found."}, status=404)

    obj, _ = Rating.objects.get_or_create(user_id=request.user_id, movie=movie)
    if rating_val is not None and rating_val != "":
        obj.rating = max(1.0, min(5.0, float(rating_val)))
    obj.watched = watched
    obj.save()

    cache.delete(f"recs:{request.user_id}")
    return JsonResponse({"status": "saved", "rating": obj.rating, "watched": obj.watched, "in_watchlist": obj.in_watchlist})


@csrf_exempt
@require_POST
def toggle_watchlist(request):
    data = json.loads(request.body or "{}")
    movie_id = data.get("movie_id")

    try:
        movie = Movie.objects.get(id=movie_id)
    except Movie.DoesNotExist:
        return JsonResponse({"error": "Movie not found."}, status=404)

    obj, _ = Rating.objects.get_or_create(user_id=request.user_id, movie=movie)
    obj.in_watchlist = not obj.in_watchlist
    obj.save()

    return JsonResponse({"status": "ok", "in_watchlist": obj.in_watchlist})


@require_GET
def get_recommendations(request):
    user_id = request.user_id
    cache_key = f"recs:{user_id}"
    cached = cache.get(cache_key)
    if cached:
        return JsonResponse(cached)

    user_ratings = list(Rating.objects.filter(user_id=user_id).select_related("movie"))
    results = predict_hybrid(user_ratings, top_n=12)

    payload = {
        "user_id": str(user_id),
        "engine": "hybrid_truncated_svd_tfidf_cosine",
        "results": results,
    }
    cache.set(cache_key, payload, timeout=300)
    return JsonResponse(payload)


@csrf_exempt
@require_POST
def retrain_model_view(request):
    result = train_hybrid_model()
    return JsonResponse(result)


@csrf_exempt
@require_POST
def import_tmdb_view(request):
    data = json.loads(request.body or "{}")
    api_key = (data.get("api_key") or "").strip() or None
    category = (data.get("category") or "trending").strip()
    pages = int(data.get("pages") or 2)

    try:
        result = import_tmdb_movies(api_key=api_key, category=category, pages=pages, retrain=True)
        return JsonResponse(result)
    except Exception as exc:
        return JsonResponse({"error": str(exc)}, status=400)
