import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

from recommendations.ml_engine import train_hybrid_model
from recommendations.models import Movie

TMDB_API_BASE = "https://api.themoviedb.org/3"
TMDB_POSTER_BASE = "https://image.tmdb.org/t/p/w500"
TMDB_BACKDROP_BASE = "https://image.tmdb.org/t/p/w1280"

CATEGORY_ENDPOINTS = {
    "trending": "/trending/movie/week",
    "popular": "/movie/popular",
    "top_rated": "/movie/top_rated",
    "now_playing": "/movie/now_playing",
}


def _tmdb_get(endpoint: str, api_key: str, params: dict | None = None, retries: int = 4) -> dict:
    query = {"api_key": api_key, "language": "en-US"}
    if params:
        query.update(params)

    url = f"{TMDB_API_BASE}{endpoint}?{urllib.parse.urlencode(query)}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "CinePulse-MovieRecommender/1.0",
            "Accept": "application/json",
            "Connection": "close",
        },
    )

    last_error = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # Fail fast on bad API key or client errors (except 429 rate limit)
            if exc.code == 401:
                raise ValueError("Invalid TMDB API key (HTTP 401). Please verify your TMDB v3 key.") from exc
            if exc.code == 429:
                wait = int(exc.headers.get("Retry-After", 2 ** attempt))
                time.sleep(min(wait, 15))
                last_error = exc
                continue
            if 400 <= exc.code < 500:
                raise
            last_error = exc
        except (urllib.error.URLError, ConnectionResetError, TimeoutError, OSError) as exc:
            last_error = exc

        if attempt < retries - 1:
            time.sleep(2 ** attempt)

    raise RuntimeError(
        f"Could not reach TMDB ({endpoint}) after {retries} attempts: {last_error}. "
        "If you see WinError 10054, try switching to a mobile hotspot or changing DNS to 1.1.1.1 / 8.8.8.8."
    ) from last_error


def import_tmdb_movies(api_key: str | None = None, category: str = "all", pages: int = 2, retrain: bool = True) -> dict:
    key = (api_key or os.getenv("TMDB_API_KEY", "")).strip()
    if not key:
        raise ValueError("TMDB_API_KEY is required. Add it to your .env file or paste it in the TMDB Sync dialog.")

    pages = max(1, min(10, int(pages)))

    if category == "all":
        endpoints = list(CATEGORY_ENDPOINTS.values())
    elif category in CATEGORY_ENDPOINTS:
        endpoints = [CATEGORY_ENDPOINTS[category]]
    else:
        raise ValueError(
            f"Invalid category '{category}'. Use: trending, popular, top_rated, now_playing, or all."
        )

    # Fetch genre dictionary
    genre_data = _tmdb_get("/genre/movie/list", key)
    genre_map = {g["id"]: g["name"] for g in genre_data.get("genres", [])}

    created = 0
    updated = 0
    skipped_pages = 0
    seen_tmdb_ids = set()

    for endpoint in endpoints:
        for page in range(1, pages + 1):
            try:
                data = _tmdb_get(endpoint, key, {"page": page})
            except Exception as exc:
                skipped_pages += 1
                print(f"[TMDB] Skipped {endpoint} page {page}: {exc}")
                continue

            for item in data.get("results", []):
                tmdb_id = item.get("id")
                title = (item.get("title") or "").strip()
                if not tmdb_id or not title or tmdb_id in seen_tmdb_ids:
                    continue
                seen_tmdb_ids.add(tmdb_id)

                genre_names = [genre_map.get(gid, "") for gid in item.get("genre_ids", []) if genre_map.get(gid)]
                genres_str = ",".join(genre_names)[:255]

                release_date = item.get("release_date") or ""
                release_year = int(release_date[:4]) if len(release_date) >= 4 and release_date[:4].isdigit() else None

                poster_path = item.get("poster_path")
                backdrop_path = item.get("backdrop_path")
                poster_url = f"{TMDB_POSTER_BASE}{poster_path}" if poster_path else ""
                backdrop_url = f"{TMDB_BACKDROP_BASE}{backdrop_path}" if backdrop_path else ""

                defaults = {
                    "title": title[:255],
                    "genres": genres_str,
                    "overview": (item.get("overview") or "").strip(),
                    "release_year": release_year,
                    "vote_average": float(item.get("vote_average") or 0.0),
                    "vote_count": int(item.get("vote_count") or 0),
                    "popularity": float(item.get("popularity") or 0.0),
                    "original_language": (item.get("original_language") or "en")[:12],
                }
                if poster_url:
                    defaults["poster_url"] = poster_url
                if backdrop_url:
                    defaults["backdrop_url"] = backdrop_url

                existing = Movie.objects.filter(tmdb_id=tmdb_id).first()
                if not existing:
                    # Fallback match by title + year to enrich seed movies instead of duplicating
                    existing = Movie.objects.filter(title__iexact=title, release_year=release_year).first()

                if existing:
                    existing.tmdb_id = tmdb_id
                    for field, val in defaults.items():
                        setattr(existing, field, val)
                    existing.save()
                    updated += 1
                else:
                    Movie.objects.create(tmdb_id=tmdb_id, **defaults)
                    created += 1

    train_result = None
    if retrain:
        train_result = train_hybrid_model()

    return {
        "status": "ok",
        "created": created,
        "updated": updated,
        "skipped_pages": skipped_pages,
        "total_movies": Movie.objects.count(),
        "model": train_result,
    }
