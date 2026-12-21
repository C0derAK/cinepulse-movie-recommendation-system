from pathlib import Path
import threading
import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from django.conf import settings
from django.core.cache import cache

from .models import Movie, Rating

ARTIFACT_DIR = Path(settings.BASE_DIR) / "ml_artifacts"
MODEL_PATH = ARTIFACT_DIR / "hybrid_svd_tfidf.joblib"
_MODEL_MEMORY_CACHE = None
_TRAIN_LOCK = threading.Lock()


def serialize_movie(m: Movie, score=None, user_rating=None, watched=False, in_watchlist=False) -> dict:
    match_pct = None
    if score is not None:
        # Smooth sigmoid-like mapping to a realistic 62% - 99% Match badge
        norm = 1.0 / (1.0 + np.exp(-float(score) * 2.2))
        match_pct = int(round(60 + norm * 38))
    elif m.vote_average:
        match_pct = int(round(min(98, max(65, m.vote_average * 10))))

    return {
        "id": str(m.id),
        "tmdb_id": m.tmdb_id,
        "title": m.title,
        "genres": m.genres or "",
        "overview": m.overview or "",
        "release_year": m.release_year,
        "poster_url": m.poster_url or "",
        "backdrop_url": m.backdrop_url or "",
        "vote_average": round(float(m.vote_average or 0.0), 1),
        "vote_count": int(m.vote_count or 0),
        "popularity": round(float(m.popularity or 0.0), 2),
        "original_language": (m.original_language or "en").upper(),
        "match_score": round(float(score), 4) if score is not None else None,
        "match_pct": match_pct,
        "user_rating": user_rating,
        "watched": watched,
        "in_watchlist": in_watchlist,
    }


def train_hybrid_model(n_components: int = 24) -> dict:
    """
    Trains:
      1. Content TF-IDF matrix (for cosine similarity on titles/genres/overviews)
      2. TruncatedSVD latent embeddings (for collaborative filtering across users)
    """
    global _MODEL_MEMORY_CACHE

    with _TRAIN_LOCK:
        movies = list(Movie.objects.all().order_by("id"))
        if not movies:
            return {"status": "skipped", "reason": "No movies available"}

        movie_ids = [str(m.id) for m in movies]
        id_to_idx = {mid: i for i, mid in enumerate(movie_ids)}

        # 1. Content TF-IDF Vectors (double-weight genres for crisp similarity)
        corpus = [
            f"{m.title} {(m.genres or '').replace(',', ' ')} {(m.genres or '').replace(',', ' ')} {m.overview or ''}"
            for m in movies
        ]
        vectorizer = TfidfVectorizer(max_features=4000, stop_words="english", ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform(corpus)

        # 2. Collaborative Matrix Factorization via TruncatedSVD
        ratings = list(
            Rating.objects.exclude(rating__isnull=True).values_list("movie_id", "user_id", "rating")
        )
        svd_item_factors = None

        if ratings:
            unique_users = sorted({str(u) for _, u, _ in ratings})
            user_to_idx = {uid: i for i, uid in enumerate(unique_users)}

            rows, cols, vals = [], [], []
            for m_id, u_id, score in ratings:
                m_idx = id_to_idx.get(str(m_id))
                u_idx = user_to_idx.get(str(u_id))
                if m_idx is not None and u_idx is not None:
                    rows.append(m_idx)
                    cols.append(u_idx)
                    vals.append(float(score) - 3.0)

            n_movies = len(movies)
            n_users = len(unique_users)
            max_k = min(n_components, n_movies - 1, n_users - 1)

            if max_k >= 2 and len(vals) >= 5:
                sparse_ui = csr_matrix((vals, (rows, cols)), shape=(n_movies, n_users), dtype=np.float32)
                svd = TruncatedSVD(n_components=max_k, random_state=42)
                svd_item_factors = svd.fit_transform(sparse_ui)

        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        artifact = {
            "movie_ids": movie_ids,
            "id_to_idx": id_to_idx,
            "tfidf_matrix": tfidf_matrix,
            "svd_item_factors": svd_item_factors,
            "movies_count": len(movies),
            "ratings_count": len(ratings),
        }
        joblib.dump(artifact, MODEL_PATH)
        _MODEL_MEMORY_CACHE = artifact
        cache.clear()

        return {
            "status": "trained",
            "movies_count": len(movies),
            "ratings_count": len(ratings),
            "svd_enabled": svd_item_factors is not None,
        }


def get_artifact():
    global _MODEL_MEMORY_CACHE
    if _MODEL_MEMORY_CACHE is not None:
        return _MODEL_MEMORY_CACHE
    if not MODEL_PATH.exists():
        train_hybrid_model()
    if MODEL_PATH.exists():
        _MODEL_MEMORY_CACHE = joblib.load(MODEL_PATH)
    return _MODEL_MEMORY_CACHE


def predict_hybrid(user_ratings: list, top_n: int = 12) -> list[dict]:
    artifact = get_artifact()
    if not artifact:
        return []

    id_to_idx = artifact["id_to_idx"]
    tfidf_matrix = artifact["tfidf_matrix"]
    svd_factors = artifact["svd_item_factors"]
    num_movies = len(id_to_idx)

    rating_map = {str(r.movie_id): r for r in user_ratings}
    watched_ids = set()
    liked_indices = []
    liked_weights = []

    for r in user_ratings:
        mid = str(r.movie_id)
        if r.watched:
            watched_ids.add(mid)
        if r.rating is not None and mid in id_to_idx:
            liked_indices.append(id_to_idx[mid])
            liked_weights.append(float(r.rating) - 2.8)

    final_scores = np.zeros(num_movies, dtype=np.float64)

    if liked_indices:
        weights = np.array(liked_weights, dtype=np.float64)
        content_sim = cosine_similarity(tfidf_matrix[liked_indices], tfidf_matrix)
        content_scores = weights @ content_sim

        if svd_factors is not None:
            svd_sim = cosine_similarity(svd_factors[liked_indices], svd_factors)
            svd_scores = weights @ svd_sim
            final_scores = 0.55 * content_scores + 0.45 * svd_scores
        else:
            final_scores = content_scores

    movies_by_id = {str(m.id): m for m in Movie.objects.all()}
    candidates = []

    for mid, idx in id_to_idx.items():
        if mid in watched_ids or mid not in movies_by_id:
            continue
        m = movies_by_id[mid]
        boost = (m.vote_average or 0.0) * 0.02 if not liked_indices else 0.0
        candidates.append((float(final_scores[idx]) + boost, m))

    if not candidates:
        for mid, idx in id_to_idx.items():
            if mid in movies_by_id:
                candidates.append((float(final_scores[idx]), movies_by_id[mid]))

    candidates.sort(key=lambda item: (-item[0], -(item[1].popularity or 0), -(item[1].vote_average or 0), item[1].title))

    results = []
    for score, m in candidates[:top_n]:
        ur = rating_map.get(str(m.id))
        results.append(
            serialize_movie(
                m,
                score=score if liked_indices else None,
                user_rating=ur.rating if ur else None,
                watched=ur.watched if ur else False,
                in_watchlist=ur.in_watchlist if ur else False,
            )
        )
    return results


def get_similar_movies(movie_id: str, top_n: int = 8, rating_map: dict | None = None) -> list[dict]:
    artifact = get_artifact()
    if not artifact:
        return []

    id_to_idx = artifact["id_to_idx"]
    target_idx = id_to_idx.get(str(movie_id))
    if target_idx is None:
        return []

    tfidf_matrix = artifact["tfidf_matrix"]
    svd_factors = artifact["svd_item_factors"]

    content_sim = cosine_similarity(tfidf_matrix[target_idx : target_idx + 1], tfidf_matrix).ravel()
    if svd_factors is not None:
        svd_sim = cosine_similarity(svd_factors[target_idx : target_idx + 1], svd_factors).ravel()
        sims = 0.65 * content_sim + 0.35 * svd_sim
    else:
        sims = content_sim

    movies_by_id = {str(m.id): m for m in Movie.objects.all()}
    candidates = []
    for mid, idx in id_to_idx.items():
        if mid == str(movie_id) or mid not in movies_by_id:
            continue
        candidates.append((float(sims[idx]), movies_by_id[mid]))

    candidates.sort(key=lambda item: (-item[0], -(item[1].vote_average or 0)))
    rating_map = rating_map or {}

    results = []
    for score, m in candidates[:top_n]:
        ur = rating_map.get(str(m.id))
        results.append(
            serialize_movie(
                m,
                score=score,
                user_rating=ur.rating if ur else None,
                watched=ur.watched if ur else False,
                in_watchlist=ur.in_watchlist if ur else False,
            )
        )
    return results
