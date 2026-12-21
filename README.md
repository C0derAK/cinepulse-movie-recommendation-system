# CinePulse — Netflix/Hotstar-Style Hybrid Movie Recommendation Platform

A professional full-stack movie streaming & discovery platform built with **Django**, **Scikit-Learn (TF-IDF Cosine Similarity + TruncatedSVD)**, **PostgreSQL/SQLite**, and live **TMDB HD Movie Import** (trending, popular, top rated, and now playing movies with HD posters and widescreen backdrops — no CSV required!).

---

## Key Upgrades in This Version
* **Netflix / JioHotstar / TMDB-Style Dark UI:** Full-bleed widescreen hero spotlight, glassmorphic sticky navbar, horizontal scrollable carousels with hover arrows, match percentage pills (`96% Match`), star ratings, and responsive mobile design.
* **Live TMDB Import (UI + CLI):** Pull real modern movies with **HD posters (`w500`)** and **16:9 backdrops (`w1280`)** directly from TMDB via the **⚡ TMDB Sync** button inside the app or via `python manage.py import_tmdb`.
* **Cinematic Movie Detail Modal:** View full plot overview, rating, language, **5-star rating picker**, **+ My List (Watchlist)** toggle, **Mark Watched**, and **More Like This** recommendations powered by the live ML engine.
* **One-Click Guest Demo Login:** Visitors and recruiters can explore the full platform immediately without registering.

---

## Quick Start (Windows PowerShell)

```powershell
cd movie_recs
python -m venv venv
.env\Scripts\Activate.ps1
pip install -r requirements.txt

# Copy .env.example to .env (optional: add TMDB_API_KEY)
copy .env.example .env

python manage.py makemigrations recommendations
python manage.py migrate
python manage.py train_model
python manage.py runserver
```

Open **http://127.0.0.1:8000** in your browser and click **Continue as Guest Demo →** (or create an account).

---

## Pull Real Modern Movies with HD Posters from TMDB (No CSV Needed!)

1. Get a free **TMDB v3 API Key** at **themoviedb.org** (Settings → API).
2. Add `TMDB_API_KEY=your_key_here` to `.env` (or paste it directly into the **⚡ TMDB Sync** popup inside the web UI).
3. Run from the terminal (or click **Import HD Movies & Retrain AI** inside the UI):
   ```powershell
   # Import Trending + Popular + Top Rated + Now Playing (40 movies per category)
   python manage.py import_tmdb --category all --pages 2

   # Or import only Trending This Week (60 movies)
   python manage.py import_tmdb --category trending --pages 3
   ```

The importer automatically fetches HD posters, widescreen backdrops, genres, ratings, and overviews, and **retrains the Hybrid ML model** immediately afterward.
