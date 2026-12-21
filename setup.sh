#!/usr/bin/env bash
set -e

MOVIES_CSV="${1:-}"
RATINGS_CSV="${2:-}"
MAX_RATINGS="${3:-25000}"

echo "=== 1. Setting up Python virtual environment ==="
if [ ! -d "venv" ]; then
  python3.11 -m venv venv || python3 -m venv venv
fi
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

echo "=== 2. Applying migrations & collecting static files ==="
python manage.py makemigrations recommendations
python manage.py migrate
python manage.py collectstatic --noinput

if [ -n "$MOVIES_CSV" ] && [ -n "$RATINGS_CSV" ]; then
  echo "=== 3. Importing MovieLens CSV dataset ==="
  python manage.py import_movielens --movies "$MOVIES_CSV" --ratings "$RATINGS_CSV" --max-ratings "$MAX_RATINGS"
fi

echo "=== 4. Fetching TMDB posters & training Hybrid ML model ==="
python manage.py fetch_posters --limit 100
python manage.py train_model
python manage.py evaluate_model

echo "=== Setup Complete! ==="
