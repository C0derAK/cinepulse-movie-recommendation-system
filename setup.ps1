param(
    [string]$MoviesCsv = "",
    [string]$RatingsCsv = "",
    [int]$MaxRatings = 25000
)

Write-Host "=== 1. Creating Virtual Environment & Installing Dependencies ===" -ForegroundColor Cyan
if (-not (Test-Path "venv")) {
    python -m venv venv
}
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

Write-Host "=== 2. Running Database Migrations & Static Collection ===" -ForegroundColor Cyan
python manage.py makemigrations recommendations
python manage.py migrate
python manage.py collectstatic --noinput

if ($MoviesCsv -ne "" -and $RatingsCsv -ne "") {
    Write-Host "=== 3. Importing MovieLens Dataset ===" -ForegroundColor Cyan
    python manage.py import_movielens --movies $MoviesCsv --ratings $RatingsCsv --max-ratings $MaxRatings
}

Write-Host "=== 4. Fetching TMDB Posters (if TMDB_API_KEY is set) & Training ML Model ===" -ForegroundColor Cyan
python manage.py fetch_posters --limit 100
python manage.py train_model
python manage.py evaluate_model

Write-Host "=== Setup Complete! Start server with: python manage.py runserver 8000 ===" -ForegroundColor Green
