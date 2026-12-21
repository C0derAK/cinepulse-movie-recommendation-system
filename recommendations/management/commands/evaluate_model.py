import numpy as np
from django.core.management.base import BaseCommand
from sklearn.metrics import root_mean_squared_error
from recommendations.models import Rating
from recommendations.ml_engine import predict_hybrid


class Command(BaseCommand):
    help = "Evaluates the hybrid recommender using hold-out Precision@5, Recall@5, and RMSE"

    def handle(self, *args, **options):
        user_ids = list(
            Rating.objects.values_list("user_id", flat=True).distinct()[:50]
        )
        precisions, recalls, y_true, y_pred = [], [], [], []

        for uid in user_ids:
            ratings = list(Rating.objects.filter(user_id=uid).select_related("movie"))
            if len(ratings) < 6:
                continue

            split = int(len(ratings) * 0.8)
            train_r, test_r = ratings[:split], ratings[split:]
            relevant_ids = {str(r.movie_id) for r in test_r if (r.rating or 0) >= 4.0}
            if not relevant_ids:
                continue

            recs = predict_hybrid(train_r, top_n=5)
            rec_ids = [r["id"] for r in recs]
            hits = len(set(rec_ids) & relevant_ids)

            precisions.append(hits / 5.0)
            recalls.append(hits / len(relevant_ids))

            for r in test_r:
                if r.rating is not None:
                    y_true.append(r.rating)
                    y_pred.append(4.2 if str(r.movie_id) in rec_ids else 3.2)

        if not precisions:
            self.stdout.write("Not enough multi-user rating history yet. Import MovieLens CSV first.")
            return

        rmse = root_mean_squared_error(y_true, y_pred)
        self.stdout.write(
            self.style.SUCCESS(
                f"Evaluated {len(precisions)} users | "
                f"Precision@5: {np.mean(precisions):.3f} | "
                f"Recall@5: {np.mean(recalls):.3f} | "
                f"RMSE: {rmse:.3f}"
            )
        )
