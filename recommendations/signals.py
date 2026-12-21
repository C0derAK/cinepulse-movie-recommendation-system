import threading
from django.core.cache import cache
from django.db.models.signals import post_save
from django.dispatch import receiver

from .models import Rating
from .ml_engine import train_hybrid_model

RETRAIN_EVERY_N_RATINGS = 10
_NEW_RATINGS_COUNTER = 0
_COUNTER_LOCK = threading.Lock()


@receiver(post_save, sender=Rating)
def trigger_background_retrain(sender, instance, **kwargs):
    global _NEW_RATINGS_COUNTER

    cache.delete(f"recs:{instance.user_id}")

    should_retrain = False
    with _COUNTER_LOCK:
        _NEW_RATINGS_COUNTER += 1
        if _NEW_RATINGS_COUNTER >= RETRAIN_EVERY_N_RATINGS:
            _NEW_RATINGS_COUNTER = 0
            should_retrain = True

    if should_retrain:
        thread = threading.Thread(target=train_hybrid_model, daemon=True)
        thread.start()
