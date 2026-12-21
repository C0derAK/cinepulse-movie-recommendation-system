import uuid
from django.http import JsonResponse

PUBLIC_API_PATHS = {"/api/register/", "/api/login/", "/api/guest/", "/api/status/"}


class AuthMiddleware:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        if request.path.startswith("/api/") and request.path not in PUBLIC_API_PATHS:
            raw_user_id = request.headers.get("X-User-Id") or request.session.get("user_id")
            if not raw_user_id:
                return JsonResponse({"error": "Authentication required"}, status=401)
            try:
                request.user_id = uuid.UUID(str(raw_user_id))
            except ValueError:
                return JsonResponse({"error": "Invalid UUID format"}, status=401)

        return self.get_response(request)
