"""Single source of truth for Gemini model defaults, fallback chains, and API error classification."""

from __future__ import annotations

DEFAULT_GEMINI_MODEL: str = "gemini-3.5-flash-lite"

GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-3-flash",
    "gemini-3.6-flash",
)

GEMINI_MODEL_CHOICES: tuple[str, ...] = GEMINI_FALLBACK_MODELS


class GeminiAPIError(RuntimeError):
    """Raised when Gemini authentication fails (401/403) or all fallback models fail."""

    def __init__(self, error_kind: str, detail: str = "") -> None:
        self.error_kind = str(error_kind or "models_failed").strip().lower()
        self.detail = str(detail or "").strip()
        super().__init__(self.detail or f"Gemini API error ({self.error_kind})")

    @property
    def locale_key(self) -> str:
        if self.error_kind in ("auth", "missing_key"):
            return "error_gemini_auth"
        if self.error_kind == "quota":
            return "error_gemini_quota"
        return "error_gemini_all_failed"


def build_gemini_candidate_models(preferred_model: str | None = None) -> list[str]:
    """Return deduplicated ordered model list: user-preferred model first, then fallback chain."""
    candidates: list[str] = []
    pref = str(preferred_model or "").strip()
    for model_id in (pref, *GEMINI_FALLBACK_MODELS):
        if model_id and model_id not in candidates:
            candidates.append(model_id)
    return candidates


def is_gemini_auth_error(err: Exception) -> bool:
    """Return True if exception represents an invalid/unauthorized API key (401/403)."""
    code = getattr(err, "code", None)
    if code in {401, 403}:
        return True
    low = str(err).lower()
    return any(
        tok in low
        for tok in (
            "api key not valid",
            "api_key_invalid",
            "invalid api key",
            "permission_denied",
            "unauthenticated",
            "unauthorized",
            "401",
            "403",
        )
    )


def is_gemini_quota_error(err: Exception) -> bool:
    """Return True if exception represents a 429 rate-limit / quota exhaustion error."""
    code = getattr(err, "code", None)
    if code == 429:
        return True
    low = str(err).lower()
    return "quota" in low or "resource_exhausted" in low or "rate limit" in low


def is_gemini_model_unavailable_error(err: Exception) -> bool:
    """Return True if exception indicates model not found / unsupported on this account (400/404)."""
    code = getattr(err, "code", None)
    if code in {400, 404}:
        return True
    low = str(err).lower()
    return any(
        tok in low
        for tok in (
            "not found",
            "no longer available",
            "is not supported",
            "does not exist",
        )
    )
