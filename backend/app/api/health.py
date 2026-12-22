"""Вспомогательный REST endpoint проверки доступности."""

from fastapi import APIRouter, Request

from ..services.response_generator import EMERGENCY_NUMBERS

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
async def health(request: Request) -> dict:
    settings = request.app.state.settings
    return {
        "status": "ok",
        "llm_provider": settings.effective_llm_provider,
        "llm_model": settings.llm_model,
        "nlp_mode": settings.nlp_mode,
        "emergency_numbers": EMERGENCY_NUMBERS,
    }
