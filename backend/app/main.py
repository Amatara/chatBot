"""Точка входа FastAPI-приложения.

Бизнес-логика вынесена в services/, API — в api/. Здесь только сборка
приложения и DI через app.state.
"""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api import health, websocket
from .config import Settings, get_settings
from .services.conversation_manager import ConversationManager
from .services.danger_checker import DangerChecker
from .services.llm_service import LLMService
from .services.nlp_parser import NLPParser
from .services.symptom_extractor import SymptomExtractor


def create_app(
    settings: Optional[Settings] = None,
    llm_service: Optional[LLMService] = None,
) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="Грипп — ИИ-помощник", version="1.0.0")
    app.state.settings = settings
    app.state.conversation_manager = ConversationManager(settings)
    app.state.nlp_parser = NLPParser(settings)
    app.state.danger_checker = DangerChecker(settings)
    app.state.symptom_extractor = SymptomExtractor()
    app.state.llm_service = llm_service or LLMService(settings)

    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()] or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(websocket.router)
    return app


app = create_app()
