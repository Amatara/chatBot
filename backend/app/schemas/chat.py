"""Схемы сообщений чата и состояния сессии."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from .symptoms import DetectedSymptom


class ChatMessage(BaseModel):
    """Одно сообщение истории диалога."""

    role: Literal["user", "assistant", "system"]
    content: str
    message_id: Optional[str] = None


class SessionState(BaseModel):
    """Временное состояние сессии диалога (in-memory хранилище)."""

    session_id: str
    history: list[ChatMessage] = Field(default_factory=list)
    accumulated_symptoms: dict[str, DetectedSymptom] = Field(default_factory=dict)
    processed_message_ids: set[str] = Field(default_factory=set)
    emergency_mode: bool = False
    danger_type: Optional[str] = None
    danger_subject: str = "user"
    fever_high_seen: bool = False
    fever_duration_days_max: Optional[int] = None
    onset_speed: Optional[str] = None
    symptom_duration_days_max: Optional[int] = None
    age_years: Optional[int] = None
    pregnancy: Optional[bool] = None
    chronic_conditions: list[str] = Field(default_factory=list)
    immunocompromised: bool = False
    # Темы вопросов, уже заданных на прошлых ходах. Явное состояние, а не
    # поиск по истории: не зависит от её усечения.
    asked_question_topics: set[str] = Field(default_factory=set)
    # Ходы, на которых LLM вернула валидный анализ; backstop «не продлевать
    # uncertain» считается только по ним.
    llm_turn_count: int = 0
    created_at: float = 0.0
    updated_at: float = 0.0
    extra: dict[str, Any] = Field(default_factory=dict)
