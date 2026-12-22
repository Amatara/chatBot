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
    # Накопленные признаки: concept -> последнее значимое обнаружение.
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
    # Темы вопросов, уже фактически заданных пользователю на прошлых ходах
    # (ключи таблицы тем в response_generator). Явное состояние, а не
    # только поиск по истории: не зависит от усечения истории.
    asked_question_topics: set[str] = Field(default_factory=set)
    # Число ходов, на которых LLM вернула валидный анализ. Backstop
    # «не продлевать uncertain» считается только по ним, а не по всем
    # сообщениям пользователя (уточнения и недоступность LLM не ход LLM).
    llm_turn_count: int = 0
    created_at: float = 0.0
    updated_at: float = 0.0
    extra: dict[str, Any] = Field(default_factory=dict)
