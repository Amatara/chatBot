"""Pydantic-схемы входящих и исходящих WebSocket-событий."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


# --- Входящие ---


class UserMessage(BaseModel):
    type: Literal["user_message"] = "user_message"
    message_id: str = Field(..., min_length=1, max_length=128)
    # Без max_length: ограничение длины применяется в обработчике ПОСЛЕ
    # Danger Checker, чтобы опасное сообщение не терялось из-за длины.
    message: str = Field(..., min_length=1)


class ResetMessage(BaseModel):
    type: Literal["reset"] = "reset"


class ResyncMessage(BaseModel):
    type: Literal["resync"] = "resync"


IncomingEvent = UserMessage | ResetMessage | ResyncMessage


# --- Исходящие ---


class ProcessingEvent(BaseModel):
    type: Literal["processing"] = "processing"
    message_id: Optional[str] = None


class AssistantMessage(BaseModel):
    type: Literal["assistant_message"] = "assistant_message"
    message_id: Optional[str] = None
    reply: str
    classification: Optional[Literal["flu_like", "not_flu_like", "uncertain"]] = None
    danger_detected: bool = False
    recommendation: Optional[Literal["in_person_doctor_visit", "urgent_medical_help"]] = None
    conversation_finished: bool = False
    llm_unavailable: bool = False


class AssistantDelta(BaseModel):
    type: Literal["assistant_delta"] = "assistant_delta"
    message_id: Optional[str] = None
    delta: str


class ClarificationRequired(BaseModel):
    type: Literal["clarification_required"] = "clarification_required"
    message_id: Optional[str] = None
    reply: str
    safety_state: Literal["clarification_required"] = "clarification_required"


class SafetyAlert(BaseModel):
    type: Literal["safety_alert"] = "safety_alert"
    message_id: Optional[str] = None
    reply: str
    danger_detected: bool = True
    danger_type: Optional[str] = None
    danger_subject: str = "user"
    recommendation: Literal["urgent_medical_help"] = "urgent_medical_help"
    emergency_numbers: list[str] = ["112", "103"]
    conversation_finished: bool = True


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    message_id: Optional[str] = None
    detail: str = "Произошла ошибка при обработке сообщения. Попробуйте ещё раз."


class SessionResetEvent(BaseModel):
    type: Literal["session_reset"] = "session_reset"
    session_id: str
    note: str = (
        "Новый диалог не означает исчезновения ранее описанного симптома "
        "и не отменяет рекомендацию обратиться за помощью."
    )


OutgoingEvent = (
    ProcessingEvent
    | AssistantMessage
    | AssistantDelta
    | ClarificationRequired
    | SafetyAlert
    | ErrorEvent
    | SessionResetEvent
)


def event_to_dict(event: BaseModel) -> dict[str, Any]:
    return event.model_dump(exclude_none=False)
