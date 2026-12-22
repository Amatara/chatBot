"""Менеджер диалогов и сессий.

In-memory хранилище с TTL (MVP, один экземпляр backend / один worker).
Ограничение: при перезапуске backend временные сессии теряются.
Архитектура изолирует хранение в этом модуле, поэтому переход на Redis
не требует изменений бизнес-логики.
"""

from __future__ import annotations

import threading
import time
import uuid
from typing import Optional

from ..config import Settings, get_settings
from ..schemas.chat import ChatMessage, SessionState
from ..schemas.symptoms import DetectedSymptom, NLPAnalysis


def new_session_id() -> str:
    return uuid.uuid4().hex


class ConversationManager:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._sessions: dict[str, SessionState] = {}
        self._lock = threading.Lock()

    # --- CRUD ----------------------------------------------------------

    def get_or_create(self, session_id: str) -> tuple[SessionState, bool]:
        """Возвращает существующую сессию или создаёт новую. bool — создана ли новая."""
        now = time.time()
        with self._lock:
            session = self._sessions.get(session_id)
            if session is not None and (now - session.updated_at) <= self.settings.session_ttl_seconds:
                return session, False
            session = SessionState(session_id=session_id, created_at=now, updated_at=now)
            self._sessions[session_id] = session
            return session, True

    def get(self, session_id: str) -> Optional[SessionState]:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            if time.time() - session.updated_at > self.settings.session_ttl_seconds:
                del self._sessions[session_id]
                return None
            return session

    def reset(self, session_id: str) -> SessionState:
        now = time.time()
        with self._lock:
            session = SessionState(session_id=session_id, created_at=now, updated_at=now)
            self._sessions[session_id] = session
            return session

    def cleanup_expired(self) -> int:
        now = time.time()
        with self._lock:
            expired = [
                sid for sid, s in self._sessions.items()
                if now - s.updated_at > self.settings.session_ttl_seconds
            ]
            for sid in expired:
                del self._sessions[sid]
        return len(expired)

    # --- Дедупликация ---------------------------------------------------

    @staticmethod
    def is_duplicate(session: SessionState, message_id: str) -> bool:
        return message_id in session.processed_message_ids

    @staticmethod
    def mark_processed(session: SessionState, message_id: str) -> None:
        session.processed_message_ids.add(message_id)

    # --- История и накопление симптомов --------------------------------

    @staticmethod
    def add_message(session: SessionState, role: str, content: str, message_id: Optional[str] = None) -> None:
        session.history.append(ChatMessage(role=role, content=content, message_id=message_id))
        session.updated_at = time.time()

    @staticmethod
    def record_analysis(session: SessionState, analysis: NLPAnalysis) -> None:
        """Накопление признаков и лихорадочного контекста для Danger Checker."""
        for symptom in analysis.detected_symptoms:
            if symptom.subject != "user":
                continue
            if symptom.temporality != "current":
                continue
            if symptom.status not in {"present", "absent"}:
                continue
            session.accumulated_symptoms[symptom.concept] = symptom
        if analysis.fever_is_high:
            session.fever_high_seen = True
        # Длительность лихорадки другого человека не относится к пользователю.
        other_person_fever = any(
            s.concept == "temperature" and s.subject == "other" and s.status == "present"
            for s in analysis.detected_symptoms
        )
        if analysis.fever_duration_days is not None and not (
            other_person_fever and not analysis.fever_is_high
        ):
            if session.fever_duration_days_max is None:
                session.fever_duration_days_max = analysis.fever_duration_days
            else:
                session.fever_duration_days_max = max(
                    session.fever_duration_days_max, analysis.fever_duration_days
                )
        if analysis.onset_speed is not None:
            session.onset_speed = analysis.onset_speed
        if analysis.symptom_duration_days is not None:
            if session.symptom_duration_days_max is None:
                session.symptom_duration_days_max = analysis.symptom_duration_days
            else:
                session.symptom_duration_days_max = max(
                    session.symptom_duration_days_max, analysis.symptom_duration_days
                )
        if analysis.age_years is not None:
            session.age_years = analysis.age_years
        if analysis.pregnancy is not None:
            session.pregnancy = analysis.pregnancy
        for condition in analysis.chronic_conditions:
            if condition not in session.chronic_conditions:
                session.chronic_conditions.append(condition)
        if analysis.immunocompromised:
            session.immunocompromised = True
        session.updated_at = time.time()

    # --- Экстренный режим ------------------------------------------------

    @staticmethod
    def set_emergency(session: SessionState, danger_type: str, subject: str = "user") -> None:
        session.emergency_mode = True
        session.danger_type = danger_type
        session.danger_subject = subject
        session.updated_at = time.time()
