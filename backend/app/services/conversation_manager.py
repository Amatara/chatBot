"""Менеджер диалогов и сессий.

In-memory хранилище с TTL (MVP, один экземпляр backend / один worker).
Ограничение: при перезапуске backend временные сессии теряются.
Архитектура изолирует хранение в этом модуле, поэтому переход на Redis
не требует изменений бизнес-логики.
"""

from __future__ import annotations

import threading
import time
from typing import Optional

from ..config import Settings, get_settings
from ..schemas.chat import ChatMessage, SessionState
from ..schemas.symptoms import DetectedSymptom, LLMAnalysis, NLPAnalysis

# Концепты, которые LLM вправе только дополнять, если NLP их не распознал:
# точное машинное id либо стемы свободной формулировки (русский/английский).
# Опасные концепты (shortness_of_breath, confusion) намеренно отсутствуют:
# их решает только детерминированный Danger Checker, до LLM.
_LLM_SYMPTOM_STEMS: dict[str, tuple[str, ...]] = {
    "temperature": ("temperature", "температур", "жар", "лихорадк"),
    "cough": ("cough", "каш"),
    "muscle_pain": ("muscle_pain", "ломот", "мышечн", "боль в мышцах"),
    "sore_throat": ("sore_throat", "горл", "перш"),
    "chills": ("chills", "озноб", "дрож"),
    "fatigue": ("fatigue", "устал", "слабост"),
    "headache": ("headache", "головн"),
    "nasal_congestion": ("nasal_congestion", "насморк", "заложен"),
}


class ConversationManager:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._sessions: dict[str, SessionState] = {}
        self._lock = threading.Lock()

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

    def reset(self, session_id: str) -> SessionState:
        now = time.time()
        with self._lock:
            session = SessionState(session_id=session_id, created_at=now, updated_at=now)
            self._sessions[session_id] = session
            return session

    @staticmethod
    def is_duplicate(session: SessionState, message_id: str) -> bool:
        return message_id in session.processed_message_ids

    @staticmethod
    def mark_processed(session: SessionState, message_id: str) -> None:
        session.processed_message_ids.add(message_id)

    @staticmethod
    def add_message(session: SessionState, role: str, content: str) -> None:
        session.history.append(ChatMessage(role=role, content=content))
        session.updated_at = time.time()

    @staticmethod
    def _bump_max(current: Optional[int], value: int) -> int:
        return value if current is None else max(current, value)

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
            session.fever_duration_days_max = ConversationManager._bump_max(
                session.fever_duration_days_max, analysis.fever_duration_days
            )
        if analysis.onset_speed is not None:
            session.onset_speed = analysis.onset_speed
        if analysis.symptom_duration_days is not None:
            session.symptom_duration_days_max = ConversationManager._bump_max(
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

    @staticmethod
    def merge_llm_facts(
        session: SessionState,
        analysis: LLMAnalysis,
        nlp_analysis: Optional[NLPAnalysis] = None,
    ) -> None:
        """Дополняет и проверяет состояние тем, что извлёк LLM.

        Дополнение аддитивное: длительность берётся максимумом, темп начала —
        первый распознанный, факторы риска заполняются только недостающие.
        Проверка (`nlp_corrections`) — единственное исключение: статус
        неопасного концепта из текущего сообщения NLP исправляется, если
        LLM явно указал противоречие; концепты прошлых ходов и свободный
        список `symptoms` (только present) не переписываются. Длительность
        лихорадки и опасные концепты не трогаем: 112/103 — только
        детерминированный путь Danger Checker до LLM.
        """
        if analysis.duration_days is not None:
            session.symptom_duration_days_max = ConversationManager._bump_max(
                session.symptom_duration_days_max, analysis.duration_days
            )
        if session.onset_speed is None and analysis.onset_speed is not None:
            session.onset_speed = analysis.onset_speed
        if session.age_years is None and analysis.age_years is not None:
            session.age_years = analysis.age_years
        if session.pregnancy is None and analysis.pregnancy is not None:
            session.pregnancy = analysis.pregnancy
        for condition in analysis.chronic_conditions:
            if condition not in session.chronic_conditions:
                session.chronic_conditions.append(condition)
        if analysis.immunocompromised:
            session.immunocompromised = True
        if nlp_analysis is None:
            current_concepts: Optional[set[str]] = None
        else:
            current_concepts = {
                symptom.concept
                for symptom in nlp_analysis.detected_symptoms
                if symptom.subject == "user"
                and symptom.temporality == "current"
                and symptom.status in {"present", "absent"}
            }
        for correction in analysis.nlp_corrections:
            if correction.concept not in session.accumulated_symptoms:
                continue
            if current_concepts is not None and correction.concept not in current_concepts:
                continue
            session.accumulated_symptoms[correction.concept] = DetectedSymptom(
                concept=correction.concept,
                status=correction.status,
                subject="user",
                temporality="current",
                evidence="llm_correction",
            )
        for entry in analysis.symptoms:
            concept = ConversationManager._llm_symptom_concept(entry)
            if concept is None or concept in session.accumulated_symptoms:
                continue
            session.accumulated_symptoms[concept] = DetectedSymptom(
                concept=concept,
                status="present",
                subject="user",
                temporality="current",
                evidence="llm",
            )
        session.updated_at = time.time()

    @staticmethod
    def _llm_symptom_concept(entry: str) -> Optional[str]:
        """Свободная формулировка LLM → машинный концепт или None."""
        normalized = entry.strip().lower()
        if normalized in _LLM_SYMPTOM_STEMS:
            return normalized
        for concept, stems in _LLM_SYMPTOM_STEMS.items():
            if any(stem in normalized for stem in stems):
                return concept
        return None

    @staticmethod
    def set_emergency(session: SessionState, danger_type: str, subject: str = "user") -> None:
        session.emergency_mode = True
        session.danger_type = danger_type
        session.danger_subject = subject
        session.updated_at = time.time()
