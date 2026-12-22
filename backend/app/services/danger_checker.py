"""Программный модуль проверки опасных признаков.

Работает ДО обращения к основной LLM и учитывает накопленный контекст
предыдущих сообщений. LLM не имеет права отменять его решения.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ..config import Settings, get_settings
from ..schemas.chat import SessionState
from ..schemas.symptoms import DetectedSymptom, NLPAnalysis


@dataclass
class DangerResult:
    danger_detected: bool = False
    danger_type: Optional[str] = None
    danger_concepts: list[str] = field(default_factory=list)
    danger_subject: str = "user"
    requires_clarification: bool = False
    clarification_question: Optional[str] = None
    reason: str = ""


def _is_present_current_user(symptom: Optional[DetectedSymptom]) -> bool:
    return bool(
        symptom
        and symptom.status == "present"
        and symptom.temporality == "current"
        and symptom.subject == "user"
    )


class DangerChecker:
    """Проверяет NLP-результат и накопленную историю сессии."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def check(self, analysis: NLPAnalysis, session: SessionState) -> DangerResult:
        # --- 1. Одышка / затруднение дыхания ---
        breath = self._effective(analysis, session, "shortness_of_breath")
        if breath and breath.status == "present" and breath.temporality == "current":
            return DangerResult(
                danger_detected=True,
                danger_type="shortness_of_breath",
                danger_concepts=["shortness_of_breath"],
                danger_subject=breath.subject if breath else "user",
                reason="Обнаружено затруднение дыхания (одышка) в текущем сообщении или истории.",
            )

        # --- 2. Спутанность сознания ---
        confusion = self._effective(analysis, session, "confusion")
        if confusion and confusion.status == "present" and confusion.temporality == "current":
            return DangerResult(
                danger_detected=True,
                danger_type="confusion",
                danger_concepts=["confusion"],
                danger_subject=confusion.subject if confusion else "user",
                reason="Обнаружена спутанность сознания.",
            )

        # --- 3. Высокая температура дольше порогового числа дней ---
        # fever_is_high уже отфильтрован по субъекту/временности/отрицанию
        # в парсере; длительность берётся из клауз температуры (см. NLPParser).
        duration = session.fever_duration_days_max
        if analysis.fever_duration_days is not None:
            duration = analysis.fever_duration_days if duration is None else max(duration, analysis.fever_duration_days)
        if duration is not None and duration > self.settings.fever_duration_danger_days:
            high = session.fever_high_seen or analysis.fever_is_high
            temp_symptom = self._effective(analysis, session, "temperature")
            # Текущее сообщение отрицает/прошедшее упоминает температуру —
            # накопленная высокая температура больше не актуальна.
            if analysis.fever_is_high or (high and _is_present_current_user(temp_symptom)):
                return DangerResult(
                    danger_detected=True,
                    danger_type="prolonged_high_temperature",
                    danger_concepts=["temperature"],
                    danger_subject="user",
                    reason=f"Высокая температура более {self.settings.fever_duration_danger_days} дней (указано: {duration} дн.).",
                )

        # --- Неоднозначность ---
        if analysis.requires_clarification and analysis.clarification_question:
            return DangerResult(
                danger_detected=False,
                requires_clarification=True,
                clarification_question=analysis.clarification_question,
                reason="Сообщение неоднозначно; требуется уточнение.",
            )

        return DangerResult(danger_detected=False, reason="Опасных признаков не обнаружено.")

    @staticmethod
    def _effective(analysis: NLPAnalysis, session: SessionState, concept: str) -> Optional[DetectedSymptom]:
        """Актуальное значение признака: текущее сообщение приоритетнее истории."""
        for symptom in analysis.detected_symptoms:
            if symptom.concept == concept and symptom.status in {"present", "absent"}:
                return symptom
        return session.accumulated_symptoms.get(concept)
