"""Извлечение структурированных симптомов из NLP-анализа.

Отделяет «сырой» NLP-парсинг от логики, которую потребляет LLM-анализатор:
только признаки пользователя, текущего времени и со статусом present.
"""

from __future__ import annotations

from ..schemas.symptoms import NLPAnalysis


class SymptomExtractor:
    def extract(self, analysis: NLPAnalysis) -> dict:
        present_user = [
            s.concept
            for s in analysis.detected_symptoms
            if s.status == "present" and s.subject == "user" and s.temporality == "current"
        ]
        absent_user = [
            s.concept
            for s in analysis.detected_symptoms
            if s.status == "absent" and s.subject == "user" and s.temporality == "current"
        ]
        other_person = [
            s.concept
            for s in analysis.detected_symptoms
            if s.subject == "other"
        ]
        return {
            "symptoms_present": sorted(set(present_user)),
            "symptoms_absent": sorted(set(absent_user)),
            "symptoms_other_person": sorted(set(other_person)),
            "fever_duration_days": analysis.fever_duration_days,
            "fever_is_high": analysis.fever_is_high,
            "onset_speed": analysis.onset_speed,
            "symptom_duration_days": analysis.symptom_duration_days,
            "age_years": analysis.age_years,
            "pregnancy": analysis.pregnancy,
            "chronic_conditions": list(analysis.chronic_conditions),
            "immunocompromised": analysis.immunocompromised,
            "requires_clarification": analysis.requires_clarification,
        }
