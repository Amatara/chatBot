"""LLM обогащает состояние сессии (merge_llm_facts).

Инварианты: обогащение только аддитивное — не затирает то, что уже
распарсил NLP; длительность лихорадки и опасные концепты LLM не трогает
(112/103 — только детерминированный путь Danger Checker).
"""

import pytest
from pydantic import ValidationError

from app.schemas.chat import SessionState
from app.schemas.symptoms import DetectedSymptom, LLMAnalysis, NLPAnalysis
from app.services.conversation_manager import ConversationManager


def _llm(**overrides) -> LLMAnalysis:
    payload = {
        "classification": "uncertain",
        "symptoms": [],
        "recommendation": "in_person_doctor_visit",
        "explanation": "x",
    }
    payload.update(overrides)
    return LLMAnalysis.model_validate(payload)


def _session(**overrides) -> SessionState:
    return SessionState(session_id="enrich-1", **overrides)


def test_schema_accepts_duration_days_and_onset_speed():
    analysis = _llm(duration_days=4, onset_speed="sudden")
    assert analysis.duration_days == 4
    assert analysis.onset_speed == "sudden"


def test_schema_defaults_new_fields_to_none():
    analysis = _llm()
    assert analysis.duration_days is None
    assert analysis.onset_speed is None


def test_schema_rejects_negative_duration_and_bad_onset():
    with pytest.raises(ValidationError):
        _llm(duration_days=-1)
    with pytest.raises(ValidationError):
        _llm(onset_speed="medium")


def test_merge_fills_duration_and_onset_when_nlp_missed_them():
    session = _session()
    ConversationManager.merge_llm_facts(session, _llm(duration_days=4, onset_speed="sudden"))
    assert session.symptom_duration_days_max == 4
    assert session.onset_speed == "sudden"


def test_merge_duration_is_max_not_overwrite():
    session = _session(symptom_duration_days_max=5)
    ConversationManager.merge_llm_facts(session, _llm(duration_days=4))
    assert session.symptom_duration_days_max == 5
    ConversationManager.merge_llm_facts(session, _llm(duration_days=6))
    assert session.symptom_duration_days_max == 6


def test_merge_onset_first_wins():
    session = _session(onset_speed="sudden")
    ConversationManager.merge_llm_facts(session, _llm(onset_speed="gradual"))
    assert session.onset_speed == "sudden"


def test_merge_does_not_touch_fever_duration():
    # Длительность болезни ≠ длительность лихорадки: fever_duration_days_max
    # не обогащается от LLM, иначе ложные алерты безопасности.
    session = _session()
    ConversationManager.merge_llm_facts(session, _llm(duration_days=5))
    assert session.fever_duration_days_max is None
    assert session.fever_high_seen is False


def test_merge_adds_russian_and_id_symptoms_as_present():
    session = _session()
    ConversationManager.merge_llm_facts(
        session, _llm(symptoms=["кашель", "боль в горле", "cough", "temperature"])
    )
    assert session.accumulated_symptoms["cough"].status == "present"
    assert session.accumulated_symptoms["sore_throat"].status == "present"
    assert session.accumulated_symptoms["temperature"].status == "present"
    assert session.accumulated_symptoms["cough"].subject == "user"
    assert session.accumulated_symptoms["cough"].temporality == "current"


def test_merge_never_overwrites_nlp_entry():
    # NLP уже решил «кашля нет» — LLM не переопределяет детерминированный результат.
    session = _session(
        accumulated_symptoms={
            "cough": DetectedSymptom(
                concept="cough", status="absent", evidence="кашля нет"
            )
        }
    )
    ConversationManager.merge_llm_facts(session, _llm(symptoms=["кашель"]))
    assert session.accumulated_symptoms["cough"].status == "absent"


def test_merge_ignores_danger_concepts_and_unknown_words():
    session = _session()
    ConversationManager.merge_llm_facts(
        session, _llm(symptoms=["одышка", "спутанность сознания", "боли в животе"])
    )
    assert session.accumulated_symptoms == {}


def test_schema_accepts_nlp_corrections_and_risk_factors():
    analysis = _llm(
        nlp_corrections=[{"concept": "cough", "status": "absent"}],
        age_years=27,
        pregnancy=False,
        chronic_conditions=["астма"],
        immunocompromised=True,
    )
    assert analysis.nlp_corrections[0].concept == "cough"
    assert analysis.nlp_corrections[0].status == "absent"
    assert analysis.age_years == 27
    assert analysis.pregnancy is False
    assert analysis.chronic_conditions == ["астма"]
    assert analysis.immunocompromised is True


def test_schema_defaults_corrections_and_risk_factors():
    analysis = _llm()
    assert analysis.nlp_corrections == []
    assert analysis.age_years is None
    assert analysis.pregnancy is None
    assert analysis.chronic_conditions == []
    assert analysis.immunocompromised is False


def test_schema_rejects_danger_concept_correction():
    with pytest.raises(ValidationError):
        _llm(nlp_corrections=[{"concept": "shortness_of_breath", "status": "present"}])


def test_merge_correction_overrides_current_nlp_entry():
    # NLP ошибся с текущим сообщением («кашля нет» распознан как present) —
    # структурированная поправка LLM исправляет статус.
    session = _session(
        accumulated_symptoms={
            "cough": DetectedSymptom(concept="cough", status="present", evidence="кашля нет")
        }
    )
    nlp = NLPAnalysis(
        detected_symptoms=[
            DetectedSymptom(concept="cough", status="present", subject="user",
                            temporality="current", evidence="кашля нет")
        ]
    )
    ConversationManager.merge_llm_facts(
        session, _llm(nlp_corrections=[{"concept": "cough", "status": "absent"}]), nlp
    )
    assert session.accumulated_symptoms["cough"].status == "absent"


def test_merge_correction_ignored_for_concept_not_in_current_message():
    # Поправка по концепту, которого не было в текущем сообщении NLP,
    # не должна переписывать накопленное состояние прошлых ходов.
    session = _session(
        accumulated_symptoms={
            "cough": DetectedSymptom(concept="cough", status="present", evidence="кашель")
        }
    )
    nlp = NLPAnalysis(
        detected_symptoms=[
            DetectedSymptom(concept="headache", status="present", subject="user",
                            temporality="current", evidence="голова болит")
        ]
    )
    ConversationManager.merge_llm_facts(
        session, _llm(nlp_corrections=[{"concept": "cough", "status": "absent"}]), nlp
    )
    assert session.accumulated_symptoms["cough"].status == "present"


def test_merge_fills_missing_risk_factors_only():
    session = _session(age_years=27, pregnancy=True)
    ConversationManager.merge_llm_facts(
        session,
        _llm(age_years=30, pregnancy=False, chronic_conditions=["астма"],
             immunocompromised=True),
    )
    assert session.age_years == 27
    assert session.pregnancy is True
    assert session.chronic_conditions == ["астма"]
    assert session.immunocompromised is True


def test_merge_noop_when_fields_absent():
    session = _session(symptom_duration_days_max=2)
    ConversationManager.merge_llm_facts(session, _llm())
    assert session.symptom_duration_days_max == 2
    assert session.onset_speed is None
    assert session.accumulated_symptoms == {}
