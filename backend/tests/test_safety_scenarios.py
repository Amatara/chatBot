"""Сценарии безопасности: оба экстренных номера и «не уверен».

- Экстренные тексты должны содержать оба номера (112 и 103) — они захардкожены
  в `response_generator.EMERGENCY_NUMBERS` и не настраиваются через env.
- При классификации `uncertain` очный приём врача однозначно
  рекомендуем только на финальном ходе (заключении), а не в каждом
  уточняющем вопросе — независимо от `explanation` от LLM.
"""

from app.prompts.system_prompt import SYSTEM_PROMPT
from app.schemas.symptoms import LLMAnalysis
from app.services.response_generator import (
    URGENT_RECOMMENDATION_TEXT,
    build_assistant_reply,
    build_emergency_reminder,
    build_safety_reply,
)


def test_build_safety_reply_lists_both_emergency_numbers():
    reply = build_safety_reply()
    assert "112 и 103" in reply


def test_build_safety_reply_other_subject_lists_both_numbers():
    reply = build_safety_reply(subject="other")
    assert "112 и 103" in reply


def test_build_emergency_reminder_lists_both_numbers():
    reply = build_emergency_reminder()
    assert "112 и 103" in reply


def test_uncertain_asking_turn_does_not_recommend_in_person_visit():
    analysis = LLMAnalysis(
        classification="uncertain",
        recommendation="in_person_doctor_visit",
        explanation="Пока известно: кашель и температура 37,6 — лихорадки нет.",
        next_questions=["Есть ли ломота в мышцах?"],
    )
    reply = build_assistant_reply(analysis)
    assert "Пока известно" in reply
    assert "Есть ли ломота в мышцах?" in reply
    # Очный приём — только заключение, не спам в каждом уточняющем ходе.
    assert "очного приёма" not in reply


def test_uncertain_final_turn_recommends_in_person_visit():
    analysis = LLMAnalysis(
        classification="uncertain",
        recommendation="in_person_doctor_visit",
        explanation="Ключевые пункты опрошены, но данных всё равно недостаточно.",
        conversation_finished=True,
    )
    assert "очного приёма" in build_assistant_reply(analysis)


def test_uncertain_reply_does_not_duplicate_in_person_phrase():
    analysis = LLMAnalysis(
        classification="uncertain",
        recommendation="in_person_doctor_visit",
        explanation="Данных недостаточно, рекомендую обратиться к врачу для очного приёма.",
        conversation_finished=True,
    )
    reply = build_assistant_reply(analysis)
    assert reply.count("очного приёма") == 1


def test_uncertain_with_urgent_recommendation_keeps_urgent_text():
    analysis = LLMAnalysis(
        classification="uncertain",
        recommendation="urgent_medical_help",
        explanation="Есть признаки, требующие срочной оценки.",
        conversation_finished=True,
    )
    reply = build_assistant_reply(analysis)
    assert URGENT_RECOMMENDATION_TEXT in reply
    assert "очного приёма" not in reply


def test_prompt_requires_in_person_recommendation_for_uncertain():
    assert 'При `uncertain` — recommendation "in_person_doctor_visit"' in SYSTEM_PROMPT
    # Фраза про очный приём — только заключение, не каждый уточняющий ход.
    assert "только в итоговом ходе" in SYSTEM_PROMPT
    assert "В ходах с вопросами" in SYSTEM_PROMPT
