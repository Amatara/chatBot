"""Тесты NLP-парсера: извлечение, отрицания, временность, субъект, опечатки."""

import pytest

from app.config import Settings
from app.services.nlp_parser import NLPParser


@pytest.fixture()
def parser() -> NLPParser:
    return NLPParser(Settings())


def _by_concept(analysis, concept):
    for symptom in analysis.detected_symptoms:
        if symptom.concept == concept:
            return symptom
    return None


def test_flu_symptoms_extracted(parser):
    analysis = parser.parse("У меня температура, озноб, кашель, болит голова и ломит мышцы")
    for concept in ("temperature", "chills", "cough", "headache", "muscle_pain"):
        symptom = _by_concept(analysis, concept)
        assert symptom is not None, concept
        assert symptom.status == "present"
        assert symptom.subject == "user"
        assert symptom.temporality == "current"
    assert analysis.danger_candidates == []
    assert not analysis.requires_clarification


def test_shortness_of_breath_synonyms(parser):
    for text in ("Мне тяжело дышать", "Не хватает воздуха", "Я задыхаюсь", "Не могу нормально вдохнуть"):
        symptom = _by_concept(parser.parse(text), "shortness_of_breath")
        assert symptom is not None, text
        assert symptom.status == "present", text


def test_negated_shortness_is_absent(parser):
    analysis = parser.parse("У меня одышки нет")
    symptom = _by_concept(analysis, "shortness_of_breath")
    assert symptom.status == "absent"
    assert "shortness_of_breath" not in analysis.danger_candidates


def test_negation_does_not_spill_to_other_clause(parser):
    analysis = parser.parse("У меня температура, но одышки нет")
    assert _by_concept(analysis, "temperature").status == "present"
    assert _by_concept(analysis, "shortness_of_breath").status == "absent"


def test_list_negation_applies_to_both(parser):
    analysis = parser.parse("У меня немного болит живот, температуры и кашля нет")
    assert _by_concept(analysis, "abdominal_pain").status == "present"
    assert _by_concept(analysis, "temperature").status == "absent"
    assert _by_concept(analysis, "cough").status == "absent"


def test_fever_duration_and_high(parser):
    analysis = parser.parse("У меня высокая температура уже четыре дня")
    assert analysis.fever_duration_days == 4
    assert analysis.fever_is_high is True
    assert "prolonged_high_temperature" in analysis.danger_candidates

    analysis = parser.parse("Температура 39 уже четвёртый день")
    assert analysis.fever_duration_days == 4
    assert analysis.fever_is_high is True

    analysis = parser.parse("Высокая температура держится три дня")
    assert analysis.fever_duration_days == 3
    # Ровно три дня — не «более трёх дней».
    assert "prolonged_high_temperature" not in analysis.danger_candidates


def test_duration_colloquial_dnya_number(parser):
    # Разговорная частица «дня» стоит перед числом: «дня 4 назад».
    assert parser.parse("я заболел дня 4 назад").symptom_duration_days == 4
    assert parser.parse("я заболел дня четыре назад").symptom_duration_days == 4
    analysis = parser.parse("высокая температура дня 4 назад")
    assert analysis.fever_duration_days == 4
    assert analysis.fever_is_high is True


def test_confusion_detected(parser):
    for text in (
        "Я плохо понимаю, где нахожусь, сознание путается",
        "Голова вообще не соображает",
        "Не могу нормально ориентироваться",
    ):
        symptom = _by_concept(parser.parse(text), "confusion")
        assert symptom is not None and symptom.status == "present", text


def test_other_person_subject(parser):
    analysis = parser.parse("У моего мужа одышка, а у меня только кашель")
    assert _by_concept(analysis, "shortness_of_breath").subject == "other"
    assert _by_concept(analysis, "cough").subject == "user"


def test_ambiguous_breathing_requires_clarification(parser):
    analysis = parser.parse("С дыханием что-то странное")
    symptom = _by_concept(analysis, "shortness_of_breath")
    assert symptom.status == "unknown"
    assert analysis.requires_clarification is True
    assert analysis.clarification_question


def test_hypothetical_not_current(parser):
    symptom = _by_concept(parser.parse("Если вдруг мне станет тяжело дышать, что делать?"), "shortness_of_breath")
    assert symptom.temporality == "hypothetical"
    assert "shortness_of_breath" not in parser.parse("Если вдруг мне станет тяжело дышать, что делать?").danger_candidates


def test_past_not_current(parser):
    symptom = _by_concept(parser.parse("Вчера было тяжело дышать, а сейчас нормально"), "shortness_of_breath")
    assert symptom.temporality == "past"


def test_typos_corrected(parser):
    analysis = parser.parse("У меня кащль и температ 38.5")
    assert _by_concept(analysis, "cough").status == "present"
    assert _by_concept(analysis, "temperature").status == "present"
    assert analysis.fever_is_high is True


def test_vague_malaise_not_danger(parser):
    analysis = parser.parse("Мне немного нехорошо")
    assert _by_concept(analysis, "general_malaise").status == "present"
    assert analysis.danger_candidates == []
