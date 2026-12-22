"""Тесты Danger Checker и накопления контекста."""

from app.config import Settings
from app.services.conversation_manager import ConversationManager
from app.services.danger_checker import DangerChecker
from app.services.nlp_parser import NLPParser


def _setup():
    settings = Settings()
    parser = NLPParser(settings)
    manager = ConversationManager(settings)
    checker = DangerChecker()
    session, _ = manager.get_or_create("session-1")
    return parser, manager, checker, session


def test_shortness_of_breath_detected():
    parser, manager, checker, session = _setup()
    analysis = parser.parse("Мне тяжело дышать, не хватает воздуха")
    manager.record_analysis(session, analysis)
    result = checker.check(analysis, session)
    assert result.danger_detected is True
    assert result.danger_type == "shortness_of_breath"


def test_prolonged_high_temperature_detected():
    parser, manager, checker, session = _setup()
    analysis = parser.parse("У меня высокая температура уже четыре дня")
    manager.record_analysis(session, analysis)
    result = checker.check(analysis, session)
    assert result.danger_detected is True
    assert result.danger_type == "prolonged_high_temperature"


def test_prolonged_fever_across_messages():
    parser, manager, checker, session = _setup()
    first = parser.parse("У меня высокая температура")
    manager.record_analysis(session, first)
    assert not checker.check(first, session).danger_detected

    second = parser.parse("Она держится уже четвёртый день")
    manager.record_analysis(session, second)
    result = checker.check(second, session)
    assert result.danger_detected is True
    assert result.danger_type == "prolonged_high_temperature"


def test_confusion_detected():
    parser, manager, checker, session = _setup()
    analysis = parser.parse("Я плохо понимаю, где нахожусь, сознание путается")
    manager.record_analysis(session, analysis)
    result = checker.check(analysis, session)
    assert result.danger_detected is True
    assert result.danger_type == "confusion"


def test_negated_breathing_no_danger():
    parser, manager, checker, session = _setup()
    analysis = parser.parse("У меня температура, но одышки нет")
    manager.record_analysis(session, analysis)
    assert not checker.check(analysis, session).danger_detected


def test_other_person_breathing_is_danger_for_them():
    parser, manager, checker, session = _setup()
    analysis = parser.parse("У моего мужа одышка, а у меня только кашель")
    manager.record_analysis(session, analysis)
    result = checker.check(analysis, session)
    assert result.danger_detected is True
    assert result.danger_subject == "other"


def test_ambiguous_breathing_clarification_not_danger():
    parser, manager, checker, session = _setup()
    analysis = parser.parse("С дыханием что-то странное")
    manager.record_analysis(session, analysis)
    result = checker.check(analysis, session)
    assert result.danger_detected is False
    assert result.requires_clarification is True
    assert result.clarification_question


def test_emergency_mode_persists_after_setting():
    parser, manager, checker, session = _setup()
    analysis = parser.parse("Мне тяжело дышать")
    manager.record_analysis(session, analysis)
    assert checker.check(analysis, session).danger_detected
    ConversationManager.set_emergency(session, "shortness_of_breath")
    # Повторная проверка на обычном сообщении не снимает экстренный режим.
    assert session.emergency_mode is True
