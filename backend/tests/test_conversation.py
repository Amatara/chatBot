"""Тесты ConversationManager: сессии, дедупликация, TTL, накопление."""

import time

from app.config import Settings
from app.services.conversation_manager import ConversationManager
from app.services.nlp_parser import NLPParser


def test_session_create_and_restore():
    manager = ConversationManager(Settings())
    session, is_new = manager.get_or_create("abc")
    assert is_new is True
    assert session.session_id == "abc"
    restored, is_new = manager.get_or_create("abc")
    assert is_new is False
    assert restored is session


def test_duplicate_message_id_detected():
    manager = ConversationManager(Settings())
    session, _ = manager.get_or_create("dup")
    assert not ConversationManager.is_duplicate(session, "m-1")
    ConversationManager.mark_processed(session, "m-1")
    assert ConversationManager.is_duplicate(session, "m-1")


def test_reset_creates_fresh_session():
    manager = ConversationManager(Settings())
    session, _ = manager.get_or_create("reset-me")
    ConversationManager.set_emergency(session, "shortness_of_breath")
    fresh = manager.reset("reset-me")
    assert fresh.emergency_mode is False
    assert fresh.history == []


def test_expired_session_is_recreated():
    manager = ConversationManager(Settings(session_ttl_seconds=1))
    session, _ = manager.get_or_create("ttl")
    ConversationManager.add_message(session, "user", "привет")
    session.updated_at = time.time() - 10
    restored, is_new = manager.get_or_create("ttl")
    assert is_new is True
    assert restored.history == []


def test_record_analysis_accumulates_user_current_symptoms():
    settings = Settings()
    manager = ConversationManager(settings)
    parser = NLPParser(settings)
    session, _ = manager.get_or_create("acc")
    manager.record_analysis(session, parser.parse("У меня температура и кашель"))
    assert session.accumulated_symptoms["temperature"].status == "present"
    assert session.accumulated_symptoms["cough"].status == "present"
    # Симптом другого человека не накапливается как симптом пользователя.
    manager.record_analysis(session, parser.parse("У моего мужа одышка"))
    assert "shortness_of_breath" not in session.accumulated_symptoms
