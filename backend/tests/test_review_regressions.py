"""Регрессионные тесты по итогам независимого ревью (безопасность и NLP)."""

from app.config import Settings
from app.services.conversation_manager import ConversationManager
from app.services.danger_checker import DangerChecker
from app.services.nlp_parser import NLPParser
from app.services.response_generator import build_assistant_reply
from app.schemas.symptoms import LLMAnalysis


def _parser():
    return NLPParser(Settings())


def _by_concept(analysis, concept):
    for symptom in analysis.detected_symptoms:
        if symptom.concept == concept:
            return symptom
    return None


# --- Отрицание: интенсификаторы и союзы --------------------------------


def test_intensifier_negation_does_not_cancel_danger():
    for text in ("У меня одышка не сильная", "не очень тяжело дышать", "Одышка не очень сильная"):
        analysis = _parser().parse(text)
        assert _by_concept(analysis, "shortness_of_breath").status == "present", text
        assert "shortness_of_breath" in analysis.danger_candidates, text


def test_negation_belongs_to_following_symptom():
    analysis = _parser().parse("У меня одышка и нет кашля")
    assert _by_concept(analysis, "shortness_of_breath").status == "present"
    assert _by_concept(analysis, "cough").status == "absent"
    assert "shortness_of_breath" in analysis.danger_candidates

    analysis = _parser().parse("У меня нет кашля и одышка")
    assert _by_concept(analysis, "cough").status == "absent"
    assert _by_concept(analysis, "shortness_of_breath").status == "present"


# --- Временность ---------------------------------------------------------


def test_past_tense_verb_and_marker_after_trigger():
    assert _by_concept(_parser().parse("У меня была одышка"), "shortness_of_breath").temporality == "past"
    assert _by_concept(_parser().parse("Одышка была вчера"), "shortness_of_breath").temporality == "past"
    assert _by_concept(_parser().parse("У меня тяжело дышать вчера"), "shortness_of_breath").temporality == "past"


def test_later_current_occurrence_wins_over_earlier_past():
    analysis = _parser().parse("Вчера мне было тяжело дышать, а сейчас мне тяжело дышать")
    assert _by_concept(analysis, "shortness_of_breath").temporality == "current"
    assert "shortness_of_breath" in analysis.danger_candidates


def test_hypothetical_may_be():
    analysis = _parser().parse("может быть, у меня одышка")
    assert _by_concept(analysis, "shortness_of_breath").temporality == "hypothetical"
    assert "shortness_of_breath" not in analysis.danger_candidates


# --- Субъект --------------------------------------------------------------


def test_subject_nearest_marker_wins():
    analysis = _parser().parse("У меня кашель, а у мужа температура")
    assert _by_concept(analysis, "cough").subject == "user"
    assert _by_concept(analysis, "temperature").subject == "other"

    analysis = _parser().parse("У мужа одышка, а у меня кашель")
    assert _by_concept(analysis, "shortness_of_breath").subject == "other"
    assert _by_concept(analysis, "cough").subject == "user"


# --- Лихорадка -------------------------------------------------------------


def test_bare_numeric_temperature_detected():
    analysis = _parser().parse("У меня 39 градусов")
    assert _by_concept(analysis, "temperature").status == "present"
    assert analysis.fever_is_high is True


def test_age_number_is_not_temperature():
    analysis = _parser().parse("У меня температура, мне 38 лет")
    assert analysis.fever_is_high is False


def test_fever_duration_bound_to_temperature_clause():
    analysis = _parser().parse("Кашель 4 дня, а высокая температура 2 дня")
    assert analysis.fever_duration_days == 2
    assert analysis.fever_is_high is True
    assert "prolonged_high_temperature" not in analysis.danger_candidates


def test_other_person_prolonged_fever_is_not_user_danger():
    parser = _parser()
    settings = Settings()
    manager = ConversationManager(settings)
    checker = DangerChecker(settings)
    session, _ = manager.get_or_create("s-other-fever")
    analysis = parser.parse("У моего мужа высокая температура уже четвёртый день")
    manager.record_analysis(session, analysis)
    assert analysis.fever_is_high is False
    assert not checker.check(analysis, session).danger_detected
    # Последующее упоминание температуры пользователя не должно догонять
    # длительность лихорадки мужа.
    second = parser.parse("У меня температура 38,5")
    manager.record_analysis(session, second)
    assert not checker.check(second, session).danger_detected


def test_negated_high_temperature_with_duration_no_danger():
    parser = _parser()
    settings = Settings()
    manager = ConversationManager(settings)
    checker = DangerChecker(settings)
    session, _ = manager.get_or_create("s-neg-fever")
    analysis = parser.parse("У меня нет высокой температуры, но болею уже 4 дня")
    manager.record_analysis(session, analysis)
    assert _by_concept(analysis, "temperature").status == "absent"
    assert not checker.check(analysis, session).danger_detected


def test_cough_duration_does_not_make_fever_prolonged():
    parser = _parser()
    settings = Settings()
    manager = ConversationManager(settings)
    checker = DangerChecker(settings)
    session, _ = manager.get_or_create("s-cough-dur")
    first = parser.parse("Кашляю уже 4 дня")
    manager.record_analysis(session, first)
    second = parser.parse("Температура 38,5")
    manager.record_analysis(session, second)
    assert not checker.check(second, session).danger_detected


def test_current_normal_reading_overrides_earlier_high():
    analysis = _parser().parse("У меня температура 39 уже четвёртый день, но сейчас 37 градусов")
    assert analysis.fever_is_high is False
    assert "prolonged_high_temperature" not in analysis.danger_candidates


# --- LLM recommendation -----------------------------------------------------


def test_urgent_recommendation_survives_in_reply():
    analysis = LLMAnalysis(
        classification="not_flu_like",
        recommendation="urgent_medical_help",
        conversation_finished=False,
    )
    reply = build_assistant_reply(analysis)
    assert "неотложной медицинской помощи" in reply
    assert reply.index("неотложной") < reply.index("явного сходства")


# --- Конфигурация -----------------------------------------------------------


def test_ollama_without_key_does_not_fall_back_to_mock():
    settings = Settings(llm_provider="ollama", llm_api_key="", llm_base_url="")
    assert settings.effective_llm_provider == "ollama"
    assert settings.llm_base_url_resolved == "http://localhost:11434/v1"


def test_openai_without_key_falls_back_to_mock():
    settings = Settings(llm_provider="openai", llm_api_key="")
    assert settings.effective_llm_provider == "mock"


# --- LM Studio -------------------------------------------------------------
from app.services.llm_service import LLMService


def test_lmstudio_without_key_does_not_fall_back_to_mock():
    settings = Settings(llm_provider="lmstudio", llm_api_key="", llm_base_url="")
    assert settings.effective_llm_provider == "lmstudio"
    assert settings.llm_base_url_resolved == "http://localhost:1234/v1"


def test_lmstudio_payload_omits_response_format_and_sets_max_tokens():
    settings = Settings(
        llm_provider="lmstudio",
        llm_model="meta/muse-glimmer-1.5",
        llm_api_key="",
        llm_max_tokens=3072,
    )
    payload = LLMService(settings)._payload([{"role": "user", "content": "привет"}], stream=True)
    assert "response_format" not in payload
    assert payload["max_tokens"] == 3072
    assert payload["model"] == "meta/muse-glimmer-1.5"
    assert payload["stream"] is True


def test_openai_payload_keeps_response_format_and_max_tokens():
    settings = Settings(
        llm_provider="openai",
        llm_api_key="test-key",
        llm_max_tokens=512,
    )
    payload = LLMService(settings)._payload([{"role": "user", "content": "привет"}], stream=False)
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["max_tokens"] == 512
    # gpt-4o-mini не reasoning-модель: reasoning_effort ей не отправляем.
    assert "reasoning_effort" not in payload


def test_lmstudio_payload_uses_high_reasoning_by_default():
    # У meta/muse-glimmer-1.5 разрешены только low..xhigh (по умолчанию xhigh),
    # "none" сервер игнорирует. С включённым prefill (thinking отключён)
    # effort не влияет на генерацию, но значение поднято до "high" —
    # оно вступит в силу, если prefill отключить.
    settings = Settings(llm_provider="lmstudio", llm_model="meta/muse-glimmer-1.5")
    payload = LLMService(settings)._payload([{"role": "user", "content": "привет"}], stream=True)
    assert payload["reasoning_effort"] == "high"


def test_ollama_payload_disables_reasoning_by_default():
    # Ollama маппит reasoning_effort="none" в think=false.
    settings = Settings(llm_provider="ollama", llm_model="qwen3:8b")
    payload = LLMService(settings)._payload([{"role": "user", "content": "привет"}], stream=False)
    assert payload["reasoning_effort"] == "none"


def test_openai_o_series_gets_low_reasoning_by_default():
    # o-серия не принимает "none" (HTTP 400) — только low/medium/high.
    settings = Settings(llm_provider="openai", llm_api_key="test-key", llm_model="o3")
    payload = LLMService(settings)._payload([{"role": "user", "content": "привет"}], stream=False)
    assert payload["reasoning_effort"] == "low"


def test_openai_gpt5_gets_none_reasoning_by_default():
    settings = Settings(llm_provider="openai", llm_api_key="test-key", llm_model="gpt-5-mini")
    payload = LLMService(settings)._payload([{"role": "user", "content": "привет"}], stream=False)
    assert payload["reasoning_effort"] == "none"


def test_empty_reasoning_effort_disables_sending():
    settings = Settings(llm_provider="lmstudio", llm_reasoning_effort="")
    payload = LLMService(settings)._payload([{"role": "user", "content": "привет"}], stream=True)
    assert "reasoning_effort" not in payload


def test_custom_reasoning_effort_is_preserved():
    settings = Settings(llm_provider="lmstudio", llm_reasoning_effort="high")
    payload = LLMService(settings)._payload([{"role": "user", "content": "привет"}], stream=True)
    assert payload["reasoning_effort"] == "high"


def test_lmstudio_payload_appends_assistant_prefill_to_disable_thinking():
    # Reasoning-модель генерирует think-блок, пока ответ не начался.
    # Prefill "{" заставляет её сразу продолжать JSON — без reasoning_content.
    messages = [{"role": "user", "content": "привет"}]
    payload = LLMService(Settings(llm_provider="lmstudio"))._payload(messages, stream=True)
    assert payload["messages"][-1] == {"role": "assistant", "content": "{"}
    assert payload["messages"][:-1] == messages
    # Входной список не должен мутировать.
    assert messages == [{"role": "user", "content": "привет"}]


def test_ollama_payload_appends_assistant_prefill_to_disable_thinking():
    payload = LLMService(Settings(llm_provider="ollama"))._payload(
        [{"role": "user", "content": "привет"}], stream=False
    )
    assert payload["messages"][-1] == {"role": "assistant", "content": "{"}


def test_openai_payload_has_no_assistant_prefill():
    payload = LLMService(Settings(llm_provider="openai", llm_model="gpt-4o-mini"))._payload(
        [{"role": "user", "content": "привет"}], stream=True
    )
    assert payload["messages"] == [{"role": "user", "content": "привет"}]


def test_disable_thinking_false_removes_assistant_prefill():
    settings = Settings(llm_provider="lmstudio", llm_disable_thinking=False)
    payload = LLMService(settings)._payload([{"role": "user", "content": "привет"}], stream=True)
    assert payload["messages"] == [{"role": "user", "content": "привет"}]
