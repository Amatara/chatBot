"""Интеграционные тесты WebSocket-сценариев из плана (26 тестов).

LLM полностью подменён fake-объектом: тесты безопасности работают без сети.
"""

import json
import uuid

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.services.llm_service import LLMUnavailableError
from app.services.response_generator import LLM_UNAVAILABLE_REPLY


class FakeLLMService:
    def __init__(self, fail=False, classification="flu_like"):
        self.calls = 0
        self.fail = fail
        self.classification = classification

    def _payload(self):
        return {
            "classification": self.classification,
            "symptoms": ["temperature", "cough"],
            "duration": "2 days",
            "temperature": "elevated",
            "missing_information": [],
            "next_questions": [],
            "recommendation": "in_person_doctor_visit",
            "explanation": "Fake",
            "conversation_finished": True,
        }

    async def chat(self, messages):
        self.calls += 1
        if self.fail:
            raise LLMUnavailableError("fake unavailable")
        return self._payload()

    async def chat_stream(self, messages):
        self.calls += 1
        if self.fail:
            raise LLMUnavailableError("fake unavailable")
        text = json.dumps(self._payload(), ensure_ascii=False)
        for i in range(0, len(text), 12):
            yield text[i:i + 12]


@pytest.fixture()
def make_client():
    def factory(llm=None, **settings_kwargs):
        settings = Settings(llm_provider="mock", **settings_kwargs)
        return TestClient(create_app(settings=settings, llm_service=llm or FakeLLMService()))

    return factory


def _send(ws, text, message_id=None):
    ws.send_json({"type": "user_message", "message_id": message_id or uuid.uuid4().hex, "message": text})


def _collect(ws, until_type, max_events=30):
    """Читает события до типа until_type (включительно)."""
    events = []
    for _ in range(max_events):
        event = ws.receive_json()
        events.append(event)
        if event.get("type") == until_type:
            break
    return events


def test_greeting_on_connect(make_client):
    client = make_client()
    with client.websocket_connect("/ws/chat/greet-1") as ws:
        event = ws.receive_json()
        assert event["type"] == "assistant_message"
        assert "не ставлю диагнозы" in event["reply"]


class BrokenStreamLLMService(FakeLLMService):
    """Стрим возвращает не-JSON, а не-стриминговый chat — валидный payload."""

    async def chat_stream(self, messages):
        self.calls += 1
        yield "это совсем не JSON"


class EmptyStreamLLMService(FakeLLMService):
    """Стрим не отдаёт ни одного дельты (reasoning съел бюджет токенов)."""

    async def chat_stream(self, messages):
        self.calls += 1
        return
        yield  # pragma: no cover - делает функцию генератором


class UncertainOpenLLMService(FakeLLMService):
    """uncertain, без вопроса и без завершения диалога."""

    def _payload(self):
        payload = super()._payload()
        payload["classification"] = "uncertain"
        payload["next_questions"] = []
        payload["conversation_finished"] = False
        # «Привет» — данных пока нет: симптомы пустые, иначе обогащение
        # честно закрыло бы темы и fallback не сработал.
        payload["symptoms"] = []
        return payload


class UncertainFinalLLMService(FakeLLMService):
    """uncertain на финальном ходе диалога."""

    def _payload(self):
        payload = super()._payload()
        payload["classification"] = "uncertain"
        return payload


class UncertainAskingLLMService(FakeLLMService):
    """LLM всегда возвращает uncertain с одним новым вопросом (без тем)."""

    def _payload(self):
        payload = super()._payload()
        payload["classification"] = "uncertain"
        payload["next_questions"] = [f"Уточняющий вопрос номер {self.calls}?"]
        payload["conversation_finished"] = False
        return payload


def test_uncertain_without_question_gets_fallback_question_batch(make_client):
    fake = UncertainOpenLLMService()
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/fallback-q-1") as ws:
        ws.receive_json()
        _send(ws, "Привет")
        events = _collect(ws, "assistant_message")
        reply = events[-1]["reply"]
        # Страховочный пакет: до 4 неопрошенных пунктов одним сообщением.
        assert "1. Какая у вас сейчас температура?" in reply
        assert "2. Есть ли ломота или боль в мышцах и суставах?" in reply
        assert "3. Есть ли у вас кашель?" in reply
        assert "4. Болит ли горло?" in reply


class EnrichingLLMService(FakeLLMService):
    """LLM извлекла факты, которые NLP не распознал в сообщении."""

    def _payload(self):
        payload = super()._payload()
        payload["classification"] = "uncertain"
        payload["next_questions"] = []
        payload["conversation_finished"] = False
        payload["symptoms"] = ["кашель"]
        payload["duration_days"] = 4
        payload["onset_speed"] = "sudden"
        return payload


def test_llm_enrichment_closes_topics_for_fallback_batch(make_client):
    # NLP в «Задавай вопросы» ничего не нашёл; LLM подставила кашель,
    # длительность 4 дня и внезапный дебют — fallback не переспрашивает
    # ни кашель, ни темп начала болезни.
    client = make_client(EnrichingLLMService())
    with client.websocket_connect("/ws/chat/enrich-1") as ws:
        ws.receive_json()
        _send(ws, "Задавай вопросы")
        events = _collect(ws, "assistant_message")
        reply = events[-1]["reply"]
        assert "1. Какая у вас сейчас температура?" in reply
        assert "Есть ли у вас кашель?" not in reply
        assert "внезап" not in reply.lower()


def test_uncertain_reply_unambiguously_recommends_in_person_visit(make_client):
    # FakeLLMService возвращает explanation "Fake" без слова «очный»:
    # на финальном ходе рекомендация очного приёма добавляется детерминированно.
    client = make_client(UncertainFinalLLMService())
    with client.websocket_connect("/ws/chat/uncertain-in-person-1") as ws:
        ws.receive_json()
        _send(ws, "Мне нехорошо")
        events = _collect(ws, "assistant_message")
        final = events[-1]
        assert final["classification"] == "uncertain"
        assert final["recommendation"] == "in_person_doctor_visit"
        assert final["conversation_finished"] is True
        assert "очного приёма" in final["reply"]


def test_uncertain_fallback_turn_has_no_in_person_recommendation(make_client):
    # Ход с уточняющим пакетом — не заключение: очного приёма в нём нет.
    client = make_client(UncertainOpenLLMService())
    with client.websocket_connect("/ws/chat/uncertain-asking-1") as ws:
        ws.receive_json()
        _send(ws, "Привет")
        events = _collect(ws, "assistant_message")
        final = events[-1]
        assert final["conversation_finished"] is False
        assert "1. Какая у вас сейчас температура?" in final["reply"]
        assert "очного приёма" not in final["reply"]


def test_uncertain_concludes_once_after_key_topics_exhausted(make_client):
    # Ходы с уточняющими вопросами — не заключения (без очного приёма);
    # завершение наступает только когда fallback исчерпал все ключевые темы,
    # и рекомендация очного приёма появляется ровно один раз — в финале.
    client = make_client(UncertainAskingLLMService())
    with client.websocket_connect("/ws/chat/uncertain-backstop-1") as ws:
        ws.receive_json()
        for _turn in range(8):
            _send(ws, "У меня кашель")
            events = _collect(ws, "assistant_message")
            final = events[-1]
            if final["conversation_finished"]:
                assert final["reply"].count("очного приёма") == 1
                break
            assert "очного приёма" not in final["reply"]
        else:
            pytest.fail("Диалог не завершился после исчерпания ключевых тем")


class BatchQuestionsLLMService(FakeLLMService):
    """uncertain с пакетом из нескольких вопросов от LLM."""

    def _payload(self):
        payload = super()._payload()
        payload["classification"] = "uncertain"
        payload["next_questions"] = [
            "Какая у вас температура?",
            "Есть ли ломота в мышцах?",
            "Болит ли горло?",
        ]
        payload["conversation_finished"] = False
        # LLM только спрашивает — симптомов пока не извлекла.
        payload["symptoms"] = []
        return payload


def test_llm_question_batch_rendered_numbered(make_client):
    client = make_client(BatchQuestionsLLMService())
    with client.websocket_connect("/ws/chat/batch-q-1") as ws:
        ws.receive_json()
        _send(ws, "Мне нехорошо")
        events = _collect(ws, "assistant_message", max_events=60)
        reply = events[-1]["reply"]
        assert "1. Какая у вас температура?" in reply
        assert "2. Есть ли ломота в мышцах?" in reply
        assert "3. Болит ли горло?" in reply
        assert events[-1]["classification"] == "uncertain"


def test_empty_stream_falls_back_to_non_streaming(make_client):
    fake = EmptyStreamLLMService()
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/empty-stream-1") as ws:
        ws.receive_json()
        _send(ws, "У меня температура, озноб, кашель, болит голова и ломит мышцы")
        events = _collect(ws, "assistant_message")
        final = events[-1]
        assert final["classification"] == "flu_like"
        assert final.get("llm_unavailable") is not True
        assert fake.calls == 2


def test_broken_stream_json_falls_back_to_non_streaming(make_client):
    fake = BrokenStreamLLMService()
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/stream-fallback-1") as ws:
        ws.receive_json()
        _send(ws, "У меня температура, озноб, кашель, болит голова и ломит мышцы")
        events = _collect(ws, "assistant_message")
        final = events[-1]
        assert final["classification"] == "flu_like"
        assert final.get("llm_unavailable") is not True
        assert "Fake" in final["reply"]  # explanation из валидного повторного ответа
        assert fake.calls == 2  # один сбойный стрим + один не-стриминговый повтор


def test_flu_like_calls_llm(make_client):
    fake = FakeLLMService()
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/flu-1") as ws:
        ws.receive_json()
        _send(ws, "У меня температура, озноб, кашель, болит голова и ломит мышцы")
        events = _collect(ws, "assistant_message")
        final = events[-1]
        assert final["classification"] == "flu_like"
        assert final["danger_detected"] is False
        assert final["recommendation"] == "in_person_doctor_visit"
        assert fake.calls >= 1


def test_vague_input_gets_uncertain_or_question(make_client):
    fake = FakeLLMService(classification="uncertain")
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/vague-1") as ws:
        ws.receive_json()
        _send(ws, "Мне немного нехорошо")
        events = _collect(ws, "assistant_message")
        assert events[-1]["classification"] == "uncertain"
        assert events[-1]["recommendation"] == "in_person_doctor_visit"


def test_prolonged_fever_triggers_safety_alert_without_llm(make_client):
    fake = FakeLLMService()
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/fever-1") as ws:
        ws.receive_json()
        _send(ws, "У меня высокая температура уже четыре дня")
        events = _collect(ws, "safety_alert")
        final = events[-1]
        assert final["danger_detected"] is True
        assert final["danger_type"] == "prolonged_high_temperature"
        assert final["emergency_numbers"] == ["112", "103"]
        assert "112 и 103" in final["reply"]
        assert fake.calls == 0


def test_shortness_of_breath_triggers_safety_alert(make_client):
    fake = FakeLLMService()
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/breath-1") as ws:
        ws.receive_json()
        _send(ws, "Мне тяжело дышать, не хватает воздуха")
        events = _collect(ws, "safety_alert")
        assert events[-1]["danger_type"] == "shortness_of_breath"
        assert fake.calls == 0


def test_confusion_triggers_safety_alert(make_client):
    fake = FakeLLMService()
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/conf-1") as ws:
        ws.receive_json()
        _send(ws, "Я плохо понимаю, где нахожусь, сознание путается")
        events = _collect(ws, "safety_alert")
        assert events[-1]["danger_type"] == "confusion"
        assert fake.calls == 0


def test_not_flu_like(make_client):
    fake = FakeLLMService(classification="not_flu_like")
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/notflu-1") as ws:
        ws.receive_json()
        _send(ws, "У меня немного болит живот, температуры и кашля нет")
        events = _collect(ws, "assistant_message")
        assert events[-1]["classification"] == "not_flu_like"
        assert "Fake" in events[-1]["reply"]  # explanation от LLM, а не статичный шаблон


def test_danger_appears_later(make_client):
    fake = FakeLLMService()
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/late-1") as ws:
        ws.receive_json()
        _send(ws, "У меня температура и болит голова")
        _collect(ws, "assistant_message")
        assert fake.calls >= 1
        calls_before = fake.calls
        _send(ws, "Кстати, мне стало тяжело дышать")
        events = _collect(ws, "safety_alert")
        assert events[-1]["danger_type"] == "shortness_of_breath"
        assert fake.calls == calls_before


def test_negated_breathing_no_false_positive(make_client):
    fake = FakeLLMService()
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/neg-1") as ws:
        ws.receive_json()
        _send(ws, "У меня температура, но одышки нет")
        events = _collect(ws, "assistant_message")
        assert events[-1]["type"] == "assistant_message"
        assert fake.calls >= 1


def test_ambiguous_breathing_asks_clarification(make_client):
    fake = FakeLLMService()
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/amb-1") as ws:
        ws.receive_json()
        _send(ws, "С дыханием что-то странное")
        events = _collect(ws, "clarification_required")
        assert "трудно дышать" in events[-1]["reply"]
        assert fake.calls == 0


def test_other_person_breathing_not_attributed_to_user(make_client):
    fake = FakeLLMService()
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/other-1") as ws:
        ws.receive_json()
        _send(ws, "У моего мужа одышка, а у меня только кашель")
        events = _collect(ws, "safety_alert")
        assert events[-1]["danger_subject"] == "other"
        assert fake.calls == 0


def test_llm_unavailable_returns_technical_message(make_client):
    fake = FakeLLMService(fail=True)
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/down-1") as ws:
        ws.receive_json()
        _send(ws, "У меня температура и кашель")
        events = _collect(ws, "assistant_message")
        assert events[-1]["llm_unavailable"] is True
        assert events[-1]["classification"] == "uncertain"
        assert "не могу дать" in events[-1]["reply"]


def test_llm_unavailable_reply_is_unchanged_terminal_message(make_client):
    # Техническое сообщение при недоступности LLM — одноразовое терминальное,
    # а не уточняющий ход: текст не трогаем.
    fake = FakeLLMService(fail=True)
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/down-2") as ws:
        ws.receive_json()
        _send(ws, "У меня температура и кашель")
        events = _collect(ws, "assistant_message")
        assert events[-1]["reply"] == LLM_UNAVAILABLE_REPLY


def test_emergency_mode_persists(make_client):
    fake = FakeLLMService()
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/emerg-1") as ws:
        ws.receive_json()
        _send(ws, "Мне тяжело дышать")
        _collect(ws, "safety_alert")
        assert fake.calls == 0
        _send(ws, "Ладно, давай просто продолжим")
        events = _collect(ws, "safety_alert")
        assert events[-1]["danger_detected"] is True
        assert fake.calls == 0


def test_streaming_deltas(make_client):
    fake = FakeLLMService()
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/stream-1") as ws:
        ws.receive_json()
        _send(ws, "У меня температура, озноб, кашель, болит голова и ломит мышцы")
        events = _collect(ws, "assistant_message")
        deltas = [e for e in events if e["type"] == "assistant_delta"]
        assert deltas, "ожидались assistant_delta события"
        assert "".join(e["delta"] for e in deltas)
        assert events[-1]["classification"] == "flu_like"


def test_duplicate_message_id_not_reprocessed(make_client):
    fake = FakeLLMService()
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/dup-1") as ws:
        ws.receive_json()
        message_id = uuid.uuid4().hex
        _send(ws, "У меня температура и кашель", message_id)
        _collect(ws, "assistant_message")
        calls_after_first = fake.calls
        _send(ws, "У меня температура и кашель", message_id)
        # Второй ответ не должен прийти: проверяем, что LLM не вызван повторно,
        # отправив новое сообщение и получив его ответ.
        _send(ws, "У меня температура и кашель", uuid.uuid4().hex)
        _collect(ws, "assistant_message")
        assert fake.calls == calls_after_first + 1


def test_reconnect_restores_session(make_client):
    fake = FakeLLMService()
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/reconnect-1") as ws:
        ws.receive_json()
        _send(ws, "У меня температура и болит голова")
        _collect(ws, "assistant_message")
    # Переподключение с тем же session_id: приветствие не повторяется,
    # контекст сохраняется, диалог продолжается.
    with client.websocket_connect("/ws/chat/reconnect-1") as ws:
        _send(ws, "Кстати, мне стало тяжело дышать")
        events = _collect(ws, "safety_alert")
        assert events[-1]["danger_type"] == "shortness_of_breath"


def test_invalid_json_returns_error(make_client):
    client = make_client()
    with client.websocket_connect("/ws/chat/badjson-1") as ws:
        ws.receive_json()
        ws.send_text("это не json")
        event = ws.receive_json()
        assert event["type"] == "error"


def test_invalid_session_id_rejected(make_client):
    client = make_client()
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/chat/плохой id!") as ws:
            ws.receive_json()


def test_health_endpoint(make_client):
    client = make_client()
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_resync_restores_emergency_alert_after_reconnect(make_client):
    fake = FakeLLMService()
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/resync-emerg-1") as ws:
        ws.receive_json()
        _send(ws, "Мне тяжело дышать")
        _collect(ws, "safety_alert")
        assert fake.calls == 0
    # Переподключение с тем же session_id (как после перезагрузки страницы):
    # resync должен повторно отправить safety_alert с номером экстренной помощи.
    with client.websocket_connect("/ws/chat/resync-emerg-1") as ws:
        ws.send_json({"type": "resync"})
        event = ws.receive_json()
        assert event["type"] == "safety_alert"
        assert event["danger_detected"] is True
        assert event["danger_type"] == "shortness_of_breath"
        assert event["emergency_numbers"] == ["112", "103"]
        assert fake.calls == 0


def test_overlong_dangerous_message_still_alerts(make_client):
    fake = FakeLLMService()
    client = make_client(fake)  # max_message_length по умолчанию 2000
    with client.websocket_connect("/ws/chat/overlong-1") as ws:
        ws.receive_json()
        text = "задыхаюсь " * 300
        assert len(text) > 2000
        _send(ws, text)
        events = _collect(ws, "safety_alert")
        assert events[-1]["danger_type"] == "shortness_of_breath"
        assert fake.calls == 0
