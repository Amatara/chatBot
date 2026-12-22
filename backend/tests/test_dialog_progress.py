"""Тесты прогресса диалога: парсинг onset/длительности/риска, накопление
контекста и защита от переспроса."""

import json
import uuid

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.schemas.chat import SessionState
from app.services.conversation_manager import ConversationManager
from app.services.nlp_parser import NLPParser
from app.services.response_generator import (
    fallback_questions,
    filter_asked_questions,
    topics_for_question,
)
from app.api.websocket import _known_topics_from_session
from app.services.symptom_analyzer import build_messages
from app.services.symptom_extractor import SymptomExtractor


@pytest.fixture()
def parser() -> NLPParser:
    return NLPParser(Settings())


def _by_concept(analysis, concept):
    for symptom in analysis.detected_symptoms:
        if symptom.concept == concept:
            return symptom
    return None


def test_parse_pair_days_ago_is_gradual_with_duration_two(parser):
    analysis = parser.parse("пару дней назад заболел. Кашля нет. Горло болит.")
    assert analysis.onset_speed == "gradual"
    assert analysis.symptom_duration_days == 2
    assert _by_concept(analysis, "cough").status == "absent"
    assert _by_concept(analysis, "sore_throat").status == "present"


def test_parse_sudden_onset(parser):
    analysis = parser.parse("Внезапно поднялась температура 39")
    assert analysis.onset_speed == "sudden"


def test_parse_gradual_onset_and_nasal_congestion(parser):
    analysis = parser.parse("Постепенно заболела, насморк, заложенность носа")
    assert analysis.onset_speed == "gradual"
    assert _by_concept(analysis, "nasal_congestion").status == "present"


def test_nasal_congestion_triggers(parser):
    for text in ("У меня насморк", "Нос заложен", "Течёт из носа", "Заложенность носа"):
        symptom = _by_concept(parser.parse(text), "nasal_congestion")
        assert symptom is not None, text
        assert symptom.status == "present", text


def test_week_duration_illness_and_fever(parser):
    assert parser.parse("Заболела неделю назад").symptom_duration_days == 7
    assert parser.parse("температура 38.5 неделю").fever_duration_days == 7


def test_decimal_temperature_not_split(parser):
    analysis = parser.parse("Привет. голова болит, температура 37.6 не грипп ли у меня?")
    assert _by_concept(analysis, "headache") is not None
    temp = _by_concept(analysis, "temperature")
    assert temp is not None
    assert "37.6" in temp.evidence


def test_age_and_chronic_condition(parser):
    analysis = parser.parse("Мне 65 лет, у меня астма, насморк и заложен нос")
    assert analysis.age_years == 65
    assert "астма" in analysis.chronic_conditions
    assert _by_concept(analysis, "nasal_congestion").status == "present"


def test_pregnancy_immunocompromised_chronic(parser):
    analysis = parser.parse("Мне 30 лет, беременна, ослабленный иммунитет, хронический бронхит")
    assert analysis.age_years == 30
    assert analysis.pregnancy is True
    assert analysis.immunocompromised is True
    assert "бронхит" in analysis.chronic_conditions


def test_other_person_chronic_not_attributed(parser):
    analysis = parser.parse("У сына астма, у меня кашель")
    assert analysis.chronic_conditions == []


def test_extractor_propagates_new_fields(parser):
    extracted = SymptomExtractor().extract(parser.parse("Мне 65 лет, у меня астма"))
    assert list(extracted.keys())[0] == "symptoms_present"
    assert extracted["age_years"] == 65
    assert "астма" in extracted["chronic_conditions"]


def test_record_analysis_accumulates_onset_duration_age(parser):
    session = SessionState(session_id="s1")
    ConversationManager.record_analysis(session, parser.parse("пару дней назад заболел"))
    assert session.onset_speed == "gradual"
    assert session.symptom_duration_days_max == 2
    ConversationManager.record_analysis(session, parser.parse("Мне 65 лет, у меня астма"))
    assert session.age_years == 65
    assert "астма" in session.chronic_conditions


def test_build_messages_contains_accumulated_context_and_onset(parser):
    session = SessionState(session_id="s2")
    ConversationManager.record_analysis(session, parser.parse("пару дней назад заболел. Кашля нет. Горло болит."))
    user_text = "Мне 65 лет, у меня астма"
    ConversationManager.add_message(session, "user", user_text)
    extracted = SymptomExtractor().extract(parser.parse(user_text))
    messages = build_messages(session, user_text, extracted)
    blob = "\n".join(m["content"] for m in messages)
    assert "Накопленный контекст" in blob
    assert '"onset_speed": "gradual"' in blob
    assert '"age_years": 65' in blob
    assert '"cough": "absent"' in blob
    # Текущее сообщение пользователя не должно дублироваться в истории.
    assert sum(m["content"].count(user_text) for m in messages) == 1


def test_build_messages_mentions_asked_and_known_topics_human_readably(parser):
    session = SessionState(session_id="s3")
    ConversationManager.record_analysis(session, parser.parse("заболел с неделю назад. горло болит"))
    session.asked_question_topics.update({"temperature", "cough"})
    user_text = "Температура 37.6"
    messages = build_messages(session, user_text, {})
    blob = "\n".join(m["content"] for m in messages)
    assert "[Уже спрошено и уже известно" in blob
    assert "Уже заданные темы: температура, кашель." in blob
    assert "боль в горле — есть" in blob
    # Длительность — косвенный ответ о времени начала: вопрос о внезапности
    # в блоке явно запрещён к повторному задаванию.
    assert "симптомы длятся 7 дн." in blob
    assert "внезапности начала не задавай повторно" in blob


def test_build_messages_coverage_block_for_fresh_session():
    session = SessionState(session_id="fresh")
    blob = "\n".join(m["content"] for m in build_messages(session, "Привет", {}))
    assert "[Уже спрошено и уже известно" in blob
    assert "Пока ничего не известно" in blob


def test_known_topics_duration_closes_onset_speed():
    session = SessionState(session_id="s4", symptom_duration_days_max=7)
    topics = _known_topics_from_session(session)
    assert "onset_speed" in topics
    assert "symptom_duration_days" not in topics


def test_known_topics_empty_session_closes_nothing():
    assert "onset_speed" not in _known_topics_from_session(SessionState(session_id="s5"))

def test_filter_asked_questions_drops_answered_and_asked():
    questions = [
        "Кашляете ли вы?",
        "Болит ли горло?",
        "Как началась болезнь — внезапно или постепенно?",
        "Какая у вас температура?",
    ]
    filtered = filter_asked_questions(
        questions,
        {"cough": object(), "sore_throat": object()},
        ["Как началась болезнь — внезапно, в течение нескольких часов, или постепенно в течение 1–2 дней?"],
    )
    assert filtered == ["Какая у вас температура?"]


def test_filter_asked_questions_drops_only_known_risk_topic():
    # Возраст закрывает только вопрос о возрасте, а не беременность
    # и хронические болезни — это отдельные темы.
    assert filter_asked_questions(
        ["Сколько вам лет?"], {}, [], known_topics={"age"}
    ) == []
    assert filter_asked_questions(
        ["Вы беременны?"], {}, [], known_topics={"age"}
    ) == ["Вы беременны?"]
    assert filter_asked_questions(
        ["Есть ли у вас хронические заболевания?"], {}, [], known_topics={"age"}
    ) == ["Есть ли у вас хронические заболевания?"]


def test_known_topics_split_risk_factors():
    session = SessionState(session_id="risk-split-1", age_years=27)
    topics = _known_topics_from_session(session)
    assert "age" in topics
    assert "pregnancy" not in topics
    assert "chronic_conditions" not in topics
    assert "immunocompromised" not in topics


def test_filter_keeps_compound_question_when_only_one_topic_closed():
    # Кашель закрыт накопленным признаком, горло — нет: вопрос о обоих
    # не должен отбрасываться по первому совпавшему фрагменту.
    filtered = filter_asked_questions(
        ["Есть ли кашель и болит ли горло?"],
        {"cough": object()},
        [],
    )
    assert filtered == ["Есть ли кашель и болит ли горло?"]


def test_filter_ignores_prose_mentions_in_history():
    # Пересказ критериев в прозе explanation не закрывает тему:
    # «задано» фиксируется только строками-вопросами (с «?»).
    filtered = filter_asked_questions(
        ["Какая у вас температура?"],
        {},
        ["38,0 °C и/или выраженная ломота, внезапное начало и/или сухой кашель"],
    )
    assert filtered == ["Какая у вас температура?"]


def test_filter_and_fallback_respect_asked_topics():
    assert filter_asked_questions(
        ["Болит ли голова?"], {}, [], asked_topics={"headache"}
    ) == []
    questions = fallback_questions({}, [], asked_topics={"temperature", "muscle_pain"})
    assert "ломота" not in questions[0].lower()
    assert "температур" not in questions[0].lower()


def test_topics_for_question_maps_stems_to_topics():
    assert topics_for_question("Есть ли кашель и болит ли горло?") == {"cough", "sore_throat"}
    assert topics_for_question("Какая у вас температура?") == {"temperature"}
    assert topics_for_question("Как вы себя чувствуете?") == set()


def test_fallback_includes_new_topics_when_unknown():
    questions = fallback_questions({}, [], limit=20)
    lowered = [q.lower() for q in questions]
    assert any("насморк" in q for q in lowered)
    assert any("внезап" in q for q in lowered)
    assert any("хронич" in q for q in lowered)


def test_fallback_skips_onset_and_risk_when_known_topics():
    questions = fallback_questions(
        {},
        [],
        limit=10,
        known_topics={"onset_speed", "age", "pregnancy", "chronic_conditions", "immunocompromised"},
    )
    lowered = [q.lower() for q in questions]
    assert not any("внезап" in q for q in lowered)
    assert not any("хронич" in q for q in lowered)
    assert not any("беремен" in q for q in lowered)
    assert not any("сколько вам лет" in q for q in lowered)


class FakeLLMService:
    def __init__(self, payload):
        self.payload = payload
        self.calls = 0

    async def chat(self, messages):
        self.calls += 1
        return dict(self.payload)

    async def chat_stream(self, messages):
        self.calls += 1
        text = json.dumps(self.payload, ensure_ascii=False)
        for i in range(0, len(text), 12):
            yield text[i:i + 12]


@pytest.fixture()
def make_client():
    def factory(llm, **settings_kwargs):
        settings = Settings(llm_provider="mock", **settings_kwargs)
        return TestClient(create_app(settings=settings, llm_service=llm))

    return factory


def _send(ws, text):
    ws.send_json({"type": "user_message", "message_id": uuid.uuid4().hex, "message": text})


def _collect(ws, until_type, max_events=30):
    events = []
    for _ in range(max_events):
        event = ws.receive_json()
        events.append(event)
        if event.get("type") == until_type:
            break
    return events


def _uncertain_payload(questions):
    return {
        "classification": "uncertain",
        "symptoms": [],
        "duration": None,
        "temperature": None,
        "missing_information": [],
        "next_questions": questions,
        "recommendation": "in_person_doctor_visit",
        "explanation": "Недостаточно данных для оценки.",
        "conversation_finished": False,
    }


def test_websocket_filters_duplicate_questions(make_client):
    fake = FakeLLMService(_uncertain_payload([
        "Кашляете ли вы?",
        "Болит ли горло?",
        "Как началась болезнь — внезапно или постепенно?",
        "Какая у вас температура?",
    ]))
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/dup-filter-1") as ws:
        ws.receive_json()
        _send(ws, "пару дней назад заболел. Кашля нет. Горло болит.")
        events = _collect(ws, "assistant_message", max_events=200)
        reply = events[-1]["reply"]
        assert "Какая у вас температура?" in reply
        assert "Кашляете ли вы?" not in reply
        assert "Болит ли горло?" not in reply
        assert "внезапно или постепенно" not in reply


def test_websocket_does_not_ask_onset_when_duration_already_given(make_client):
    fake = FakeLLMService(_uncertain_payload([
        "Какая у вас температура сейчас или была за последние дни?",
        "Как быстро появились симптомы: внезапно, в течение нескольких часов, или постепенно в течение 1–2 дней?",
        "Есть ли у вас кашель?",
        "Есть ли ломота или боль в мышцах?",
    ]))
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/duration-onset-1") as ws:
        ws.receive_json()
        # «С неделю назад» — длительность известна, но onset_speed не
        # распознан: вопрос о внезапности переспрашивать не нужно.
        _send(ws, "заболел с неделю назад. горло болит")
        events = _collect(ws, "assistant_message", max_events=200)
        reply = events[-1]["reply"]
        assert "Какая у вас температура" in reply
        assert "Есть ли у вас кашель?" in reply
        assert "Есть ли ломота или боль в мышцах?" in reply
        assert "Как быстро появились симптомы" not in reply


class CyclingQuestionsLLMService(FakeLLMService):
    """Каждый ход — новый вопрос по неотвеченной теме."""

    def __init__(self):
        self.batches = [
            ["Есть ли у вас кашель?"],
            ["Есть ли ломота в мышцах?"],
            ["Есть ли у вас озноб?"],
        ]
        self.calls = 0

    async def chat(self, messages):
        self.calls += 1
        return _uncertain_payload(self.batches[min(self.calls - 1, len(self.batches) - 1)])

    async def chat_stream(self, messages):
        self.calls += 1
        text = json.dumps(_uncertain_payload(self.batches[min(self.calls - 1, len(self.batches) - 1)]), ensure_ascii=False)
        for i in range(0, len(text), 12):
            yield text[i:i + 12]


def test_websocket_does_not_finish_on_third_turn_while_key_topics_remain(make_client):
    client = make_client(CyclingQuestionsLLMService())
    with client.websocket_connect("/ws/chat/backstop-remaining-1") as ws:
        ws.receive_json()
        for text in ("Привет", "Мне нехорошо", "Температура 37.6"):
            _send(ws, text)
            events = _collect(ws, "assistant_message", max_events=200)
        final = events[-1]
        # Третий ход не должен обрывать опрос: горло, озноб и утомляемость
        # ещё не спрошены, поэтому backstop подставляет fallback-вопросы.
        assert final["conversation_finished"] is False
        assert "Болит ли горло?" in final["reply"]
        assert "Есть ли у вас озноб" in final["reply"]
        assert "Есть ли сильная усталость" in final["reply"]


class AllTopicsLLMService(FakeLLMService):
    """Три хода покрывают все ключевые темы; четвёртый повторяет последние."""

    def __init__(self):
        self.batches = [
            [
                "Какая у вас температура?",
                "Есть ли у вас кашель?",
                "Болит ли горло?",
                "Болит ли у вас голова?",
            ],
            [
                "Есть ли ломота в мышцах?",
                "Есть ли у вас озноб?",
                "Есть ли сильная усталость или слабость?",
                "Есть ли насморк или заложенность носа?",
            ],
            [
                "Как началась болезнь — внезапно или постепенно?",
                "Сколько вам лет, и есть ли хронические заболевания, беременность или ослабленный иммунитет?",
            ],
        ]
        self.calls = 0

    async def chat(self, messages):
        self.calls += 1
        return _uncertain_payload(self.batches[min(self.calls - 1, len(self.batches) - 1)])

    async def chat_stream(self, messages):
        self.calls += 1
        text = json.dumps(
            _uncertain_payload(self.batches[min(self.calls - 1, len(self.batches) - 1)]),
            ensure_ascii=False,
        )
        for i in range(0, len(text), 12):
            yield text[i:i + 12]


def test_websocket_finishes_when_all_key_topics_asked(make_client):
    client = make_client(AllTopicsLLMService())
    with client.websocket_connect("/ws/chat/backstop-exhausted-1") as ws:
        ws.receive_json()
        for _turn in range(6):
            _send(ws, "Мне нехорошо" if _turn else "Привет")
            events = _collect(ws, "assistant_message", max_events=200)
            if events[-1]["conversation_finished"]:
                break
        else:
            pytest.fail("Диалог не завершился после исчерпания ключевых тем")
        # Все ключевые темы заданы — опрос завершён, а не зациклен.
        assert events[-1]["conversation_finished"] is True



def test_session_state_defaults_for_asked_topics_and_llm_turns():
    session = SessionState(session_id="defaults-1")
    assert session.asked_question_topics == set()
    assert session.llm_turn_count == 0


def test_clarification_does_not_advance_llm_turns(make_client):
    fake = FakeLLMService(_uncertain_payload(["Есть ли у вас кашель?"]))
    client = make_client(fake)
    with client.websocket_connect("/ws/chat/backstop-llm-turns") as ws:
        ws.receive_json()
        # Уточнение без вызова LLM не должно считаться ходом LLM.
        _send(ws, "С дыханием что-то странное")
        _collect(ws, "clarification_required", max_events=200)
        assert fake.calls == 0
        _send(ws, "Мне нехорошо")
        events = _collect(ws, "assistant_message", max_events=200)
        assert events[-1]["conversation_finished"] is False
        _send(ws, "Температура 37.6")
        events = _collect(ws, "assistant_message", max_events=200)
        assert events[-1]["conversation_finished"] is False
        _send(ws, "Ломоты нет")
        events = _collect(ws, "assistant_message", max_events=200)
        # Три хода LLM — но ключевые темы (горло, озноб, …) ещё не заданы,
        # поэтому диалог не завершается по счёту ходов.
        assert events[-1]["conversation_finished"] is False
        assert fake.calls == 3


def test_websocket_does_not_repeat_asked_topic_on_next_turn(make_client):
    class RepeatingLLMService(FakeLLMService):
        def __init__(self):
            self.calls = 0

        async def chat(self, messages):
            self.calls += 1
            return _uncertain_payload(["Какая у вас температура?", "Есть ли кашель?"])

        async def chat_stream(self, messages):
            self.calls += 1
            text = json.dumps(
                _uncertain_payload(["Какая у вас температура?", "Есть ли кашель?"]),
                ensure_ascii=False,
            )
            for i in range(0, len(text), 12):
                yield text[i:i + 12]

    client = make_client(RepeatingLLMService())
    with client.websocket_connect("/ws/chat/repeat-topic") as ws:
        ws.receive_json()
        _send(ws, "Привет")
        events = _collect(ws, "assistant_message", max_events=200)
        assert "Какая у вас температура?" in events[-1]["reply"]
        _send(ws, "Мне нехорошо")
        events = _collect(ws, "assistant_message", max_events=200)
        # Оба вопроса уже заданы на прошлом ходе — не повторять ни один,
        # а fallback подставит новые темы (начинается с ломоты).
        assert "температур" not in events[-1]["reply"].lower()
        assert "кашель" not in events[-1]["reply"].lower()
        assert "ломота" in events[-1]["reply"].lower()
