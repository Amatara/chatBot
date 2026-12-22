"""Тесты SymptomAnalyzer с fake-LLM (без сети)."""

import asyncio
import json

import pytest

from app.config import Settings
from app.main import create_app
from app.services.llm_service import LLMUnavailableError
from app.services.symptom_analyzer import SymptomAnalyzer


class FakeLLMService:
    """Подменяет LLM: возвращает фиксированный JSON, считает вызовы."""

    def __init__(self, payload=None, fail=False):
        self.calls = 0
        self.fail = fail
        self.payload = payload or {
            "classification": "flu_like",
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
        return dict(self.payload)

    async def chat_stream(self, messages):
        self.calls += 1
        if self.fail:
            raise LLMUnavailableError("fake unavailable")
        text = json.dumps(self.payload, ensure_ascii=False)
        for i in range(0, len(text), 10):
            yield text[i:i + 10]


def _session():
    app = create_app(Settings(llm_provider="mock"))
    session, _ = app.state.conversation_manager.get_or_create("test-session")
    return session


def test_analyzer_validates_json():
    analyzer = SymptomAnalyzer(FakeLLMService())
    analysis = asyncio.run(analyzer.analyze(_session(), "кашель", {"symptoms_present": ["cough"]}))
    assert analysis.classification == "flu_like"
    assert analysis.recommendation == "in_person_doctor_visit"


def test_analyzer_stream_parses_final_json():
    async def run():
        analyzer = SymptomAnalyzer(FakeLLMService())
        deltas = []
        async for delta in analyzer.stream(_session(), "кашель", {"symptoms_present": ["cough"]}):
            deltas.append(delta)
        assert deltas  # потоковые фрагменты получены
        assert analyzer.last_analysis is not None
        assert analyzer.last_analysis.classification == "flu_like"

    asyncio.run(run())


def test_analyzer_propagates_unavailable():
    analyzer = SymptomAnalyzer(FakeLLMService(fail=True))
    with pytest.raises(LLMUnavailableError):
        asyncio.run(analyzer.analyze(_session(), "кашель", {}))
