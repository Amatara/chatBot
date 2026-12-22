"""Анализатор симптомов на основе основной LLM.

Собирает системный промпт + историю + извлечённые NLP-признаки, валидирует
структурированный JSON-ответ. LLM не передаётся управление экстренным
состоянием: classification/recommendation проверяются, но опасность
определяется только Danger Checker до вызова LLM.
"""

from __future__ import annotations

import json
import logging
from typing import AsyncIterator, Optional

from pydantic import ValidationError

from ..prompts.system_prompt import SYSTEM_PROMPT
from ..schemas.chat import ChatMessage, SessionState
from ..schemas.symptoms import LLMAnalysis, NLPAnalysis
from .llm_service import LLMError, LLMResponseError, LLMService, LLMUnavailableError, _extract_json

logger = logging.getLogger(__name__)


def _accumulated_context(session: SessionState) -> dict:
    return {
        "accumulated_symptoms": {
            concept: symptom.status for concept, symptom in session.accumulated_symptoms.items()
        },
        "onset_speed": session.onset_speed,
        "symptom_duration_days_max": session.symptom_duration_days_max,
        "fever_high_seen": session.fever_high_seen,
        "fever_duration_days_max": session.fever_duration_days_max,
        "age_years": session.age_years,
        "pregnancy": session.pregnancy,
        "chronic_conditions": list(session.chronic_conditions),
        "immunocompromised": session.immunocompromised,
    }


# Человекочитаемые подписи тем вопросов и накопленных признаков для блока
# «уже спрошено / уже известно». Порядок — порядок приоритета опроса.
_TOPIC_LABELS: tuple[tuple[str, str], ...] = (
    ("temperature", "температура"),
    ("cough", "кашель"),
    ("sore_throat", "боль в горле"),
    ("headache", "головная боль"),
    ("muscle_pain", "ломота / боль в мышцах"),
    ("chills", "озноб"),
    ("fatigue", "усталость / слабость"),
    ("nasal_congestion", "насморк / заложенность носа"),
    ("onset_speed", "внезапность начала болезни"),
    ("risk_factors", "возраст, беременность, хронические болезни, иммунитет"),
)

_CONCEPT_LABELS: dict[str, str] = {
    "temperature": "температура",
    "cough": "кашель",
    "sore_throat": "боль в горле",
    "headache": "головная боль",
    "muscle_pain": "ломота в мышцах",
    "chills": "озноб",
    "fatigue": "усталость",
    "nasal_congestion": "насморк",
    "shortness_of_breath": "одышка",
    "confusion": "спутанность сознания",
    "abdominal_pain": "боль в животе / тошнота / рвота",
    "general_malaise": "общее недомогание",
}


def _covered_topics_text(session: SessionState) -> str:
    """Человекочитаемый блок «уже спрошено / уже известно» для LLM.

    JSON-контекст даёт факты, но не говорит модели, что тема уже затронута
    или уже спрашивалась: этот блок перечисляет заданные темы и известные
    факты обычным языком, чтобы модель не переспрашивала их в новой
    формулировке.
    """
    lines = ["[Уже спрошено и уже известно — не задавай вопросы по этим темам повторно:]"]
    asked = [label for topic, label in _TOPIC_LABELS if topic in session.asked_question_topics]
    if asked:
        lines.append(f"Уже заданные темы: {', '.join(asked)}.")
    known: list[str] = []
    for concept in sorted(session.accumulated_symptoms):
        symptom = session.accumulated_symptoms[concept]
        label = _CONCEPT_LABELS.get(concept, concept)
        status = {"present": "есть", "absent": "нет"}.get(symptom.status, "неизвестно")
        known.append(f"{label} — {status}")
    if session.onset_speed:
        known.append(
            "начало болезни: " + ("внезапное" if session.onset_speed == "sudden" else "постепенное")
        )
    if session.age_years is not None:
        known.append(f"возраст: {session.age_years} лет")
    if session.pregnancy is not None:
        known.append(f"беременность: {'да' if session.pregnancy else 'нет'}")
    if session.chronic_conditions:
        known.append(f"хронические болезни: {', '.join(session.chronic_conditions)}")
    if session.immunocompromised:
        known.append("иммунитет ослаблен")
    if session.symptom_duration_days_max is not None:
        # Длительность — косвенный ответ о времени начала: пользователь уже
        # сказал, когда заболел, вопрос о внезапности не переспрашиваем.
        lines.append(
            f"Пользователь уже сказал, когда заболел: симптомы длятся "
            f"{session.symptom_duration_days_max} дн. — вопрос о внезапности "
            "начала не задавай повторно."
        )
    if known:
        lines.append(f"Уже известно: {'; '.join(known)}.")
    if not asked and not known and session.symptom_duration_days_max is None:
        lines.append("Пока ничего не известно, вопросы ещё не задавались.")
    return "\n".join(lines)


def build_messages(
    session: SessionState,
    user_text: str,
    extracted: dict,
) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    history_items = session.history[-12:]
    # WebSocket добавляет текущее сообщение в историю до вызова анализатора;
    # не дублируем его — финальный user-ход ниже уже содержит текст.
    if history_items and history_items[-1].role == "user" and history_items[-1].content == user_text:
        history_items = history_items[:-1]
    for item in history_items:
        messages.append({"role": item.role, "content": item.content})
    context_block = (
        f"\n\n[Структурированный контекст от NLP-модуля, JSON]: {json.dumps(extracted, ensure_ascii=False)}"
        f"\n\n[Накопленный контекст за всю беседу, JSON]: {json.dumps(_accumulated_context(session), ensure_ascii=False)}"
        f"\n\n{_covered_topics_text(session)}"
    )
    messages.append({"role": "user", "content": user_text + context_block})
    return messages


class SymptomAnalyzer:
    def __init__(self, llm_service: LLMService) -> None:
        self.llm = llm_service
        self.last_analysis: Optional[LLMAnalysis] = None

    async def analyze(
        self, session: SessionState, user_text: str, extracted: dict
    ) -> LLMAnalysis:
        """Не-streaming анализ с валидацией JSON."""
        messages = build_messages(session, user_text, extracted)
        try:
            data = await self.llm.chat(messages)
            self.last_analysis = LLMAnalysis.model_validate(data)
            return self.last_analysis
        except ValidationError as exc:
            raise LLMResponseError(f"Некорректный ответ LLM: {exc}") from exc

    async def stream(
        self, session: SessionState, user_text: str, extracted: dict
    ) -> AsyncIterator[str]:
        """Streaming: отдаёт фрагменты сырого ответа; по завершении парсит JSON.

        После полного перебора генератора в self.last_analysis будет валидный
        LLMAnalysis (или будет возбуждено исключение).
        """
        messages = build_messages(session, user_text, extracted)
        buffer: list[str] = []
        try:
            async for delta in self.llm.chat_stream(messages):
                buffer.append(delta)
                yield delta
        except (LLMUnavailableError, LLMError):
            raise
        except Exception as exc:  # сетевые ошибки при streaming
            raise LLMUnavailableError(f"LLM недоступна: {exc}") from exc
        full_text = "".join(buffer)
        if not full_text.strip():
            # Reasoning-модель могла потратить бюджет токенов на
            # reasoning_content без единого content-дельты. Один повтор
            # не-стриминговым запросом (у него есть повторы при временных
            # ошибках) вместо технического ответа пользователю.
            logger.warning("Streaming LLM returned no content; retrying non-streaming.")
            try:
                self.last_analysis = LLMAnalysis.model_validate(await self.llm.chat(messages))
            except ValidationError as exc:
                raise LLMResponseError(f"Некорректный ответ LLM: {exc}") from exc
            return
        try:
            self.last_analysis = LLMAnalysis.model_validate(_extract_json(full_text))
        except ValidationError as exc:
            raise LLMResponseError(f"Некорректный ответ LLM: {exc}") from exc
