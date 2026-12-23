"""WebSocket endpoint `/ws/chat/{session_id}`.

Порядок обработки каждого сообщения (обязательный):
сессия и message_id -> NLP -> извлечение симптомов -> Danger Checker ->
(опасность) экстренный сценарий без LLM | (неоднозначность) уточнение |
основная LLM через HTTPS -> ответ через WebSocket.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import deque

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from ..schemas.chat import SessionState
from ..schemas.websocket_events import (
    AssistantDelta,
    AssistantMessage,
    ClarificationRequired,
    ErrorEvent,
    ProcessingEvent,
    SafetyAlert,
    SessionResetEvent,
    UserMessage,
    event_to_dict,
)
from ..services.conversation_manager import ConversationManager
from ..services.danger_checker import DangerChecker
from ..services.llm_service import LLMError, LLMResponseError, LLMUnavailableError
from ..services.nlp_parser import NLPParser
from ..services.response_generator import (
    EMERGENCY_NUMBERS,
    GREETING,
    LLM_UNAVAILABLE_REPLY,
    build_assistant_reply,
    build_emergency_reminder,
    build_safety_reply,
    deterministic_final_classification,
    fallback_questions,
    filter_asked_questions,
    topics_for_question,
    unanswered_key_topics,
)
from ..services.symptom_analyzer import SymptomAnalyzer
from ..services.symptom_extractor import SymptomExtractor

router = APIRouter()
logger = logging.getLogger(__name__)

SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _is_valid_session_id(session_id: str) -> bool:
    return bool(SESSION_ID_PATTERN.match(session_id))


class _RateLimiter:
    """Простая защита от флуда: максимум N сообщений в минуту на соединение."""

    def __init__(self, limit: int, window_seconds: int = 60) -> None:
        self.limit = limit
        self.window = window_seconds
        self._stamps: deque[float] = deque()

    def allow(self, now: float) -> bool:
        while self._stamps and now - self._stamps[0] > self.window:
            self._stamps.popleft()
        if len(self._stamps) >= self.limit:
            return False
        self._stamps.append(now)
        return True


async def _send(websocket: WebSocket, event) -> None:
    await websocket.send_json(event_to_dict(event))


def _known_topics_from_session(session: SessionState) -> set[str]:
    topics: set[str] = set()
    if session.onset_speed is not None:
        topics.add("onset_speed")
    if session.symptom_duration_days_max is not None:
        # «Когда заболел» уже известно — тема начала закрыта.
        topics.add("onset_speed")
    # Каждый фактор риска — отдельная тема: знание одного не закрывает остальные.
    if session.age_years is not None:
        topics.add("age")
    if session.pregnancy is not None:
        topics.add("pregnancy")
    if session.chronic_conditions:
        topics.add("chronic_conditions")
    if session.immunocompromised:
        topics.add("immunocompromised")
    return topics


async def _handle_user_message(
    websocket: WebSocket,
    session: SessionState,
    message_id: str,
    text: str,
    rate_limiter: _RateLimiter,
) -> None:
    if ConversationManager.is_duplicate(session, message_id):
        return  # дубль при переподключении
    ConversationManager.mark_processed(session, message_id)

    nlp_parser: NLPParser = websocket.app.state.nlp_parser
    danger_checker: DangerChecker = websocket.app.state.danger_checker
    extractor: SymptomExtractor = websocket.app.state.symptom_extractor
    settings = websocket.app.state.settings

    # Danger Checker — первым, до rate-limit и лимита длины: опасное сообщение не должно теряться.
    analysis = nlp_parser.parse(text)
    ConversationManager.record_analysis(session, analysis)
    extracted = extractor.extract(analysis)

    danger = danger_checker.check(analysis, session)
    if danger.danger_detected:
        ConversationManager.set_emergency(session, danger.danger_type or "unknown", danger.danger_subject)
        reply = build_safety_reply(subject=danger.danger_subject)
        ConversationManager.add_message(session, "assistant", reply)
        await _send(
            websocket,
            SafetyAlert(
                message_id=message_id,
                reply=reply,
                danger_type=danger.danger_type,
                danger_subject=danger.danger_subject,
                emergency_numbers=EMERGENCY_NUMBERS,
            ),
        )
        return

    # Экстренный режим: без LLM и без сброса состояния.
    if session.emergency_mode:
        await _send(
            websocket,
            SafetyAlert(
                message_id=message_id,
                reply=build_emergency_reminder(),
                danger_type=session.danger_type,
                danger_subject=session.danger_subject,
                emergency_numbers=EMERGENCY_NUMBERS,
            ),
        )
        return

    if not rate_limiter.allow(time.time()):
        await _send(websocket, ErrorEvent(message_id=message_id, detail="Слишком много сообщений. Подождите немного и попробуйте ещё раз."))
        return
    if len(text) > settings.max_message_length:
        await _send(websocket, ErrorEvent(message_id=message_id, detail="Сообщение слишком длинное."))
        return

    await _send(websocket, ProcessingEvent(message_id=message_id))
    ConversationManager.add_message(session, "user", text)

    if danger.requires_clarification and danger.clarification_question:
        ConversationManager.add_message(session, "assistant", danger.clarification_question)
        await _send(
            websocket,
            ClarificationRequired(message_id=message_id, reply=danger.clarification_question),
        )
        return

    analyzer = SymptomAnalyzer(websocket.app.state.llm_service)
    try:
        if settings.llm_streaming:
            try:
                async for delta in analyzer.stream(session, text, extracted):
                    await _send(websocket, AssistantDelta(message_id=message_id, delta=delta))
                if analyzer.last_analysis is None:
                    raise LLMUnavailableError("LLM не вернула валидный ответ.")
                llm_analysis = analyzer.last_analysis
            except LLMResponseError as exc:
                # Стрим завершился, но JSON не распарсился — один повтор не-стриминговым запросом.
                # Локальная модель без response_format может вернуть лишнее.
                logger.warning("Streaming LLM response invalid (%s); retrying non-streaming.", exc)
                llm_analysis = await analyzer.analyze(session, text, extracted)
        else:
            llm_analysis = await analyzer.analyze(session, text, extracted)
    except (LLMUnavailableError, LLMResponseError) as exc:
        # JSON от LLM не получен (в streaming дельты уже ушли клиенту) —
        # безопасное техническое сообщение вместо ошибки после частичного вывода.
        logger.warning("LLM analysis failed: %s", exc)
        ConversationManager.add_message(session, "assistant", LLM_UNAVAILABLE_REPLY)
        await _send(
            websocket,
            AssistantMessage(
                message_id=message_id,
                reply=LLM_UNAVAILABLE_REPLY,
                classification="uncertain",
                recommendation="in_person_doctor_visit",
                llm_unavailable=True,
            ),
        )
        return
    except LLMError as exc:
        logger.warning("LLM API error: %s", exc)
        await _send(websocket, ErrorEvent(message_id=message_id))
        return

    # Ход LLM считаем ровно один раз (clarification / недоступность выше уже return).
    session.llm_turn_count += 1

    # LLM подставляет то, что NLP не распарсил (дня N назад и т.п.) и
    # исправляет явные ошибки разбора текущего сообщения —
    # см. ConversationManager.merge_llm_facts.
    ConversationManager.merge_llm_facts(session, llm_analysis, analysis)

    # Детерминированно отсекаем переспросы по накопленным признакам и заданным темам.
    assistant_history = [item.content for item in session.history if item.role == "assistant"]
    filtered_questions = filter_asked_questions(
        llm_analysis.next_questions,
        session.accumulated_symptoms,
        assistant_history,
        known_topics=_known_topics_from_session(session),
        asked_topics=session.asked_question_topics,
    )
    if filtered_questions != llm_analysis.next_questions:
        llm_analysis = llm_analysis.model_copy(update={"next_questions": filtered_questions})

    # «Недостаточно данных»: пока есть неопрошенные ключевые темы,
    # опрос не обрываем — подставляем fallback-пакет. Завершаем только
    # когда fallback пуст (все темы закрыты) либо после трёх ходов LLM
    # при отсутствии неопрошенных тем. Раньше счётчик ходов >= 3 всегда
    # обрывал диалог, даже если ключевые темы ещё не были заданы.
    if llm_analysis.classification == "uncertain" and (
        session.llm_turn_count >= 3
        or (not llm_analysis.next_questions and not llm_analysis.conversation_finished)
    ):
        questions = fallback_questions(
            session.accumulated_symptoms,
            assistant_history,
            known_topics=_known_topics_from_session(session),
            asked_topics=session.asked_question_topics,
        )
        if questions:
            llm_analysis = llm_analysis.model_copy(
                update={"conversation_finished": False, "next_questions": questions}
            )
        else:
            llm_analysis = llm_analysis.model_copy(
                update={"conversation_finished": True, "next_questions": []}
            )

    # Запоминаем темы отправляемых вопросов (после всех мутаций) — не переспрашивать.
    if not llm_analysis.conversation_finished:
        for question in llm_analysis.next_questions:
            session.asked_question_topics.update(topics_for_question(question))

    # B+C: финальный ход без вопросов — детерминированный вердикт вместо
    # заевшего uncertain и раскрытие спрашенных, но неотвеченных тем.
    # Вердикт выводим только по зафиксированным фактам сессии.
    unanswered: tuple[str, ...] = ()
    if llm_analysis.conversation_finished and not llm_analysis.next_questions:
        if llm_analysis.classification == "uncertain":
            verdict = deterministic_final_classification(session)
            if verdict is not None:
                llm_analysis = llm_analysis.model_copy(update={"classification": verdict})
        unanswered = tuple(unanswered_key_topics(session))

    reply = build_assistant_reply(llm_analysis, unanswered_topics=unanswered)
    ConversationManager.add_message(session, "assistant", reply)
    await _send(
        websocket,
        AssistantMessage(
            message_id=message_id,
            reply=reply,
            classification=llm_analysis.classification,
            recommendation=llm_analysis.recommendation,
            conversation_finished=llm_analysis.conversation_finished,
        ),
    )


@router.websocket("/ws/chat/{session_id}")
async def chat_websocket(websocket: WebSocket, session_id: str) -> None:
    if not _is_valid_session_id(session_id):
        await websocket.close(code=1008)
        return

    manager: ConversationManager = websocket.app.state.conversation_manager
    settings = websocket.app.state.settings
    session, is_new = manager.get_or_create(session_id)

    await websocket.accept()
    rate_limiter = _RateLimiter(settings.rate_limit_per_minute)

    if is_new:
        ConversationManager.add_message(session, "assistant", GREETING)
        await _send(websocket, AssistantMessage(message_id=None, reply=GREETING))

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                await _send(websocket, ErrorEvent(detail="Некорректный JSON."))
                continue
            if not isinstance(payload, dict):
                await _send(websocket, ErrorEvent(detail="Ожидается JSON-объект."))
                continue

            event_type = payload.get("type")
            if event_type == "reset":
                session = manager.reset(session_id)
                ConversationManager.add_message(session, "assistant", GREETING)
                await _send(websocket, SessionResetEvent(session_id=session_id))
                await _send(websocket, AssistantMessage(message_id=None, reply=GREETING))
                continue
            if event_type == "resync":
                # Resync: сессия на backend, клиент пустой — приветствие только для пустой сессии,
                # в экстренном режиме повторно блокируем ввод предупреждением.
                if session.emergency_mode:
                    await _send(
                        websocket,
                        SafetyAlert(
                            message_id=None,
                            reply=build_emergency_reminder(),
                            danger_type=session.danger_type,
                            danger_subject=session.danger_subject,
                            emergency_numbers=EMERGENCY_NUMBERS,
                        ),
                    )
                elif not session.history:
                    ConversationManager.add_message(session, "assistant", GREETING)
                    await _send(websocket, AssistantMessage(message_id=None, reply=GREETING))
                continue
            if event_type != "user_message":
                await _send(websocket, ErrorEvent(detail=f"Неизвестный тип события: {event_type!r}."))
                continue

            try:
                incoming = UserMessage.model_validate(payload)
            except ValidationError:
                await _send(websocket, ErrorEvent(detail="Некорректное сообщение."))
                continue
            if not incoming.message.strip():
                continue
            await _handle_user_message(
                websocket, session, incoming.message_id, incoming.message.strip(), rate_limiter
            )
    except WebSocketDisconnect:
        # Сессия сохраняется до TTL; повторное подключение восстановит контекст.
        return
    except Exception:
        # Не логируем текст медицинских диалогов.
        try:
            await _send(websocket, ErrorEvent())
        except Exception:
            pass
