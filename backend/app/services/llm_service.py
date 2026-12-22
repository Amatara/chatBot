"""Интеграция с LLM через OpenAI-совместимый HTTP API (httpx).

Поддерживаются: передача системного промпта и истории, структурированный
JSON-ответ, валидация, таймауты, ограниченные повторы при временных ошибках
и streaming. Замена провайдера (OpenAI / Ollama / mock) не требует изменения
бизнес-логики: все вызовы идут через этот сервис.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import AsyncIterator, Optional

import httpx

from ..config import Settings, get_settings


class LLMError(Exception):
    """Общая ошибка LLM-сервиса."""


class LLMUnavailableError(LLMError):
    """LLM недоступна (сеть, таймаут, отсутствие ключа/провайдера)."""


class LLMResponseError(LLMError):
    """Некорректный или невалидный ответ LLM."""


def _extract_json(text: str) -> dict:
    """Извлекает JSON из ответа, устойчиво к обёртке в markdown ```json ... ```."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError as exc:
                raise LLMResponseError(f"Некорректный JSON от LLM: {exc}") from exc
        raise LLMResponseError("Ответ LLM не содержит JSON.")


class LLMService:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    @property
    def provider(self) -> str:
        return self.settings.effective_llm_provider

    # --- HTTP -----------------------------------------------------------

    def _client(self) -> httpx.AsyncClient:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key}"
        return httpx.AsyncClient(
            base_url=self.settings.llm_base_url_resolved,
            headers=headers,
            timeout=self.settings.llm_timeout,
        )

    def _reasoning_effort(self) -> Optional[str]:
        """Значение reasoning_effort для запроса, либо None — не отправлять.

        "auto" (по умолчанию) выбирает значение для провайдера/модели:
        LM Studio — "high" (у meta/muse-glimmer-1.5 разрешены только
        low..xhigh, "none" сервер игнорирует), Ollama — "none" (маппится
        в think=false), OpenAI gpt-5* — "none", o-серия — "low".
        Не-reasoning модели OpenAI (gpt-4o-mini и т.п.) параметр
        отклоняют (HTTP 400), поэтому для них — None. Явное значение в
        настройках переопределяет auto (кроме не-reasoning OpenAI);
        пустая строка — не отправлять параметр.
        """
        raw = self.settings.llm_reasoning_effort.strip().lower()
        if not raw:
            return None
        if self.provider == "openai":
            model = self.settings.llm_model.strip().lower()
            if raw == "auto":
                if model.startswith("gpt-5"):
                    return "none"
                if model.startswith(("o1", "o3", "o4")):
                    return "low"
                return None
            if model.startswith(("o1", "o3", "o4", "gpt-5")):
                return raw
            return None
        if raw == "auto":
            return "high" if self.provider == "lmstudio" else "none"
        return raw

    def _thinking_prefill(self, messages: list[dict]) -> Optional[str]:
        """Prefill начала ответа для отключения think-блока, либо None.

        Reasoning-модели генерируют reasoning_content, пока не началось
        видимое содержимое. Предзаполнив ответ ассистента "{" (наш ответ
        всегда JSON), модель сразу продолжает JSON и не думает вовсе.
        Сервер prefill в ответ не возвращает, поэтому _request_json и
        chat_stream дописывают его обратно. Только для локальных
        провайдеров (llama.cpp/Ollama понимают prefill); OpenAI и mock —
        без него, чтобы не рисковать HTTP 400.
        """
        if not self.settings.llm_disable_thinking or self.provider not in {"lmstudio", "ollama"}:
            return None
        if not messages or messages[-1].get("role") != "user":
            return None
        return "{"

    def _payload(self, messages: list[dict], stream: bool) -> dict:
        payload_messages = list(messages)
        prefill = self._thinking_prefill(messages)
        if prefill is not None:
            payload_messages = [*payload_messages, {"role": "assistant", "content": prefill}]
        payload: dict = {
            "model": self.settings.llm_model,
            "messages": payload_messages,
            "temperature": 0.2,
            "max_tokens": self.settings.llm_max_tokens,
            "stream": stream,
        }
        reasoning_effort = self._reasoning_effort()
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        # LM Studio отклоняет response_format={"type": "json_object"} (HTTP 400:
        # допускаются только json_schema/text). Для него строгий JSON
        # обеспечивается системным промптом и устойчивым _extract_json.
        if self.provider != "lmstudio":
            payload["response_format"] = {"type": "json_object"}
        return payload

    async def _request_json(self, messages: list[dict]) -> dict:
        """Не-streaming запрос с ограниченными повторами при временных ошибках."""
        last_error: Optional[Exception] = None
        for attempt in range(self.settings.llm_max_retries + 1):
            try:
                async with self._client() as client:
                    response = await client.post("/chat/completions", json=self._payload(messages, stream=False))
                    response.raise_for_status()
                data = response.json()
                content = data["choices"][0]["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    # Reasoning-модель могла потратить весь бюджет токенов
                    # на reasoning_content без content — пустой ответ
                    # временный, повторяем запрос как при других
                    # транзиентных ошибках, а не сдаёмся сразу.
                    if attempt < self.settings.llm_max_retries:
                        await asyncio.sleep(0.5 * (attempt + 1))
                        continue
                    raise LLMResponseError("Пустой ответ LLM.")
                # Сервер возвращает только продолжение prefill — дописываем
                # начало обратно, если модель его сама не вернула.
                prefill = self._thinking_prefill(messages)
                if prefill is not None and not content.lstrip().startswith("{"):
                    content = prefill + content
                return _extract_json(content)
            except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                last_error = exc
                if attempt < self.settings.llm_max_retries:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                raise LLMUnavailableError(f"LLM недоступна: {exc}") from exc
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code >= 500 and attempt < self.settings.llm_max_retries:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                raise LLMError(f"Ошибка LLM API: HTTP {exc.response.status_code}") from exc
            except (KeyError, IndexError, TypeError) as exc:
                raise LLMResponseError(f"Неожиданный формат ответа LLM: {exc}") from exc
        raise LLMUnavailableError(f"LLM недоступна: {last_error}")

    async def chat_stream(self, messages: list[dict]) -> AsyncIterator[str]:
        """Streaming: поочередно отдаёт фрагменты сырого ответа LLM."""
        if self.provider == "mock":
            # Mock-провайдер отдаёт готовый JSON фрагментами (для демо/тестов).
            text = json.dumps(self._mock_payload(messages), ensure_ascii=False)
            for chunk in re.findall(r".{1,12}", text):
                yield chunk
            return
        prefill = self._thinking_prefill(messages)
        try:
            async with self._client() as client:
                async with client.stream(
                    "POST", "/chat/completions", json=self._payload(messages, stream=True)
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        payload = line.removeprefix("data:").strip()
                        if payload == "[DONE]":
                            break
                        try:
                            event = json.loads(payload)
                            delta = event["choices"][0]["delta"].get("content", "")
                        except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                            continue
                        if delta:
                            # Сервер не возвращает prefill в потоке — отдаём
                            # его первым, чтобы буфер стрима оставался JSON.
                            if prefill is not None and not delta.lstrip().startswith("{"):
                                yield prefill
                            prefill = None
                            yield delta
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
            raise LLMUnavailableError(f"LLM недоступна: {exc}") from exc
        except httpx.HTTPStatusError as exc:
            raise LLMError(f"Ошибка LLM API: HTTP {exc.response.status_code}") from exc

    async def chat(self, messages: list[dict]) -> dict:
        if self.provider == "mock":
            return self._mock_payload(messages)
        return await self._request_json(messages)

    # --- Mock-провайдер (демо без API-ключа) -----------------------------

    def _mock_payload(self, messages: list[dict]) -> dict:
        """Детерминированная демонстрационная логика по контексту запроса.

        Используется только когда не задан API-ключ (LLM_PROVIDER=mock).
        Это НЕ медицинская классификация: при недостатке данных возвращает
        uncertain, никогда не ставит диагноз и всегда рекомендует врача.
        """
        context = ""
        for message in reversed(messages):
            if message.get("role") == "user":
                context = str(message.get("content", ""))
                break
        # Контекст симптомов передаётся в последнем сообщении как JSON-блок.
        symptoms: list[str] = []
        match = re.search(r"\{\"symptoms_present\"[^}]*\}", context)
        if match:
            try:
                symptoms = json.loads(match.group(0)).get("symptoms_present", [])
            except json.JSONDecodeError:
                symptoms = []
        flu_set = {"temperature", "chills", "cough", "sore_throat", "headache", "muscle_pain", "fatigue"}
        flu_hits = [s for s in symptoms if s in flu_set]
        if len(flu_hits) >= 3:
            classification, questions = "flu_like", []
        elif symptoms and not flu_hits:
            classification, questions = "not_flu_like", []
        else:
            # Недостаточно данных (в т.ч. симптомов ещё не сообщали): пакет вопросов.
            classification = "uncertain"
            questions = [
                "Как давно появились симптомы?",
                "Какая у вас сейчас температура?",
                "Есть ли ломота или боль в мышцах и суставах?",
            ]
        return {
            "classification": classification,
            "symptoms": flu_hits,
            "duration": None,
            "temperature": "elevated" if "temperature" in symptoms else "unknown",
            "missing_information": [] if classification != "uncertain" else ["duration"],
            "next_questions": questions,
            "recommendation": "in_person_doctor_visit",
            "explanation": "Демонстрационная оценка по извлечённым признакам (mock-провайдер).",
            "conversation_finished": classification in {"flu_like", "not_flu_like"},
        }
