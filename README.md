# Грипп — ИИ-помощник

Информационный fullstack-прототип чат-бота по теме гриппа.

> **Важно:** это не медицинский диагностический инструмент. Бот не ставит диагнозы,
> не назначает лечение и не рекомендует препараты. Он даёт предварительную оценку
> сходства симптомов с типичной картиной гриппа и рекомендует обратиться к врачу.
> Прототип не сертифицирован и не прошёл клиническую валидацию.

## Архитектура

```
React Frontend (TypeScript, Vite)  <->  WebSocket  <->  FastAPI Backend (Python 3.11+)
                                                              |  HTTP/HTTPS (httpx)
                                                              v
                                                           LLM API (OpenAI / Ollama)
```

- Все сообщения чата идут только через WebSocket `/ws/chat/{session_id}`.
- API-ключи LLM хранятся только на backend.
- Перед каждым обращением к LLM backend выполняет NLP-анализ и программную
  проверку опасных признаков. При опасности LLM не вызывается.
- Streaming: фрагменты ответа LLM передаются через события `assistant_delta`,
  финальный валидированный ответ — через `assistant_message`.

## Быстрый старт

```bash
cp .env.example .env   # при необходимости: LLM_API_KEY и т.д.
docker compose up --build
```

- Frontend: http://localhost:8080
- Backend health: http://localhost:8000/api/health

Без `LLM_API_KEY` автоматически используется `mock`-провайдер — детерминированная
демо-логика по извлечённым признакам (не медицинская классификация). Для реальной
LLM укажите `LLM_PROVIDER=openai` (или `ollama`) и `LLM_API_KEY`.

## Локальная разработка

Backend:

```bash
cd backend
pip install -r requirements.txt
PYTHONPATH=. uvicorn app.main:app --reload --port 8000
```

Frontend (dev-сервер с прокси `/api` и `/ws` на localhost:8000):

```bash
cd frontend
npm install
npm run dev   # http://localhost:5173
```

## Тесты

```bash
cd backend
PYTHONPATH=. python -m pytest tests/ -q
```

Тесты безопасности работают без реальной LLM (fake-объект вместо сервиса).
Покрыты сценарии из плана: flu_like, uncertain, длительная лихорадка, одышка,
спутанность, not_flu_like, опасность в позднем сообщении, отрицания,
неоднозначность дыхания, симптом у другого человека, недоступность LLM,
сохранение экстренного режима, переподключение, streaming, дедупликация,
опечатки, гипотетические и прошедшие состояния.

## Структура

```
backend/app/
  api/          # websocket.py, health.py
  schemas/      # Pydantic-схемы чата, симптомов, WS-событий
  services/     # nlp_parser, danger_checker, conversation_manager,
                # symptom_extractor, symptom_analyzer, llm_service,
                # response_generator
  prompts/      # system_prompt.py
frontend/src/
  components/ hooks/ services/ types/ styles/
```

## Безопасность

- Проверка `session_id`, размера сообщения, валидация всех WS-событий.
- Ограничение частоты сообщений, дедупликация по `message_id`.
- Экстренный режим не сбрасывается обычными сообщениями; выход — только новая сессия.
- Сессии хранятся в памяти с TTL (`SESSION_TTL_SECONDS`); при перезапуске backend
  они теряются — переход на Redis изолирован в `conversation_manager.py`.
- Текст медицинских диалогов не записывается в технические логи.
- Порог «высокой» температуры (`HIGH_TEMP_THRESHOLD_C`) вынесен в конфигурацию
  и должен подтверждаться медицинским источником.

## Ограничения прототипа

- NLP работает на правилах/регулярных выражениях; режим `NLP_MODE=transformer`
  зарезервирован — при недоступности модели используется fallback на правила,
  а неоднозначные случаи помечаются `unknown`.
- Классификация `flu_like` / `not_flu_like` / `uncertain` — эвристическая
  оценка LLM по описанию, а не диагноз.
- Mock-провайдер предназначен только для демонстрации без API-ключа.
