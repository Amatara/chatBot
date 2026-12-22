# Грипп — ИИ-помощник

Информационный прототип чат-бота по теме гриппа.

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
