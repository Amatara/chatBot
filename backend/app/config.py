"""Конфигурация приложения.

Все настраиваемые параметры берутся из переменных окружения / файла `.env`.
API-ключи LLM хранятся только на backend и никогда не передаются во frontend.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Единственный .env — в корне проекта. Путь считаем от файла, а не от CWD,
# чтобы локальный uvicorn из backend/ и тесты брали тот же файл, что и Docker.
_ROOT_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_ROOT_ENV_FILE, env_file_encoding="utf-8", extra="ignore"
    )

    llm_provider: str = "openai"  # openai | ollama | lmstudio | mock
    llm_model: str = "gpt-4o-mini"
    llm_api_key: str = ""
    llm_base_url: str = ""  # пусто -> значение по умолчанию провайдера
    llm_timeout: float = 30.0
    llm_max_retries: int = 2
    llm_max_tokens: int = 3072  # запас для reasoning-моделей (LM Studio и др.)
    llm_streaming: bool = True
    # "auto": LM Studio — "high", Ollama/OpenAI gpt-5* — "none", o-серия — "low"; явное значение
    # (none | minimal | low | medium | high) переопределяет, пустая строка — не отправлять;
    # при llm_disable_thinking не имеет эффекта.
    llm_reasoning_effort: str = "auto"
    # Prefill начала ответа ("{") отключает think-блок reasoning-модели: модель продолжает JSON.
    # Только локальные провайдеры (lmstudio/ollama): сервис дописывает prefill обратно при парсинге;
    # OpenAI prefill не получает.
    llm_disable_thinking: bool = True

    nlp_mode: str = "rules"  # rules | transformer
    nlp_model_name: str = ""

    # Номера экстренной помощи захардкожены в response_generator.EMERGENCY_NUMBERS (112, 103) и не настраиваются через env.
    # Порог «высокой» температуры; значение подтверждается медицинским источником
    # и не является медицинской рекомендацией.
    high_temp_threshold_c: float = 38.0
    fever_duration_danger_days: int = 3

    session_ttl_seconds: int = 3600
    max_message_length: int = 2000
    rate_limit_per_minute: int = 30
    cors_origins: str = "*"

    @property
    def effective_llm_provider(self) -> str:
        """Если выбран облачный провайдер, но ключ не задан — используем mock.

        Это позволяет запустить прототип без API-ключа. Режим mock явно
        документируется и не претендует на медицинскую точность.
        Ollama и LM Studio не требуют API-ключа, поэтому для них fallback
        не применяется.
        """
        provider = self.llm_provider.strip().lower()
        if provider == "openai" and not self.llm_api_key:
            return "mock"
        return provider

    @property
    def llm_base_url_resolved(self) -> str:
        if self.llm_base_url:
            return self.llm_base_url.rstrip("/")
        if self.effective_llm_provider == "lmstudio":
            return "http://localhost:1234/v1"
        if self.effective_llm_provider == "ollama":
            return "http://localhost:11434/v1"
        return "https://api.openai.com/v1"


@lru_cache
def get_settings() -> Settings:
    return Settings()
