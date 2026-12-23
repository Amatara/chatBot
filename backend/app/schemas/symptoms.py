"""Pydantic-схемы результатов NLP-анализа и ответов LLM."""

from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

# Верхняя граница пакета вопросов за один ход: 3–4 независимых вопроса (см. системный промпт).
# Больше — утомляет пользователя и повышает риск пропусков; один — затягивает опрос.
MAX_QUESTIONS_PER_TURN = 4

_QUESTION_MARKER_RE = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*")

SymptomStatus = Literal["present", "absent", "unknown"]
SymptomSubject = Literal["user", "other"]
SymptomTemporality = Literal["current", "past", "hypothetical"]


class DetectedSymptom(BaseModel):
    """Один извлечённый признак из свободного текста пользователя."""

    concept: str = Field(..., description="Машинный идентификатор понятия, напр. shortness_of_breath")
    status: SymptomStatus = Field(..., description="present / absent / unknown")
    subject: SymptomSubject = Field(default="user", description="user — пользователь, other — другой человек")
    temporality: SymptomTemporality = Field(default="current", description="current / past / hypothetical")
    evidence: str = Field(..., description="Исходная формулировка пользователя")


class NLPAnalysis(BaseModel):
    """Структурированный результат предварительной обработки текста."""

    detected_symptoms: list[DetectedSymptom] = Field(default_factory=list)
    danger_candidates: list[str] = Field(default_factory=list)
    requires_clarification: bool = False
    clarification_question: Optional[str] = None
    fever_duration_days: Optional[int] = Field(
        default=None, description="Длительность высокой температуры в днях, если указана"
    )
    fever_is_high: bool = Field(default=False, description="Есть ли указание на высокую температуру")
    onset_speed: Optional[Literal["sudden", "gradual"]] = Field(
        default=None, description="Скорость начала болезни: sudden / gradual"
    )
    symptom_duration_days: Optional[int] = Field(
        default=None, description="Длительность болезни в днях (отдельно от лихорадки)"
    )
    age_years: Optional[int] = Field(default=None, description="Возраст пользователя в годах")
    pregnancy: Optional[bool] = Field(default=None, description="Беременность: True/False, None — неизвестно")
    chronic_conditions: list[str] = Field(default_factory=list, description="Хронические болезни")
    immunocompromised: bool = Field(default=False, description="Ослабленный иммунитет")


class SymptomCorrection(BaseModel):
    """Статус симптома из текущего сообщения, зафиксированный LLM.

    Единственный канал статусов `absent` в состояние сессии: покрывает
    отрицания, которые NLP не распарсил (ответ «нет» на вопрос бота,
    в том числе короткий или пронумерованный).
    Только неопасные концепты: опасные (одышка, спутанность) и длительность
    лихорадки решает только детерминированный Danger Checker до LLM.
    """

    concept: Literal[
        "temperature",
        "cough",
        "sore_throat",
        "headache",
        "muscle_pain",
        "chills",
        "fatigue",
        "nasal_congestion",
    ]
    status: Literal["present", "absent"]


# Служебные значения схемы, которые локальная модель иногда лепит в текст
# пользователю («Известно: elevated температура…»). Детерминированная
# гарантия: в user-facing тексте этих токенов быть не должно — переводим.
_ENUM_TOKEN_RU: dict[str, str] = {
    "elevated": "повышенная",
    "subfebrile": "субфебрильная",
    "normal": "нормальная",
    "unknown": "неизвестная",
    "sudden": "внезапное",
    "gradual": "постепенное",
}
_ENUM_TOKEN_RE = re.compile(r"\b(" + "|".join(_ENUM_TOKEN_RU) + r")\b", re.IGNORECASE)


def _ru_enum_token(match: "re.Match[str]") -> str:
    token = match.group(1)
    ru = _ENUM_TOKEN_RU[token.lower()]
    return ru.capitalize() if token[0].isupper() else ru


def _de_enum(text: str) -> str:
    """Заменяет служебные токены схемы на русские эквиваленты (по границам слов)."""
    return _ENUM_TOKEN_RE.sub(_ru_enum_token, text)


class LLMAnalysis(BaseModel):
    """Структурированный ответ основной LLM (JSON-контракт)."""

    # Дефолты вместо обязательности: локальная модель может опустить поле —
    # один пропуск не должен ронять весь ход в «LLM недоступна». Дефолты
    # безопасны: uncertain продолжает опрос (финал решает B+C), очный приём —
    # консервативная рекомендация по умолчанию; urgent остаётся за явным
    # ответом модели и детерминированным Danger Checker.
    classification: Literal["flu_like", "not_flu_like", "uncertain"] = "uncertain"
    symptoms: list[str] = Field(default_factory=list)
    duration: Optional[str] = None
    temperature: Optional[str] = None
    # Структурированные факты для обогащения состояния сессии, когда
    # детерминированный NLP их не распознал («дня 4 назад» и т.п.).
    # Только то, что пользователь прямо сообщил; догадок не допускаем.
    duration_days: Optional[int] = Field(default=None, ge=0)
    onset_speed: Optional[Literal["sudden", "gradual"]] = None
    # Статусы симптомов, о которых пользователь явно высказался в текущем
    # сообщении: поправка к разбору NLP и единственный канал отрицаний
    # («нет. 2 да. 3 нет»), которые NLP не распознаёт. Пустой список —
    # явных статусов в текущем сообщении нет.
    nlp_corrections: list[SymptomCorrection] = Field(default_factory=list)
    # Факторы риска, которые NLP мог пропустить; заполняются только
    # недостающие, существующие значения NLP не затираются.
    age_years: Optional[int] = Field(default=None, ge=0)
    pregnancy: Optional[bool] = None
    chronic_conditions: list[str] = Field(default_factory=list)
    immunocompromised: bool = False
    missing_information: list[str] = Field(default_factory=list)
    next_questions: list[str] = Field(default_factory=list)
    # Безопасный дефолт: пропуск поля моделью не должен ронять ход в
    # «LLM недоступна». очный приём — консервативная рекомендация; срочность
    # всегда доводится до пользователя, когда модель её явно вернула.
    recommendation: Literal["in_person_doctor_visit", "urgent_medical_help"] = (
        "in_person_doctor_visit"
    )
    explanation: str = ""
    conversation_finished: bool = False

    @model_validator(mode="before")
    @classmethod
    def _normalize_next_questions(cls, data: object) -> object:
        """Принимаем устаревший `next_question` (строка) и строку вместо списка.

        Защищает от LLM, вернувшей прежний формат, и от моков/фикстур до
        миграции: один вопрос превращается в одноэлементный список.
        """
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if "next_questions" not in data and "next_question" in data:
            legacy = data.pop("next_question")
            data["next_questions"] = [legacy] if isinstance(legacy, str) and legacy.strip() else []
        elif isinstance(data.get("next_questions"), str):
            value = data["next_questions"]
            data["next_questions"] = [value] if value.strip() else []
        return data

    @staticmethod
    def _question_key(question: str) -> str:
        """Ключ для дедупликации: без маркеров списка, markdown и регистра."""
        text = _QUESTION_MARKER_RE.sub("", question.strip())
        return " ".join(text.replace("*", "").lower().split())

    @model_validator(mode="after")
    def _bound_next_questions(self) -> "LLMAnalysis":
        """Дедуплицируем пакет, режем до MAX_QUESTIONS_PER_TURN и очищаем
        при финальном ходе.

        Мягкая нормализация, а не Field(max_length=...): избыток вопросов
        модели не должен ронять весь анализ в LLM-unavailable.
        """
        if self.conversation_finished:
            self.next_questions = []
            return self
        seen: set[str] = set()
        unique: list[str] = []
        for question in self.next_questions:
            key = self._question_key(question)
            if not key or key in seen:
                continue
            seen.add(key)
            unique.append(question)
            if len(unique) >= MAX_QUESTIONS_PER_TURN:
                break
        self.next_questions = unique
        return self

    @model_validator(mode="after")
    def _sanitize_enum_leaks(self) -> "LLMAnalysis":
        """Детерминированная гарантия: пользователь не видит служебных значений схемы.

        Локальная модель может продублировать enum-значение в тексте
        («Известно: elevated температура…») — заменяем на русские
        эквиваленты в user-facing полях (explanation, next_questions).
        """
        if self.explanation:
            self.explanation = _de_enum(self.explanation)
        if self.next_questions:
            self.next_questions = [_de_enum(question) for question in self.next_questions]
        return self
