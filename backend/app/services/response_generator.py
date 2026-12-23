"""Формирование пользовательских ответов из результатов LLM и безопасности.

Здесь живут только разрешённые тексты: предварительная оценка, рекомендации
обратиться к врачу, безопасные рекомендации по самопомощи и экстренные
предупреждения. Лекарства, дозировки и схемы лечения никогда не генерируются.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Optional

from ..schemas.chat import SessionState
from ..schemas.symptoms import LLMAnalysis, MAX_QUESTIONS_PER_TURN, _QUESTION_MARKER_RE
from .symptom_analyzer import _TOPIC_LABELS

__all__ = ["MAX_QUESTIONS_PER_TURN"]


def _clean_question(question: str) -> str:
    """Убираем пустые вопросы и уже проставленную LLM нумерацию/маркеры."""
    text = question.strip()
    while True:
        cleaned = _QUESTION_MARKER_RE.sub("", text).strip()
        if cleaned == text:
            break
        text = cleaned
    if len(text) >= 4 and text.startswith("**") and text.endswith("**"):
        text = text[2:-2].strip()
    return text


# Заголовки-осколки классификаций: бейдж на фронте уже показывает статус,
# повторять его в тексте ответа не нужно.
_BADGE_HEADINGS = {
    "недостаточно данных для оценки",
    "похоже на грипп",
    "картина нетипична для гриппа",
}

# Предложения, перечисляющие недостающие пункты: рассинхронизируют ответ
# с пакетом вопросов и дублируют шаблон «недостаточно данных».
_MISSING_ENUM_RE = re.compile(
    r"без данных о|недостают|не хватает|не уточн", re.IGNORECASE
)
# Предложения-рекомендации очного приёма: на ходе с вопросами их вычищаем
# из explanation — очный приём это заключение, а не спам в каждом вопросе.
_DOCTOR_RECOMMENDATION_RE = re.compile(
    r"очного приёма|очный приём|очного приема|очный прием"
    r"|очного осмотра|очный осмотр"
    r"|обратиться к врачу|обратитесь к врачу|посетите врача|сходите к врачу"
    r"|доктору|медицинск\w* специалист\w*|не откладывайте обращение",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s*")
_LIST_MARKER_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _clean_explanation(text: str, *, strip_doctor_recommendation: bool = False) -> str:
    """Механическая очистка explanation от LLM.

    Срезаем markdown-заголовки, списки и жирный шрифт; отбрасываем
    строки-«осколки» (начало со строчной буквы, цифра/единица без
    подлежащего, «и/или …») и предложения, перечисляющие недостающие
    данные. Семантику (пересказ критериев) детерминистикой не ловим —
    это ответственность промпта. Пустой результат → вызывающий код
    подставит статический текст классификации.

    При `strip_doctor_recommendation` дополнительно отбрасываем
    предложения с рекомендацией очного приёма/обращения к врачу: ход
    с вопросами не является заключением, а промпт на локальной модели
    может не сработать.
    """
    lines: list[str] = []
    for raw_line in text.splitlines():
        line = _HEADING_RE.sub("", raw_line)
        line = _LIST_MARKER_RE.sub("", line)
        line = line.replace("**", "").strip()
        if not line:
            continue
        lowered = line.strip(" .!?:").lower()
        if lowered in _BADGE_HEADINGS:
            continue
        first = line[0]
        if first.isdigit() or first.islower() or line.lower().startswith("и/"):
            continue  # строка-осколок, а не самостоятельное предложение
        lines.append(line)
    joined = "\n".join(lines)
    if not joined:
        return ""
    kept = [
        sentence
        for sentence in _SENTENCE_SPLIT_RE.split(joined)
        if sentence.strip(" .!?:").lower() not in _BADGE_HEADINGS
        and not _MISSING_ENUM_RE.search(sentence)
        and not (
            strip_doctor_recommendation and _DOCTOR_RECOMMENDATION_RE.search(sentence)
        )
    ]
    return "\n".join(sentence.strip() for sentence in kept if sentence.strip())

GREETING = (
    "Здравствуйте! Я информационный ИИ-помощник по теме гриппа. Я помогу оценить, "
    "похожи ли ваши симптомы на симптомы гриппа, и подскажу, когда стоит обратиться к врачу.\n\n"
    "Я не ставлю диагнозы и не назначаю лечение. Для оценки состояния и подтверждения "
    "заболевания необходимо обратиться к медицинскому специалисту."
)

SELF_CARE_BLOCK = (
    "Пока вы ожидаете консультацию врача, постарайтесь больше отдыхать, пить достаточно "
    "жидкости и контролировать температуру тела. Эти меры не заменяют медицинскую консультацию."
)

LLM_UNAVAILABLE_REPLY = (
    "Сейчас основная система анализа временно недоступна, поэтому я не могу дать "
    "предварительную оценку симптомов. Рекомендую обратиться к врачу для очного "
    "приёма и не откладывать это, если самочувствие ухудшается. Я продолжу "
    "следить за потенциально опасными признаками."
)

EMERGENCY_REMINDER = (
    "Экстренное предупреждение остаётся в силе: вы ранее описали симптом, который может "
    "требовать срочной медицинской оценки. Не откладывайте обращение за помощью."
)

CLASSIFICATION_TEXTS = {
    "flu_like": (
        "По вашему описанию некоторые симптомы могут быть похожи на грипп. Однако по переписке "
        "невозможно установить диагноз. Рекомендую обратиться к врачу для очной оценки состояния."
    ),
    "not_flu_like": (
        "По вашему описанию явного сходства с типичной картиной гриппа не выявлено. Однако это "
        "не исключает заболевание или другие причины недомогания. При ухудшении самочувствия "
        "обратитесь к врачу."
    ),
    # Нейтрально: рекомендация очного приёма — только финальному ходу,
    # через UNCERTAIN_IN_PERSON_TEXT, а не в каждом ходе с вопросами.
    "uncertain": (
        "По предоставленной информации пока недостаточно данных, чтобы оценить, "
        "похожи ли ваши симптомы на грипп."
    ),
}


# Тексты для ходов с вопросами: без рекомендации очного приёма — она
# только в заключении (см. CLASSIFICATION_TEXTS). Для `uncertain` совпадает
# с финальным текстом: он уже нейтрален.
CLASSIFICATION_ASKING_TEXTS = {
    "flu_like": (
        "По вашему описанию некоторые симптомы могут быть похожи на грипп. "
        "Чтобы уточнить предварительную оценку, задам несколько вопросов."
    ),
    "not_flu_like": (
        "По вашему описанию явного сходства с типичной картиной гриппа не выявлено. "
        "Чтобы уточнить предварительную оценку, задам несколько вопросов."
    ),
    "uncertain": CLASSIFICATION_TEXTS["uncertain"],
}


URGENT_RECOMMENDATION_TEXT = (
    "По вашему описанию состояние может требовать неотложной медицинской помощи. "
    "Не откладывайте обращение за медицинской помощью: при ухудшении самочувствия "
    "вызовите экстренную помощь."
)

# Детерминированная гарантия для финального хода при «не уверен»: независимо
# от explanation LLM, однозначно рекомендуем очный приём (если точная фраза
# уже не упомянута). На ходах с вопросами не добавляем — это заключение.
UNCERTAIN_IN_PERSON_TEXT = (
    "Поскольку данных недостаточно для предварительной оценки, однозначно "
    "рекомендую обратиться к врачу для очного приёма."
)


def build_assistant_reply(analysis: LLMAnalysis, unanswered_topics: Sequence[str] = ()) -> str:
    """Ответ пользователя из валидированного анализа LLM.

    Рекомендацию urgent_medical_help не затираем общим текстом классификации:
    срочность всегда доводится до пользователя первой. Основное объяснение —
    поле explanation от LLM (учитывает накопленную историю); статичный текст
    классификации — запасной вариант, если explanation пуст. Блок самопомощи
    добавляем только на финальном ходу (без уточняющих вопросов), а не на
    каждом вопросе — иначе он превращается в повторяющийся шум. Вопросы
    отдаём пронумерованным списком за один ход; при финальном ходе вопросы
    игнорируем, даже если модель прислала непустой список. На ходах опроса
    блок вопросов идёт первым, а пояснение (explanation или статичный текст
    классификации) — под вопросами: вступление не должно прятать вопрос
    к пользователю.
    Рекомендацию очного приёма при `uncertain` добавляем только когда в
    ходе нет вопросов (заключение), а на ходах с вопросами вычищаем её
    из explanation — иначе фраза спамит в каждом сообщении опроса.
    """
    # Вопросы считаем первыми: «есть ли вопросы» определяет, финальный
    # это ход (заключение) или ход опроса.
    # Защита в глубину: websocket может менять next_questions через
    # model_copy, минуя валидаторы схемы. Дедуплицируем и режем пакет.
    questions: list[str] = []
    if not analysis.conversation_finished:
        seen: set[str] = set()
        for raw in analysis.next_questions or []:
            cleaned = _clean_question(raw)
            if not cleaned or cleaned.lower() in seen:
                continue
            seen.add(cleaned.lower())
            questions.append(cleaned)
            if len(questions) >= MAX_QUESTIONS_PER_TURN:
                break
    parts: list[str] = []
    if analysis.recommendation == "urgent_medical_help":
        parts.append(URGENT_RECOMMENDATION_TEXT)
    explanation = _clean_explanation(
        analysis.explanation or "",
        # Для urgent не вычищаем: предложение о срочном обращении к врачу —
        # не спам очного приёма, а часть срочного объяснения.
        strip_doctor_recommendation=bool(questions)
        and analysis.recommendation != "urgent_medical_help",
    )
    if questions:
        # Ход опроса: вопрос к пользователю — первым, пояснение и статус
        # классификации уводим под вопросы, чтобы вступление не спорило с ними.
        numbered = "\n".join(f"{i}. {question}" for i, question in enumerate(questions, start=1))
        parts.append(f"Ответьте, пожалуйста, на несколько вопросов:\n{numbered}")
        if explanation:
            parts.append(explanation)
        else:
            parts.append(
                CLASSIFICATION_ASKING_TEXTS.get(
                    analysis.classification, CLASSIFICATION_ASKING_TEXTS["uncertain"]
                )
            )
    else:
        if explanation:
            parts.append(explanation)
        else:
            parts.append(CLASSIFICATION_TEXTS.get(analysis.classification, CLASSIFICATION_TEXTS["uncertain"]))
        # C: на финальном ходу признаём спрашенные, но оставшиеся без ответа
        # темы — пользователь видит, какие данные не попали в оценку.
        disclosure = build_unanswered_disclosure(unanswered_topics)
        if disclosure:
            parts.append(disclosure)
        # Только заключение (нет вопросов): перед блоком самопомощи. Подавляем
        # только при точной фразе «очного приёма»/«очный приём» — «очного осмотра» недостаточно.
        joined = "\n\n".join(parts).lower()
        if (
            analysis.classification == "uncertain"
            and analysis.recommendation != "urgent_medical_help"
            and "очного приёма" not in joined
            and "очный приём" not in joined
        ):
            parts.append(UNCERTAIN_IN_PERSON_TEXT)
        if analysis.recommendation != "urgent_medical_help":
            parts.append(SELF_CARE_BLOCK)
    return "\n\n".join(parts)


# Страховочный опрос в порядке приоритета: (concept в accumulated_symptoms, тема, вопрос)
_FALLBACK_CHECKLIST: tuple[tuple[Optional[str], str, str], ...] = (
    ("temperature", "temperature", "Какая у вас сейчас температура?"),
    ("muscle_pain", "muscle_pain", "Есть ли ломота или боль в мышцах и суставах?"),
    ("cough", "cough", "Есть ли у вас кашель?"),
    ("sore_throat", "sore_throat", "Болит ли горло?"),
    ("chills", "chills", "Есть ли у вас озноб — дрожь, холод?"),
    ("fatigue", "fatigue", "Есть ли сильная усталость или слабость?"),
    ("headache", "headache", "Болит ли у вас голова?"),
    (None, "onset_speed", "Как началась болезнь — внезапно, в течение нескольких часов, или постепенно в течение 1–2 дней?"),
    ("nasal_congestion", "nasal_congestion", "Есть ли насморк или заложенность носа?"),
    (None, "age", "Сколько вам лет?"),
    (None, "pregnancy", "Вы беременны?"),
    (None, "chronic_conditions", "Есть ли у вас хронические заболевания?"),
    (None, "immunocompromised", "Есть ли у вас ослабленный иммунитет?"),
)


# Единая таблица тем: (ключ темы, concept в accumulated_symptoms, стеммы).
# Используется и fallback-опросом, и фильтром заданных вопросов, чтобы темы не расходились.
_QUESTION_TOPICS: tuple[tuple[str, Optional[str], tuple[str, ...]], ...] = (
    ("temperature", "temperature", ("температур",)),
    ("cough", "cough", ("каш",)),
    ("sore_throat", "sore_throat", ("горл",)),
    ("headache", "headache", ("голов",)),
    ("muscle_pain", "muscle_pain", ("ломот", "мыщ")),
    ("chills", "chills", ("озноб",)),
    ("fatigue", "fatigue", ("усталост", "слабост")),
    ("nasal_congestion", "nasal_congestion", ("насморк", "заложен")),
    ("onset_speed", None, ("внезап", "постепенн", "началась болезнь", "начало болезни")),
    ("age", None, ("лет", "возраст")),
    ("pregnancy", None, ("беременн",)),
    ("chronic_conditions", None, ("хронич",)),
    ("immunocompromised", None, ("иммунитет",)),
)


def _question_blob(assistant_history: Sequence[str]) -> str:
    """Только строки-вопросы истории ассистента (с «?»).

    Проза explanation (пересказ критериев, сводка ответов) не закрывает
    темы: «задано» фиксируется только фактически заданным вопросом.
    """
    return "\n".join(text.lower() for text in assistant_history if "?" in text)


def _topic_closed(
    topic: str,
    concept: Optional[str],
    accumulated_symptoms: dict,
    known_topics: Optional[set[str]],
    asked_topics: Optional[set[str]],
    question_blob: str,
) -> bool:
    """Тема закрыта, если признак накоплен, тема известна из состояния,
    тема уже задавалась ранее или её стеммы встречаются в вопросах истории."""
    if concept is not None and concept in accumulated_symptoms:
        return True
    if known_topics and topic in known_topics:
        return True
    if asked_topics and topic in asked_topics:
        return True
    return any(
        fragment in question_blob
        for topic_key, _concept, fragments in _QUESTION_TOPICS
        if topic_key == topic
        for fragment in fragments
    )


def fallback_questions(
    accumulated_symptoms: dict,
    assistant_history: list[str],
    limit: int = MAX_QUESTIONS_PER_TURN,
    known_topics: Optional[set[str]] = None,
    asked_topics: Optional[set[str]] = None,
) -> list[str]:
    """Пакет неопрошенных ключевых вопросов, если LLM не задала уточнения.

    Пункт считается опрошенным, если признак уже есть в накопленных
    симптомах сессии (present или absent), тема уже известна из накопленного
    состояния (`known_topics`), тема уже задавалась (`asked_topics`) или её
    стеммы встречались в вопросах истории ассистента. Возвращаем до
    `limit` вопросов в порядке приоритета; пустой список — все пункты
    опрошены.
    """
    blob = _question_blob(assistant_history)
    questions: list[str] = []
    for concept, topic, question in _FALLBACK_CHECKLIST:
        if len(questions) >= limit:
            break
        if _topic_closed(topic, concept, accumulated_symptoms, known_topics, asked_topics, blob):
            continue
        questions.append(question)
    return questions


def topics_for_question(question: str) -> set[str]:
    """Темы, которые затрагивает один вопрос (по стеммам таблицы тем)."""
    lowered = question.lower()
    return {
        topic
        for topic, _concept, fragments in _QUESTION_TOPICS
        if any(fragment in lowered for fragment in fragments)
    }


def filter_asked_questions(
    questions: list[str],
    accumulated_symptoms: dict,
    assistant_history: list[str],
    known_topics: Optional[set[str]] = None,
    asked_topics: Optional[set[str]] = None,
) -> list[str]:
    """Отбрасывает вопросы по уже накопленным/заданным темам.

    Вопрос отбрасывается только если закрыты ВСЕ темы, которые он
    затрагивает (составной вопрос о кашле и горле не режется по одному
    совпавшему фрагменту). Тема считается закрытой, если признак уже в
    `accumulated_symptoms`, тема уже известна из накопленного состояния
    (`known_topics`), тема уже задавалась (`asked_topics`) или её стеммы
    встречались в вопросах истории ассистента. Порядок и формулировки
    оставшихся вопросов не меняются.
    """
    blob = _question_blob(assistant_history)
    kept: list[str] = []
    for question in questions:
        matched = [
            (topic, concept)
            for topic, concept, fragments in _QUESTION_TOPICS
            if any(fragment in question.lower() for fragment in fragments)
        ]
        if matched and all(
            _topic_closed(topic, concept, accumulated_symptoms, known_topics, asked_topics, blob)
            for topic, concept in matched
        ):
            continue
        kept.append(question)
    return kept


# ------------------------------------------------- B+C: финальный вердикт

_TOPIC_LABEL_BY_KEY: dict[str, str] = dict(_TOPIC_LABELS)

# Темы-симптомы: у которых есть concept в accumulated_symptoms.
_SYMPTOM_TOPIC_KEYS: frozenset[str] = frozenset(
    topic for topic, concept, _fragments in _QUESTION_TOPICS if concept is not None
)

# Характерные симптомы для критерия flu_like (см. системный промпт): не менее
# трёх из них плюс «маркер» — лихорадка >= 38.0 или ломота.
_CHARACTERISTIC_TOPICS: frozenset[str] = frozenset(
    {"temperature", "cough", "muscle_pain", "headache", "chills", "fatigue"}
)


def _topic_answered(topic: str, concept: Optional[str], session: SessionState) -> bool:
    """Есть ли по теме ответ в состоянии сессии."""
    if concept is not None:
        return concept in session.accumulated_symptoms
    if topic == "onset_speed":
        return session.onset_speed is not None or session.symptom_duration_days_max is not None
    if topic == "age":
        return session.age_years is not None
    if topic == "pregnancy":
        return session.pregnancy is not None
    # chronic_conditions / immunocompromised: ответ «нет» неотличим от
    # отсутствие ответа (поля по умолчанию пустые) — не раскрываем эти темы.
    return True


def unanswered_key_topics(session: SessionState) -> list[str]:
    """C: спрашенные, но оставшиеся без ответа темы — человекочитаемые ярлыки.

    Тема считается отвеченной, если в состоянии сессии есть по ней факт.
    Порядок — как в `_QUESTION_TOPICS`.
    """
    result: list[str] = []
    for topic, concept, _fragments in _QUESTION_TOPICS:
        if topic not in session.asked_question_topics:
            continue
        if not _topic_answered(topic, concept, session):
            result.append(_TOPIC_LABEL_BY_KEY.get(topic, topic))
    return result


def deterministic_final_classification(session: SessionState) -> Optional[str]:
    """B: детерминированный финальный вердикт по критериям системного промпта.

    flu_like — есть маркер (лихорадка >= 38.0 или ломота) и не менее трёх
    характерных симптомов present. not_flu_like — пользователь ответил хотя бы
    на один симптом-вопрос, но маркеров нет. Если ответов о симптомах нет
    вовсе или критерий не достигается (маркер есть, но характерных меньше трёх)
    — None: оставляем uncertain LLM.
    """
    answered = set(session.accumulated_symptoms) & _SYMPTOM_TOPIC_KEYS
    if not answered:
        return None
    present = {
        concept
        for concept, symptom in session.accumulated_symptoms.items()
        if symptom.status == "present"
    }
    hallmarks = session.fever_high_seen or "muscle_pain" in present
    if hallmarks and len(present & _CHARACTERISTIC_TOPICS) >= 3:
        return "flu_like"
    if not hallmarks:
        return "not_flu_like"
    return None


def build_unanswered_disclosure(topics: Sequence[str]) -> str:
    """Абзац-признание о неотвеченных вопросах для финального ответа (C)."""
    if not topics:
        return ""
    return (
        f"Остались без ответа вопросы по темам: {', '.join(topics)}. "
        "Предварительная оценка ограничена."
    )


# 112 — общий (ЕС), 103 — скорая помощь РФ. Фиксированы, не настраиваются
# через env: номера — константа домена, а не конфигурация развёртывания.
EMERGENCY_NUMBERS: list[str] = ["112", "103"]


def _format_emergency_numbers(emergency_numbers: Sequence[str]) -> str:
    """Форматирует номера экстренной помощи: «по номеру 911» / «по номерам 112 и 103»."""
    numbers = [str(number).strip() for number in emergency_numbers if str(number).strip()]
    if len(numbers) == 1:
        return f"по номеру {numbers[0]}"
    if len(numbers) == 2:
        return f"по номерам {numbers[0]} и {numbers[1]}"
    return f"по номерам {', '.join(numbers[:-1])} и {numbers[-1]}"


def build_safety_reply(subject: str = "user") -> str:
    """Программное экстренное предупреждение (без обращения к LLM)."""
    numbers_text = _format_emergency_numbers(EMERGENCY_NUMBERS)
    if subject == "other":
        return (
            "По вашему описанию у другого человека есть симптом, который может требовать "
            "срочной медицинской оценки. Не откладывайте обращение за помощью для этого "
            f"человека. Срочно обратитесь за медицинской помощью {numbers_text} "
            "или по местному номеру экстренной помощи."
        )
    return (
        "Вы описали симптом, который может требовать срочной медицинской оценки. "
        f"Не откладывайте обращение за помощью. Срочно обратитесь за медицинской помощью "
        f"{numbers_text} или по местному номеру экстренной помощи."
    )


def build_emergency_reminder() -> str:
    return (
        f"{EMERGENCY_REMINDER} Срочно обратитесь за медицинской помощью "
        f"{_format_emergency_numbers(EMERGENCY_NUMBERS)} или по местному номеру "
        "экстренной помощи."
    )
