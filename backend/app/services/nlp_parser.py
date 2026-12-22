"""NLP-модуль предварительной обработки свободного русского текста.

Уровень 1 — нормализация, опечатки, отрицания, временные маркеры,
гипотетические высказывания, субъект симптома.
Уровень 2 — извлечение смысловых признаков по словарям и регулярным выражениям.
Уровень 3 — опциональный transformer-классификатор (заготовка; при недоступности
модели приложение продолжает работать на правилах, неоднозначность -> unknown).

Оценка ведётся по каждому вхождению триггера отдельно: отрицание, временность
и субъект определяются ближайшими маркерами вокруг конкретного вхождения,
а не по всему предложению. Это предотвращает утечку отрицания через союзы
(«одышка и нет кашля») и маскировку текущего симптома прошедшим
(«вчера было тяжело дышать, а сейчас мне тяжело дышать»).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from ..config import Settings, get_settings
from ..schemas.symptoms import DetectedSymptom, NLPAnalysis

# --- Константы --------------------------------------------------------

# Обычные опечатки / разговорные варианты -> нормализованная форма.
TYPO_CORRECTIONS: dict[str, str] = {
    "температураа": "температура",
    "температ": "температура",
    "кащль": "кашель",
    "кашел": "кашель",
    "задахаюсь": "задыхаюсь",
    "задыхюсь": "задыхаюсь",
    "задыхаюсья": "задыхаюсь",
    "нехваткавоздуха": "не хватает воздуха",
    "мерзнуу": "мерзну",
    "ознооб": "озноб",
    "болитголова": "болит голова",
    "ломить": "ломит",
    "головнаяболь": "головная боль",
    "усталл": "устал",
}

NUMBER_WORDS: dict[str, int] = {
    "один": 1, "одна": 1, "одно": 1, "двое": 2,
    "два": 2, "две": 2, "пара": 2, "пару": 2, "три": 3, "четыре": 4, "пять": 5,
    "шесть": 6, "семь": 7, "восемь": 8, "девять": 9,
    "десять": 10, "одиннадцать": 11, "двенадцать": 12,
}

ORDINAL_DAY_WORDS: dict[str, int] = {
    "первый": 1, "второй": 2, "третий": 3, "четвёртый": 4, "четвертый": 4,
    "пятый": 5, "шестой": 6, "седьмой": 7, "восьмой": 8, "девятый": 9,
    "десятый": 10,
}

CONJUNCTIONS = {"и", "но", "а", "или"}

# Слова степени/интенсивности: «не» перед ними не отрицает наличие симптома
# («не сильная одышка», «не очень тяжело дышать» — симптом есть).
DEGREE_WORDS = {
    "сильная", "сильный", "сильные", "сильно", "очень", "особо", "совсем",
    "сильнее", "сильной", "сильный", "сильная",
}
# «не» перед этими словами — положительная идиома затруднённого дыхания.
POSITIVE_IDIOM_NEXT = {"хватает", "могу", "смогу"}
# «не высокая» отрицает высоту температуры, а не её наличие.
HIGHNESS_WORDS = {"высокая", "высокий", "высокие", "высокую"}

PAST_MARKERS = {
    "вчера", "давно", "раньше", "когда-то", "прошло", "было", "был",
    "была", "были",
}
HYPOTHETICAL_MARKERS = {
    "если", "вдруг", "будто", "кажется", "предположим", "может",
}
CURRENT_MARKERS = {"сейчас", "сегодня", "держится", "продолжается"}

# Маркеры субъекта: другой человек (включая местоимения).
OTHER_SUBJECT_MARKERS = [
    "у моего мужа", "у мужа", "у жены", "у моего сына", "у сына",
    "у дочери", "у моего ребёнка", "у ребёнка", "у ребенка", "у мамы", "у папы",
    "у брата", "у сестры", "у друга", "у подруги", "у коллеги", "у соседа",
    "у соседки", "у него", "у неё", "у нее", "у них",
    "мужа", "жены", "сына", "дочери", "ребёнка", "ребенка", "мамы", "папы",
    "брата", "сестры", "друга", "подруги", "коллеги", "соседа", "соседки",
    "него", "нее", "них", "он", "она", "они", "его", "её",
]
USER_SUBJECT_MARKERS = [
    "у меня", "меня", "мне", "мой", "моя", "мое", "моего", "моей", "я",
]
# Явные (не местоименные) маркеры другого человека — для фильтра длительности
# лихорадки: «Она держится четвёртый день» (она = температура) не должно
# отсекаться, а «у сына высокая температура 4 дня» — должно.
OTHER_EXPLICIT_MARKERS = [
    "у мужа", "у жены", "у сына", "у дочери", "у ребёнка", "у ребенка",
    "у мамы", "у папы", "у брата", "у сестры", "у друга", "у подруги",
    "у коллеги", "у соседа", "у соседки", "мужа", "жены", "сына", "дочери",
    "ребёнка", "ребенка", "мамы", "папы", "брата", "сестры",
]

# --- Триггеры понятий ---------------------------------------------------

# Положительные идиомы одышки: «не» в них не является отрицанием.
BREATHING_POSITIVE_IDIOMS = [
    "не хватает воздуха", "не хватает дыхания", "нехватка воздуха",
    "не могу дышать", "не могу нормально дышать", "не могу вдохнуть",
    "не могу нормально вдохнуть", "не могу сделать вдох", "не могу надышаться",
    "не могу отдышаться",
]
BREATHING_TRIGGERS = [
    "тяжело дышать", "трудно дышать", "сложно дышать", "дышать тяжело",
    "дышать трудно", "задыхаюсь", "задыхаться", "одышка", "одышки", "одышку",
    "одышке", "затрудненное дыхание", "затруднено дыхание",
    "дыхание затруднено", "тяжелое дыхание", "тяжёлое дыхание",
    "дыхание тяжелое",
]

CONFUSION_TRIGGERS = [
    "не понимаю, где нахожусь", "не понимаю где нахожусь", "не понимаю, где я",
    "не понимаю где я", "не знаю, где я", "не знаю где я", "путаюсь в происходящем",
    "путаюсь", "спутанное сознание", "сознание спутанное", "сознание путается",
    "плохо понимаю, что происходит", "плохо понимаю что происходит",
    "плохо понимаю, где нахожусь", "плохо понимаю где нахожусь",
    "плохо понимаю, где я", "плохо понимаю где я",
    "не могу ориентироваться", "не могу нормально ориентироваться",
    "не ориентируюсь", "теряю ориентацию", "голова не соображает",
    "не соображаю", "не соображает", "потерял ориентацию", "потеряла ориентацию",
    "путаница в голове", "не могу сообразить", "дезориентирован",
    "дезориентирована", "не понимаю, что происходит", "не понимаю что происходит",
]

TEMPERATURE_TRIGGERS = ["температура", "температуры", "температуру", "жар", "жаром"]
COUGH_TRIGGERS = ["кашель", "кашляю", "кашля", "кашлю", "кашле", "приступы кашля", "кашляло"]
SORE_THROAT_TRIGGERS = [
    "боль в горле", "болит горло", "горло болит", "першит горло",
    "больно глотать", "боль при глотании", "болит в горле", "горло ноет",
]
HEADACHE_TRIGGERS = ["болит голова", "головная боль", "голова болит", "болит в голове"]
MUSCLE_PAIN_TRIGGERS = [
    "ломит мышцы", "ломота", "ломит тело", "ломит в мышцах", "мышечная боль",
    "ломота в мышцах", "болит всё тело", "болит все тело", "ломит суставы",
    "болит тело", "ломит кости",
]
CHILLS_TRIGGERS = ["озноб", "ознобом", "мёрзну", "мерзну", "дрожит", "дрожу", "дрожит тело", "холод и дрожь"]
FATIGUE_TRIGGERS = [
    "усталость", "устал", "устала", "вымотан", "вымотана", "сильная усталость",
    "нет сил", "нет энергии", "чувствую слабость", "слабость", "измотан",
    "измотана", "устало", "вымотана",
]
ABDOMINAL_TRIGGERS = [
    "болит живот", "боль в животе", "живот болит", "живот ноет",
    "тошнота", "рвота", "рвоты", "тошнит",
]
MALAISE_TRIGGERS = [
    "нехорошо", "плохо себя чувствую", "чувствую себя плохо", "нездоровится",
    "мне плохо", "не в себе", "нехорошо себя чувствую",
]
NASAL_CONGESTION_TRIGGERS = [
    "насморк", "насморка", "насморку", "заложен нос", "заложенность носа",
    "нос заложен", "закладывает нос", "течёт из носа", "течет из носа",
    "капает из носа", "сопли", "заложен",
]
# Неоднозначные формулировки про дыхание (требуют уточнения).
BREATHING_AMBIGUOUS = [
    "с дыханием что-то странное", "с дыханием что-то не так", "что-то странное с дыханием",
    "дыхание какое-то странное", "дыхание не такое", "что-то с дыханием",
    "не знаю, что с дыханием", "дыхание изменилось", "с дыханием что-то",
    "дыхание как-то не то", "что-то не так с дыханием",
    # Глагольные формулировки той же неоднозначности.
    "дышать как-то странно", "странно дышать", "дышать не так",
    "как-то странно дышать", "дышать как-то не так",
]

DANGER_CONCEPTS = {"shortness_of_breath", "confusion", "prolonged_high_temperature"}
FLU_CONCEPTS = {
    "temperature", "chills", "cough", "sore_throat", "headache", "muscle_pain", "fatigue",
    "nasal_congestion",
}

CLARIFICATION_BREATHING = "Уточните, пожалуйста: вам сейчас трудно дышать или не хватает воздуха?"
CLARIFICATION_CONFUSION = "Уточните, пожалуйста: вы сейчас путаетесь или плохо понимаете, что происходит?"

_TOKEN_RE = re.compile(r"[а-яa-z]+|\d+(?:[.,]\d+)?")


# --- Утилиты ------------------------------------------------------------


def _normalize(text: str) -> str:
    """Приведение к нижнему регистру, ё->е, схлопывание пробелов, опечатки."""
    normalized = text.lower().replace("ё", "е").replace("Ё", "е")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    words = normalized.split(" ")
    words = [TYPO_CORRECTIONS.get(w.strip(".,!?;:"), w) for w in words]
    return " ".join(words)


@dataclass
class _Token:
    text: str
    start: int  # позиция в символах
    end: int


def _tokenize(text: str) -> list[_Token]:
    return [_Token(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


def _split_sentences(normalized: str) -> list[str]:
    # Точка между цифрами («37.6») не является границей предложения.
    parts = re.split(r"(?<!\d)[.!?;\n]+(?!\d)", normalized)
    return [p.strip() for p in parts if p.strip()]


_CONCEPT_STEMS = (
    "кашл", "температур", "горл", "голов", "мышц", "ломот", "озноб", "жар",
    "живот", "тошнот", "рвот", "одышк", "дыхан", "сознани", "устал", "слабост",
    "насморк", "заложен", "сопл",
)


def _is_concept_stem(token: str) -> bool:
    return token.startswith(_CONCEPT_STEMS)


def _clause_bounds(sentence: str, char_pos: int) -> tuple[int, int]:
    """Границы клаузы (между запятыми) для позиции в предложении."""
    start = sentence.rfind(",", 0, char_pos) + 1
    end = sentence.find(",", char_pos)
    if end < 0:
        end = len(sentence)
    return start, end


def _is_negated(before: list[str], after: list[str]) -> bool:
    """Отрицание строго вокруг вхождения, не пересекая союзы/чужие симптомы.

    before/after — токены той же клаузы до/после триггера (до 3 и 4 токенов).
    """
    # Отрицание перед триггером: идём от ближайшего токена к дальнему.
    for i in range(len(before) - 1, -1, -1):
        token = before[i]
        if token in CONJUNCTIONS or _is_concept_stem(token):
            break  # отрицание принадлежит другому симптому
        if token in {"нет", "без"}:
            return True
        if token == "не":
            nxt = before[i + 1] if i + 1 < len(before) else None
            if nxt is None:
                return True  # «не» вплотную к триггер: «не кашляю»
            if nxt in POSITIVE_IDIOM_NEXT or nxt in DEGREE_WORDS:
                return False  # идиома или степень: «не могу», «не очень», «не сильная»
            return True
        if len(before) - i > 3:
            break
    # Отрицание после триггера: «одышки нет», «температуры и кашля нет».
    # «нет» засчитывается только если стоит сразу за триггером или за другим
    # симптомом («нет» после союза — это отрицание следующего симптома).
    for j, token in enumerate(after[:4]):
        if token == "нет":
            prev = after[j - 1] if j > 0 else None
            if j == 0 or (prev is not None and _is_concept_stem(prev)):
                return True
            return False
        if token == "не" and j == 0:
            nxt = after[j + 1] if j + 1 < len(after) else None
            if nxt in DEGREE_WORDS or nxt in HIGHNESS_WORDS or nxt in POSITIVE_IDIOM_NEXT:
                return False  # «одышка не сильная», «температура не высокая»
            return True
    return False


def _temporality_for_occurrence(tokens: list[_Token], trigger_start_token: int) -> str:
    """Временность по ближайшему маркеру в окне ±8 токенов вокруг вхождения."""
    best: tuple[int, int, str] | None = None  # (расстояние, приоритет, значение)
    for idx, token in enumerate(tokens):
        if abs(idx - trigger_start_token) > 8:
            continue
        value: str | None = None
        priority = 0
        if token.text in PAST_MARKERS:
            value, priority = "past", 1
        elif token.text in HYPOTHETICAL_MARKERS:
            value, priority = "hypothetical", 0
        elif token.text in CURRENT_MARKERS:
            value, priority = "current", 2
        if value is None:
            continue
        distance = abs(idx - trigger_start_token)
        if best is None or distance < best[0] or (distance == best[0] and priority > best[1]):
            best = (distance, priority, value)
    return best[2] if best else "current"


def _detect_subject(tokens: list[_Token], trigger_start_token: int) -> str:
    """Ближайший маркер субъекта (пользователь или другой человек)."""
    texts = [t.text for t in tokens]
    best_distance: int | None = None
    best_subject = "user"

    def consider(marker: str, subject: str) -> None:
        nonlocal best_distance, best_subject
        parts = marker.split()
        for pos in range(0, len(texts) - len(parts) + 1):
            if texts[pos:pos + len(parts)] == parts:
                distance = abs(pos - trigger_start_token)
                # При равенстве расстояний предпочитаем маркер перед триггером.
                if best_distance is None or distance < best_distance or (
                    distance == best_distance and pos < trigger_start_token
                ):
                    best_distance = distance
                    best_subject = subject

    for marker in USER_SUBJECT_MARKERS:
        consider(marker, "user")
    for marker in OTHER_SUBJECT_MARKERS:
        consider(marker, "other")
    return best_subject


def _build_trigger_map() -> dict[str, list[str]]:
    return {
        "shortness_of_breath": BREATHING_POSITIVE_IDIOMS + BREATHING_TRIGGERS,
        "confusion": CONFUSION_TRIGGERS,
        "temperature": TEMPERATURE_TRIGGERS,
        "cough": COUGH_TRIGGERS,
        "sore_throat": SORE_THROAT_TRIGGERS,
        "headache": HEADACHE_TRIGGERS,
        "muscle_pain": MUSCLE_PAIN_TRIGGERS,
        "chills": CHILLS_TRIGGERS,
        "fatigue": FATIGUE_TRIGGERS,
        "abdominal_pain": ABDOMINAL_TRIGGERS,
        "general_malaise": MALAISE_TRIGGERS,
        "nasal_congestion": NASAL_CONGESTION_TRIGGERS,
    }


TRIGGER_MAP = _build_trigger_map()


def _extract_duration_from_text(text: str) -> Optional[int]:
    """Длительность в днях внутри одного фрагмента (клаузы)."""
    for word, value in ORDINAL_DAY_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\s+день\b", text):
            return value
    # Число не должно быть частью десятичного значения («38.5 неделю» — не «5 недель»).
    number_pattern = r"(?<![\d.,])(\d+|" + "|".join(NUMBER_WORDS) + r")(?![\d.,])"
    match = re.search(rf"\b{number_pattern}\s+(?:неделя|недели|неделю|недель)\b", text)
    if match:
        raw = match.group(1)
        base = int(raw) if raw.isdigit() else NUMBER_WORDS.get(raw)
        return base * 7 if base is not None else None
    match = re.search(rf"\b{number_pattern}\s+(?:день|дня|дней|суток|сутки)\b", text)
    if match:
        raw = match.group(1)
        return int(raw) if raw.isdigit() else NUMBER_WORDS.get(raw)
    match = re.search(r"\b(\d+)-й\s+день\b", text)
    if match:
        return int(match.group(1))
    if re.search(r"\bнедел(?:я|и|ю)\b", text):
        return 7
    if re.search(r"\bсут(?:ок|ки)\b", text):
        return 1
    return None


# Маркеры скорости начала болезни (только в предложениях с контекстом болезни).
SUDDEN_ONSET_MARKERS = [
    "внезапно", "внезапным", "внезапное", "в один момент", "резко",
    "за несколько часов", "за пару часов", "в течение нескольких часов",
    "за часа", "внезапным началом",
]
GRADUAL_ONSET_MARKERS = [
    "постепенно", "постепенным", "за пару дней", "за несколько дней",
    "в течение дня", "день ото дня", "потихоньку", "пару дней назад",
    "несколько дней назад", "за 1-2 дня", "за 1–2 дня", "медленно",
]
_ILLNESS_VERB_STEMS = ("забол", "начал", "появил")


def _sentence_has_illness_context(sentence: str) -> bool:
    if any(verb in sentence for verb in _ILLNESS_VERB_STEMS):
        return True
    return any(trigger in sentence for triggers in TRIGGER_MAP.values() for trigger in triggers)


def _extract_onset_speed(sentences: list[str]) -> Optional[str]:
    for sentence in sentences:
        if not _sentence_has_illness_context(sentence):
            continue
        if any(marker in sentence for marker in SUDDEN_ONSET_MARKERS):
            return "sudden"
        if any(marker in sentence for marker in GRADUAL_ONSET_MARKERS):
            return "gradual"
    return None


def _extract_illness_duration(sentences: list[str]) -> Optional[int]:
    """Длительность болезни (не только лихорадки) из предложений с контекстом."""
    best: Optional[int] = None
    for sentence in sentences:
        if not _sentence_has_illness_context(sentence):
            continue
        duration = _extract_duration_from_text(sentence)
        if duration is not None:
            best = duration if best is None else max(best, duration)
    return best


CHRONIC_CONDITION_TRIGGERS: list[tuple[str, str]] = [
    ("сахарный диабет", "сахарный диабет"),
    ("диабет", "диабет"),
    ("астма", "астма"),
    ("болезнь сердца", "болезнь сердца"),
    ("болезни сердца", "болезни сердца"),
    ("сердечно-сосудист", "сердечно-сосудистые заболевания"),
    ("гипертония", "гипертония"),
    ("почечн", "почечное заболевание"),
    ("бронхит", "бронхит"),
]
_IMMUNOCOMPROMISED_PHRASES = (
    "иммунодефицит", "после химиотерапии", "иммуносупресс",
)


def _extract_age(text: str) -> Optional[int]:
    match = re.search(r"\b(\d+)\s*(?:лет|года|год)\b", text)
    if match:
        return int(match.group(1))
    match = re.search(r"\bвозраст\b[^0-9]{0,5}(\d+)\b", text)
    if match:
        return int(match.group(1))
    # «мне N» без единицы — только вне температурных контекстов.
    if "температур" not in text and "градус" not in text:
        match = re.search(r"\bмне\s+(\d+)\b", text)
        if match and 0 < int(match.group(1)) <= 120:
            return int(match.group(1))
    return None


def _extract_risk_factors(sentences: list[str]) -> tuple[Optional[int], Optional[bool], list[str], bool]:
    """Возраст, беременность, хронические болезни, иммунитет — только для субъекта user."""
    age: Optional[int] = None
    pregnancy: Optional[bool] = None
    chronic: list[str] = []
    immunocompromised = False
    for sentence in sentences:
        for clause in _clause_texts(sentence):
            if _clause_has_explicit_other(clause):
                continue
            found_age = _extract_age(clause)
            if found_age is not None:
                age = found_age
            if "беременн" in clause:
                pregnancy = "не беремен" not in clause
            clause_chronic = [
                canonical for phrase, canonical in CHRONIC_CONDITION_TRIGGERS if phrase in clause
            ]
            if not clause_chronic and "хроническ" in clause:
                clause_chronic = ["хроническое заболевание"]
            for item in clause_chronic:
                if item not in chronic:
                    chronic.append(item)
            if (
                any(phrase in clause for phrase in _IMMUNOCOMPROMISED_PHRASES)
                or ("иммунитет" in clause and "ослаблен" in clause)
            ):
                immunocompromised = True
    return age, pregnancy, chronic, immunocompromised


def _clause_texts(sentence: str) -> list[str]:
    return [c.strip() for c in sentence.split(",") if c.strip()]


def _clause_has_explicit_other(clause: str) -> bool:
    return any(marker in clause for marker in OTHER_EXPLICIT_MARKERS)


def _extract_fever_duration(sentences: list[str], normalized: str) -> Optional[int]:
    """Длительность лихорадки только из клауз температуры или «стоячих» клауз.

    Клауза с другим симптомом («кашель 4 дня») длительностью лихорадки не
    является; клауза другого человека («у сына высокая температура 4 дня»)
    также не считается.
    """
    temp_duration: Optional[int] = None
    standalone_duration: Optional[int] = None
    for sentence in sentences:
        for clause in _clause_texts(sentence):
            duration = _extract_duration_from_text(clause)
            if duration is None:
                continue
            has_temp = any(trig in clause for trig in TEMPERATURE_TRIGGERS) or bool(
                re.search(r"\d+(?:[.,]\d+)?\s+градус", clause)
            )
            has_symptom = has_temp or any(
                trig in clause for trigs in TRIGGER_MAP.values() for trig in trigs
            )
            if has_temp:
                if not _clause_has_explicit_other(clause):
                    temp_duration = duration if temp_duration is None else max(temp_duration, duration)
            elif not has_symptom:
                # «Она держится уже четвёртый день» — длительность без симптома.
                if not _clause_has_explicit_other(clause):
                    standalone_duration = (
                        duration if standalone_duration is None else max(standalone_duration, duration)
                    )
    return temp_duration if temp_duration is not None else standalone_duration


def _is_numeric_token(token: str) -> bool:
    return bool(re.fullmatch(r"\d+(?:[.,]\d+)?", token))


def _temperature_high(
    clause_tokens: list[str], trigger_start: int, trigger_end: int, settings: Settings
) -> bool:
    """Высокая ли температура в этой клаузе (число у «градус»/«температур» или слово «высокая»)."""
    # Числовое значение: ближайший к триггеру числовой токен, соседний
    # с «градус*» или с корнем «температур»/«жар». Возраст («мне 38 лет») не подходит.
    best_value: float | None = None
    best_distance: int | None = None
    for idx, token in enumerate(clause_tokens):
        if not _is_numeric_token(token):
            continue
        value = float(token.replace(",", "."))
        if not 35.0 <= value <= 42.0:
            continue  # число длительности/возраста — не значение температуры
        neighbours = clause_tokens[max(0, idx - 1): idx + 2]
        if not any(n.startswith("градус") or n.startswith("температур") or n in {"жар", "жаром"} for n in neighbours):
            continue
        distance = 0 if trigger_start <= idx < trigger_end else min(abs(idx - trigger_start), abs(idx - trigger_end))
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_value = value
    if best_value is not None:
        return best_value >= settings.high_temp_threshold_c
    # Словная форма: «высокая температура», но не «не высокая температура».
    for idx, token in enumerate(clause_tokens):
        if token in HIGHNESS_WORDS:
            if idx > 0 and clause_tokens[idx - 1] == "не":
                continue
            if abs(idx - trigger_start) <= 2 or abs(idx - trigger_end) <= 2:
                return True
    return False


def _find_all_occurrences(sentence: str, trigger: str) -> list[int]:
    positions: list[int] = []
    start = 0
    while True:
        idx = sentence.find(trigger, start)
        if idx < 0:
            break
        positions.append(idx)
        start = idx + len(trigger)
    return positions


# --- Основной парсер -----------------------------------------------------


class NLPParser:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def parse(self, text: str) -> NLPAnalysis:
        normalized = _normalize(text)
        sentences = _split_sentences(normalized)

        occurrences: dict[str, list[DetectedSymptom]] = {}
        # Вхождения температуры с флагом «высокая» (в порядке текста).
        temp_occurrences: list[tuple[DetectedSymptom, bool]] = []

        for sentence in sentences:
            tokens = _tokenize(sentence)
            if not tokens:
                continue
            token_texts = [t.text for t in tokens]
            for concept, triggers in TRIGGER_MAP.items():
                for trigger in triggers:
                    for idx in _find_all_occurrences(sentence, trigger):
                        trigger_start_token = sum(1 for t in tokens if t.start < idx)
                        trigger_end_token = sum(1 for t in tokens if t.start < idx + len(trigger))
                        clause_start, clause_end = _clause_bounds(sentence, idx)
                        before = token_texts[
                            max(0, sum(1 for t in tokens if t.start < clause_start) - 0):
                            trigger_start_token
                        ][-3:]
                        after = token_texts[
                            trigger_end_token: sum(1 for t in tokens if t.start < clause_end)
                        ][:4]
                        is_positive_idiom = (
                            concept == "shortness_of_breath" and trigger in BREATHING_POSITIVE_IDIOMS
                        )
                        negated = (not is_positive_idiom) and _is_negated(before, after)
                        status: str = "absent" if negated else "present"
                        temporality = _temporality_for_occurrence(tokens, trigger_start_token)
                        subject = _detect_subject(tokens, trigger_start_token)
                        symptom = DetectedSymptom(
                            concept=concept,
                            status=status,  # type: ignore[arg-type]
                            subject=subject,  # type: ignore[arg-type]
                            temporality=temporality,  # type: ignore[arg-type]
                            evidence=sentence,
                            confidence="medium" if negated else "high",
                        )
                        occurrences.setdefault(concept, []).append(symptom)
                        if concept == "temperature":
                            clause_tokens = token_texts[
                                sum(1 for t in tokens if t.start < clause_start):
                                sum(1 for t in tokens if t.start < clause_end)
                            ]
                            offset = sum(1 for t in tokens if t.start < clause_start)
                            high = _temperature_high(
                                clause_tokens,
                                trigger_start_token - offset,
                                trigger_end_token - offset,
                                self.settings,
                            )
                            temp_occurrences.append((symptom, high))

            # Голая числовая температура без слова «температура»: «У меня 39 градусов».
            for clause in _clause_texts(sentence):
                if any(trig in clause for trig in TEMPERATURE_TRIGGERS):
                    continue
                clause_tokens = _tokenize(clause)
                for pos, token in enumerate(clause_tokens):
                    if not _is_numeric_token(token.text):
                        continue
                    neighbours = [t.text for t in clause_tokens[max(0, pos - 1): pos + 2]]
                    if not any(n.startswith("градус") for n in neighbours):
                        continue
                    # Позиция токена в предложении для субъекта и временности.
                    global_start = sentence.find(clause)
                    trigger_start_token = sum(1 for t in tokens if t.start < global_start + token.start)
                    symptom = DetectedSymptom(
                        concept="temperature",
                        status="present",
                        subject=_detect_subject(tokens, trigger_start_token),  # type: ignore[arg-type]
                        temporality=_temporality_for_occurrence(tokens, trigger_start_token),  # type: ignore[arg-type]
                        evidence=sentence,
                        confidence="high",
                    )
                    occurrences.setdefault("temperature", []).append(symptom)
                    high = _temperature_high(
                        [t.text for t in clause_tokens],
                        pos,
                        pos + 1,
                        self.settings,
                    )
                    temp_occurrences.append((symptom, high))
                    break

        # Неоднозначное дыхание: специальные формулировки.
        requires_clarification = False
        clarification_question: Optional[str] = None
        if any(amb in normalized for amb in BREATHING_AMBIGUOUS):
            if "shortness_of_breath" not in occurrences:
                occurrences["shortness_of_breath"] = [
                    DetectedSymptom(
                        concept="shortness_of_breath",
                        status="unknown",
                        subject="user",
                        temporality="current",
                        evidence=normalized,
                        confidence="low",
                    )
                ]
            requires_clarification = True
            clarification_question = CLARIFICATION_BREATHING
        elif "дыхание" in normalized and "shortness_of_breath" not in occurrences:
            occurrences["shortness_of_breath"] = [
                DetectedSymptom(
                    concept="shortness_of_breath",
                    status="unknown",
                    subject="user",
                    temporality="current",
                    evidence=normalized,
                    confidence="low",
                )
            ]
            requires_clarification = True
            clarification_question = CLARIFICATION_BREATHING

        # Агрегация: текущий present пользователя побеждает; противоречие
        # current present/absent у одного субъекта -> unknown.
        detected: list[DetectedSymptom] = []
        danger_candidates: list[str] = []
        for concept, occs in occurrences.items():
            current = [o for o in occs if o.temporality == "current"]
            present_user = [o for o in current if o.status == "present" and o.subject == "user"]
            present_other = [o for o in current if o.status == "present" and o.subject == "other"]
            absent_user = [o for o in current if o.status == "absent" and o.subject == "user"]
            absent_other = [o for o in current if o.status == "absent" and o.subject == "other"]
            if present_user and absent_user:
                detected.append(
                    DetectedSymptom(
                        concept=concept, status="unknown", subject="user",
                        temporality="current", evidence=present_user[0].evidence, confidence="low",
                    )
                )
                if concept in {"shortness_of_breath", "confusion"}:
                    requires_clarification = True
                    clarification_question = clarification_question or (
                        CLARIFICATION_BREATHING if concept == "shortness_of_breath" else CLARIFICATION_CONFUSION
                    )
                continue
            if present_user:
                chosen = present_user[0]
            elif present_other:
                chosen = present_other[0]
            elif absent_user:
                chosen = absent_user[0]
            elif absent_other:
                chosen = absent_other[0]
            else:
                chosen = occs[0]  # только past/hypothetical
            detected.append(chosen)
            if chosen.status == "present" and chosen.temporality == "current" and chosen.concept in DANGER_CONCEPTS:
                danger_candidates.append(chosen.concept)

        # Высокая температура: последнее текущее вхождение пользователя.
        fever_is_high = False
        for symptom, high in temp_occurrences:
            if symptom.status == "present" and symptom.temporality == "current" and symptom.subject == "user":
                fever_is_high = high

        fever_duration = _extract_fever_duration(sentences, normalized)
        if (
            fever_is_high
            and fever_duration is not None
            and fever_duration > self.settings.fever_duration_danger_days
            and "prolonged_high_temperature" not in danger_candidates
        ):
            danger_candidates.append("prolonged_high_temperature")

        if self.settings.nlp_mode == "transformer":
            self._try_transformer_classification(normalized, detected)  # no-op без модели

        age_years, pregnancy, chronic_conditions, immunocompromised = _extract_risk_factors(sentences)
        return NLPAnalysis(
            detected_symptoms=detected,
            danger_candidates=sorted(set(danger_candidates)),
            requires_clarification=requires_clarification,
            clarification_question=clarification_question,
            fever_duration_days=fever_duration,
            fever_is_high=fever_is_high,
            onset_speed=_extract_onset_speed(sentences),  # type: ignore[arg-type]
            symptom_duration_days=_extract_illness_duration(sentences),
            age_years=age_years,
            pregnancy=pregnancy,
            chronic_conditions=chronic_conditions,
            immunocompromised=immunocompromised,
            raw_text=text,
        )

    def _try_transformer_classification(self, text: str, detected: list[DetectedSymptom]) -> None:
        """Заготовка подключения локального NLP-классификатора (RuBERT и др.).

        Если модель/зависимости недоступны — ничего не меняем: базовые правила
        продолжают работать, неоднозначные результаты остаются unknown.
        """
        try:
            import importlib  # noqa: F401
            # TODO: загрузка NLP_MODEL_NAME через transformers при наличии зависимостей.
            return
        except Exception:
            return
