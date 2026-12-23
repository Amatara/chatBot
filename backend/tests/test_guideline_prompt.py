"""Тесты клинической шкалы в промпте и использования explanation в ответах."""

from app.prompts.system_prompt import SYSTEM_PROMPT
from app.schemas.symptoms import LLMAnalysis
from app.services.response_generator import (
    MAX_QUESTIONS_PER_TURN,
    SELF_CARE_BLOCK,
    UNCERTAIN_IN_PERSON_TEXT,
    URGENT_RECOMMENDATION_TEXT,
    _clean_explanation,
    build_assistant_reply,
    fallback_questions,
)


def test_prompt_has_flu_knowledge_base():
    lowered = SYSTEM_PROMPT.lower()
    assert "38,0" in SYSTEM_PROMPT
    assert "37,6" in SYSTEM_PROMPT and "субфебрилитет" in lowered
    assert "1–4 дня" in SYSTEM_PROMPT
    assert "5–7 дней" in SYSTEM_PROMPT
    assert "внезапное начало" in lowered
    assert "одышка" in lowered
    assert "более 3 дней" in SYSTEM_PROMPT


def test_prompt_has_classification_thresholds_and_finish_rule():
    assert "flu_like" in SYSTEM_PROMPT and "not_flu_like" in SYSTEM_PROMPT
    assert "conversation_finished: true" in SYSTEM_PROMPT
    assert "next_questions: []" in SYSTEM_PROMPT
    assert "subfebrile" in SYSTEM_PROMPT


def test_prompt_requires_typed_enrichment_fields():
    # LLM подставляет в память NLP то, что детерминированный разбор
    # пропустил: длительность в днях и темп начала — только прямо сообщённые.
    assert '"duration_days"' in SYSTEM_PROMPT
    assert '"onset_speed"' in SYSTEM_PROMPT
    assert '"sudden"' in SYSTEM_PROMPT and '"gradual"' in SYSTEM_PROMPT


def test_prompt_asks_batch_of_independent_questions():
    lowered = SYSTEM_PROMPT.lower()
    assert "3–4 независимых" in lowered
    assert "независимых уточняющих вопросов" in lowered
    assert "один уточняющий вопрос за ход" not in lowered
    assert '"next_questions"' in SYSTEM_PROMPT
    assert '"next_question"' not in SYSTEM_PROMPT


def _dialog_section() -> str:
    start = SYSTEM_PROMPT.index("## Ведение диалога")
    end = SYSTEM_PROMPT.index("Отвечай строго в формате JSON")
    return " ".join(SYSTEM_PROMPT[start:end].split())


def test_prompt_explanation_summarizes_only_confirmed_symptoms():
    section = _dialog_section().lower()
    assert "пока известно:" in section
    assert "только то, что пользователь уже сообщил" in section
    assert "не пересказывай критерии" in section
    assert "не цитируй пороги" in section
    assert "не перечисляй недостающие" in section
    assert "один абзац" in section
    assert "заголовк" in section
    assert "markdown" in section
    assert "предварительная ориентировочная оценка" in section


def test_prompt_one_question_one_symptom():
    section = _dialog_section().lower()
    assert "один вопрос — один симптом" in section
    assert "общее самочувствие с конкретным симптомом" in section


def test_prompt_forbids_reasking_indirectly_touched_topics():
    section = _dialog_section().lower()
    assert "уже затронуто" in section
    assert "косвенно" in section
    assert "уже спрошено и уже известно" in section
    assert "в любой переформулировке" in section


def test_prompt_forbids_drugs_and_dosages():
    lowered = SYSTEM_PROMPT.lower()
    for drug in ("оселтамивир", "занамивир", "тамифлю", "реленза", "кагоцел", "арбидол"):
        assert drug not in lowered
    assert "ставить диагноз" in lowered
    assert "назначать лекарства" in lowered


def test_explanation_used_instead_of_static_template():
    analysis = LLMAnalysis(
        classification="uncertain",
        recommendation="in_person_doctor_visit",
        explanation="Пока известно: головная боль и кашель, температура 37,6 — лихорадки нет.",
        next_questions=["Есть ли ломота в мышцах?"],
    )
    reply = build_assistant_reply(analysis)
    assert "Пока известно" in reply
    assert "Недостаточно данных" not in reply
    assert "Есть ли ломота в мышцах?" in reply
    assert SELF_CARE_BLOCK not in reply


def test_self_care_block_only_on_final_turn():
    analysis = LLMAnalysis(
        classification="not_flu_like",
        recommendation="in_person_doctor_visit",
        explanation="Картина нетипична для гриппа.",
        conversation_finished=True,
    )
    reply = build_assistant_reply(analysis)
    assert SELF_CARE_BLOCK in reply

    asking = LLMAnalysis(
        classification="uncertain",
        recommendation="in_person_doctor_visit",
        next_questions=["Какая у вас температура?"],
    )
    assert SELF_CARE_BLOCK not in build_assistant_reply(asking)


def test_fallback_questions_returns_batch_of_unasked_key_points():
    questions = fallback_questions({}, [])
    assert len(questions) == MAX_QUESTIONS_PER_TURN == 4
    assert "температура" in questions[0].lower()
    assert "ломота" in questions[1].lower()
    assert "кашель" in questions[2].lower()
    # Температура и головная боль уже известны — пакет начинается с ломоты.
    questions = fallback_questions({"temperature": object(), "headache": object()}, [])
    assert "ломота" in questions[0].lower()
    assert all("температур" not in q.lower() and "голов" not in q.lower() for q in questions)


def test_fallback_questions_skips_already_asked_topics():
    history = ["Есть ли ломота или боль в мышцах и суставах?"]
    questions = fallback_questions({"temperature": object()}, history)
    assert all("ломот" not in q.lower() for q in questions)
    assert "кашель" in questions[0].lower()


def test_fallback_questions_respects_limit_and_empty_when_all_covered():
    assert len(fallback_questions({}, [], limit=2)) == 2
    accumulated = {
        concept: object()
        for concept in (
            "temperature", "muscle_pain", "cough", "sore_throat", "chills", "fatigue",
            "headache", "nasal_congestion",
        )
    }
    # Внезапность и все факторы риска закрыты через known_topics,
    # а не через accumulated_symptoms.
    assert fallback_questions(
        accumulated,
        [],
        known_topics={"onset_speed", "age", "pregnancy", "chronic_conditions", "immunocompromised"},
    ) == []


def test_build_assistant_reply_numbers_question_batch():
    analysis = LLMAnalysis(
        classification="uncertain",
        recommendation="in_person_doctor_visit",
        explanation="Пока известно: температура 38 °C.",
        next_questions=[
            "Есть ли у вас кашель?",
            "1. Болит ли горло?",  # нумерация модели не должна дублироваться
            "",
            "Есть ли ломота в мышцах?",
        ],
    )
    reply = build_assistant_reply(analysis)
    assert "1. Есть ли у вас кашель?" in reply
    assert "2. Болит ли горло?" in reply
    assert "3. Есть ли ломота в мышцах?" in reply
    assert "1. 1." not in reply
    assert SELF_CARE_BLOCK not in reply


def test_questions_precede_explanation_on_asking_turn():
    # На ходе опроса вопрос к пользователю идёт первым, пояснение — под ним.
    analysis = LLMAnalysis(
        classification="uncertain",
        recommendation="in_person_doctor_visit",
        explanation="Пока ничего не известно о ваших симптомах.",
        next_questions=["Есть ли у вас повышенная температура?"],
    )
    reply = build_assistant_reply(analysis)
    assert reply.index("Ответьте, пожалуйста") < reply.index(
        "Пока ничего не известно о ваших симптомах."
    )


def test_build_assistant_reply_ignores_questions_on_final_turn():
    analysis = LLMAnalysis(
        classification="flu_like",
        recommendation="in_person_doctor_visit",
        explanation="Картина похожа на грипп.",
        next_questions=["Есть ли у вас кашель?"],
        conversation_finished=True,
    )
    reply = build_assistant_reply(analysis)
    assert "Есть ли у вас кашель?" not in reply
    assert SELF_CARE_BLOCK in reply


def test_llm_analysis_accepts_legacy_single_next_question():
    analysis = LLMAnalysis.model_validate(
        {
            "classification": "uncertain",
            "recommendation": "in_person_doctor_visit",
            "next_question": "Какая у вас температура?",
        }
    )
    assert analysis.next_questions == ["Какая у вас температура?"]
    assert LLMAnalysis.model_validate(
        {"classification": "uncertain", "recommendation": "in_person_doctor_visit", "next_question": None}
    ).next_questions == []


def test_llm_analysis_dedups_and_caps_next_questions():
    analysis = LLMAnalysis(
        classification="uncertain",
        recommendation="in_person_doctor_visit",
        next_questions=[
            "Какая у вас температура?",
            "1. Какая у вас температура?",  # дубль с нумерацией модели
            "Есть ли кашель?",
            "Болит ли горло?",
            "Есть ли озноб?",
            "Болит ли голова?",  # шестой — сверх лимита пакета
        ],
    )
    assert analysis.next_questions == [
        "Какая у вас температура?",
        "Есть ли кашель?",
        "Болит ли горло?",
        "Есть ли озноб?",
    ]


def test_llm_analysis_drops_questions_on_finished_turn():
    analysis = LLMAnalysis(
        classification="flu_like",
        recommendation="in_person_doctor_visit",
        next_questions=["Есть ли кашель?"],
        conversation_finished=True,
    )
    assert analysis.next_questions == []


def test_clean_explanation_strips_headings_markdown_and_fragments():
    raw = (
        "## Недостаточно данных для оценки\n"
        "38,0 °C и/или выраженную ломоту, внезапное начало\n"
        "**Пока известно:** внезапное начало, кашель и озноб.\n"
        "Это предварительная ориентировочная оценка, а не диагноз."
    )
    cleaned = _clean_explanation(raw)
    assert cleaned == (
        "Пока известно: внезапное начало, кашель и озноб.\n"
        "Это предварительная ориентировочная оценка, а не диагноз."
    )


def test_clean_explanation_drops_missing_information_sentences():
    assert _clean_explanation(
        "Пока известно: кашель и головная боль. Без данных о температуре "
        "и ломоте предварительная оценка невозможна."
    ) == "Пока известно: кашель и головная боль."
    # Всё объяснение — перечисление недостающих пунктов → пусто, генератор
    # подставит статический текст классификации.
    assert _clean_explanation("Пока недостаточно данных: не хватает температуры.") == ""


def test_build_assistant_reply_cleans_dirty_explanation():
    analysis = LLMAnalysis(
        classification="uncertain",
        recommendation="in_person_doctor_visit",
        explanation=(
            "### Недостаточно данных для оценки\n"
            "38,0 °C и/или выраженную ломоту\n"
            "Пока известно: внезапное начало, кашель и головная боль."
        ),
        next_questions=["Какая у вас температура?"],
    )
    reply = build_assistant_reply(analysis)
    assert "Пока известно" in reply
    assert "Недостаточно данных" not in reply
    assert "38,0 °C" not in reply
    assert "###" not in reply


def test_uncertain_in_person_guarantee_not_suppressed_by_ocular_exam():
    analysis = LLMAnalysis(
        classification="uncertain",
        recommendation="in_person_doctor_visit",
        explanation="Пока известно: кашель. Рекомендую очный осмотр.",
        conversation_finished=True,
    )
    # «Очного осмотра» недостаточно: гарантия требует точную фразу
    # «очного приёма», поэтому текст добавляется и так.
    assert UNCERTAIN_IN_PERSON_TEXT in build_assistant_reply(analysis)


def test_uncertain_asking_turn_strips_doctor_recommendation_from_explanation():
    analysis = LLMAnalysis(
        classification="uncertain",
        recommendation="in_person_doctor_visit",
        explanation=(
            "Пока известно: кашель. Рекомендую обратиться к врачу для очного приёма."
        ),
        next_questions=["Какая у вас температура?"],
    )
    reply = build_assistant_reply(analysis)
    # Промпт может не сработать на локальной модели: детерминистика
    # убирает рекомендацию из explanation хода с вопросами.
    assert "Пока известно: кашель." in reply
    assert "Какая у вас температура?" in reply
    assert "очного приёма" not in reply


def test_empty_explanation_uncertain_doctor_recommendation_only_on_final_turn():
    asking = LLMAnalysis(
        classification="uncertain",
        recommendation="in_person_doctor_visit",
        next_questions=["Какая у вас температура?"],
    )
    asking_reply = build_assistant_reply(asking)
    assert "Какая у вас температура?" in asking_reply
    assert "очного приёма" not in asking_reply
    assert "очного осмотра" not in asking_reply
    assert "обратиться к врачу" not in asking_reply

    final = LLMAnalysis(
        classification="uncertain",
        recommendation="in_person_doctor_visit",
        conversation_finished=True,
    )
    assert "очного приёма" in build_assistant_reply(final)


def test_doctor_recommendation_paraphrases_stripped_on_asking_turn():
    variants = [
        "Рекомендую обратиться к врачу для очного приема.",  # «е» вместо «ё»
        "Сходите к доктору для очной оценки.",
        "Посетите врача как можно скорее.",
        "Обратитесь к медицинскому специалисту.",
        "Не откладывайте обращение за медицинской помощью.",
    ]
    for variant in variants:
        analysis = LLMAnalysis(
            classification="uncertain",
            recommendation="in_person_doctor_visit",
            explanation=f"Пока известно: кашель. {variant}",
            next_questions=["Какая у вас температура?"],
        )
        reply = build_assistant_reply(analysis)
        assert "Пока известно: кашель." in reply, variant
        assert "Какая у вас температура?" in reply, variant
        assert variant.lower() not in reply.lower(), variant


def test_empty_explanation_asking_turn_uses_neutral_text_for_all_classifications():
    for classification in ("flu_like", "not_flu_like", "uncertain"):
        analysis = LLMAnalysis(
            classification=classification,
            recommendation="in_person_doctor_visit",
            next_questions=["Какая у вас температура?"],
        )
        reply = build_assistant_reply(analysis).lower()
        assert "какая у вас температура?" in reply
        assert "обратиться к врачу" not in reply
        assert "обратитесь к врачу" not in reply
        assert "очного" not in reply

    # Финальные ходы: doctor-формулировки статических текстов сохраняются.
    assert "очной оценки" in build_assistant_reply(
        LLMAnalysis(classification="flu_like", recommendation="in_person_doctor_visit", conversation_finished=True)
    ).lower()
    assert "обратитесь к врачу" in build_assistant_reply(
        LLMAnalysis(classification="not_flu_like", recommendation="in_person_doctor_visit", conversation_finished=True)
    ).lower()


def test_questions_cleaned_to_empty_counts_as_conclusion():
    base = LLMAnalysis(
        classification="uncertain",
        recommendation="in_person_doctor_visit",
        explanation="Пока известно: кашель.",
    )
    analysis = base.model_copy(update={"next_questions": ["", "1. "]})
    reply = build_assistant_reply(analysis)
    assert UNCERTAIN_IN_PERSON_TEXT in reply
    assert SELF_CARE_BLOCK in reply
    assert "Ответьте, пожалуйста" not in reply


def test_urgent_with_questions_keeps_doctor_sentence_in_explanation():
    analysis = LLMAnalysis(
        classification="uncertain",
        recommendation="urgent_medical_help",
        explanation="Пока известно: одышка. Обратитесь к врачу срочно.",
        next_questions=["Есть ли кашель?"],
    )
    reply = build_assistant_reply(analysis)
    assert URGENT_RECOMMENDATION_TEXT in reply
    assert "Обратитесь к врачу срочно." in reply
    assert UNCERTAIN_IN_PERSON_TEXT not in reply
    assert SELF_CARE_BLOCK not in reply


def test_single_sentence_explanation_with_recommendation_falls_back_neutral():
    analysis = LLMAnalysis(
        classification="uncertain",
        recommendation="in_person_doctor_visit",
        explanation="Пока известно: кашель, рекомендую очный приём.",
        next_questions=["Какая у вас температура?"],
    )
    reply = build_assistant_reply(analysis)
    # Одно предложение с рекомендацией вырезается целиком → нейтральный fallback.
    assert "очного приёма" not in reply
    assert "пока недостаточно данных" in reply.lower()
    assert "Какая у вас температура?" in reply


def test_build_assistant_reply_dedups_and_caps_questions_via_model_copy():
    base = LLMAnalysis(
        classification="uncertain",
        recommendation="in_person_doctor_visit",
        explanation="Пока известно: кашель.",
    )
    # model_copy обходит валидаторы схемы — генератор обязан защитить
    # пакет сам: дедупликация и лимит 4.
    analysis = base.model_copy(
        update={
            "next_questions": [
                "Какая у вас температура?",
                "1. Какая у вас температура?",
                "- Есть ли кашель?",
                "Болит ли горло?",
                "Есть ли озноб?",
                "Болит ли голова?",
            ]
        }
    )
    reply = build_assistant_reply(analysis)
    assert "1. Какая у вас температура?" in reply
    assert "2. Есть ли кашель?" in reply
    assert "3. Болит ли горло?" in reply
    assert "4. Есть ли озноб?" in reply
    assert "Болит ли голова?" not in reply


def test_empty_explanation_falls_back_to_static_text():
    analysis = LLMAnalysis(
        classification="flu_like",
        recommendation="in_person_doctor_visit",
        conversation_finished=True,
    )
    assert "похожи на грипп" in build_assistant_reply(analysis)
